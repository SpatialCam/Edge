#include "clip/fmp4_muxer.hpp"

#include <gst/gst.h>
#include <gst/app/gstappsink.h>
#include <gst/app/gstappsrc.h>

#include <cstring>
#include <memory>

namespace edge::clip {

    namespace {
        // GStreamer 객체 RAII (이 파일 안에서만)
        struct GstObjDel { void operator()(gpointer p) const { if (p) gst_object_unref(p); } };
        using ElemPtr = std::unique_ptr<GstElement, GstObjDel>;

        void setErr(std::string* e, std::string msg) { if (e) *e = std::move(msg); }

        // 대기 상한: 정상 mux 는 ~1 MB 에 수~수십 ms. 멈춘 파이프라인이 클립 워커를 영원히 잡지 않게.
        constexpr GstClockTime kPullTimeout = 5 * GST_SECOND;

        // ---- moov duration 보정 ----
        // streamable fMP4 는 길이를 모른다는 전제로 mvhd/tkhd/mdhd/mehd duration 을 0 으로 쓴다.
        // 그러면 브라우저가 받은 fragment 만큼만 길이로 보고, 로드 직후 이벤트 지점(+PRE)으로
        // seek 할 수 없다(실측: duration 3 s, seek 9 s 실패). 클립은 mux 시점에 전체 길이를 알므로
        // 고정 폭 필드를 제자리에서 덮어쓴다 — 바이트 길이 불변, seek 가능한 출력/임시 파일 불필요.
        std::uint32_t rd32(const std::string& b, std::size_t o) {
            return (std::uint32_t(std::uint8_t(b[o])) << 24) | (std::uint32_t(std::uint8_t(b[o + 1])) << 16) |
                   (std::uint32_t(std::uint8_t(b[o + 2])) << 8) | std::uint32_t(std::uint8_t(b[o + 3]));
        }
        void wr32(std::string& b, std::size_t o, std::uint32_t v) {
            for (int i = 3; i >= 0; --i) { b[o + i] = static_cast<char>(v & 0xFF); v >>= 8; }
        }
        void wr64(std::string& b, std::size_t o, std::uint64_t v) {
            for (int i = 7; i >= 0; --i) { b[o + i] = static_cast<char>(v & 0xFF); v >>= 8; }
        }
        // box 의 version 0/1 에 따라 32/64 비트 duration 기록. 범위 밖이면 false.
        bool wrDur(std::string& b, std::size_t box_end, std::size_t o, bool v1, std::uint64_t d) {
            if (o + (v1 ? 8 : 4) > box_end) return false;
            if (v1) wr64(b, o, d); else wr32(b, o, static_cast<std::uint32_t>(d));
            return true;
        }
        std::uint64_t toUnits(std::uint64_t ns, std::uint32_t timescale) {
            return (ns * timescale + 500'000'000ULL) / 1'000'000'000ULL;
        }

        // [off, end) 안의 자식 box 를 돌며 duration 기록. 단일 비디오 트랙 전제(우리 mux 출력).
        int patchChildren(std::string& b, std::size_t off, std::size_t end, std::uint64_t dur_ns,
                          std::uint32_t& movie_ts) {
            int n = 0;
            while (off + 8 <= end) {
                const std::uint32_t size = rd32(b, off);
                if (size < 8 || off + size > end) break;
                const std::string type = b.substr(off + 4, 4);
                const std::size_t box_end = off + size;
                const bool v1 = off + 8 < end && b[off + 8] == 1;
                if (type == "trak" || type == "mdia" || type == "mvex") {
                    n += patchChildren(b, off + 8, box_end, dur_ns, movie_ts);
                } else if (type == "mvhd" && off + 32 <= box_end) {
                    // v0: ver/flags 4, ctime 4, mtime 4, timescale 4, duration 4 / v1: 8,8,4,8
                    movie_ts = rd32(b, off + (v1 ? 28 : 20));
                    n += wrDur(b, box_end, off + (v1 ? 32 : 24), v1, toUnits(dur_ns, movie_ts));
                } else if (type == "tkhd" && movie_ts) {
                    // v0: ver/flags 4, ctime 4, mtime 4, track_ID 4, reserved 4, duration 4 / v1: 8,8,4,4,8
                    n += wrDur(b, box_end, off + (v1 ? 36 : 28), v1, toUnits(dur_ns, movie_ts));
                } else if (type == "mdhd" && off + 32 <= box_end) {
                    const std::uint32_t media_ts = rd32(b, off + (v1 ? 28 : 20));
                    n += wrDur(b, box_end, off + (v1 ? 32 : 24), v1, toUnits(dur_ns, media_ts));
                } else if (type == "mehd" && movie_ts) {
                    // ver/flags 4, fragment_duration 4/8 — 단위는 movie timescale
                    n += wrDur(b, box_end, off + 12, v1, toUnits(dur_ns, movie_ts));
                }
                off = box_end;
            }
            return n;
        }

        // 기록한 필드 수 (정상 4: mvhd, tkhd, mdhd, mehd)
        int patchDurations(std::string& b, std::uint64_t dur_ns) {
            std::size_t off = 0;
            while (off + 8 <= b.size()) {
                const std::uint32_t size = rd32(b, off);
                if (size < 8 || off + size > b.size()) break;
                if (b.compare(off + 4, 4, "moov") == 0) {
                    std::uint32_t movie_ts = 0;   // mvhd 가 tkhd/mehd 보다 먼저 온다(ISO BMFF 순서)
                    return patchChildren(b, off + 8, off + size, dur_ns, movie_ts);
                }
                off += size;
            }
            return 0;
        }
    }

    std::string concatAnnexB(const std::vector<PacketPtr>& packets) {
        std::size_t n = 0;
        for (const auto& p : packets) n += p->data.size();
        std::string out;
        out.reserve(n);
        for (const auto& p : packets)
            out.append(reinterpret_cast<const char*>(p->data.data()), p->data.size());
        return out;
    }

    std::optional<std::string> muxFragmentedMp4(const std::vector<PacketPtr>& packets,
                                                std::string* error) {
        if (packets.empty() || !packets.front()->keyframe) {
            setErr(error, "clip must start with a keyframe");
            return std::nullopt;
        }
        gst_init(nullptr, nullptr);   // 이미 초기화됐으면 no-op

        // fragment-duration=1000ms: GOP(1 s)마다 moof — 브라우저가 앞부분부터 재생 가능.
        // streamable=true: 끝에 moov 를 다시 쓰려고 seek 하지 않음 → appsink(비 seekable)로 충분.
        GError* err = nullptr;
        ElemPtr pipe(gst_parse_launch(
            "appsrc name=src format=time is-live=false do-timestamp=false max-bytes=0 block=false "
            "caps=video/x-h264,stream-format=byte-stream,alignment=au "
            "! h264parse ! video/x-h264,stream-format=avc,alignment=au "
            "! mp4mux fragment-duration=1000 streamable=true "
            "! appsink name=sink sync=false emit-signals=false max-buffers=0 drop=false",
            &err));
        if (err || !pipe) {
            setErr(error, std::string("parse: ") + (err ? err->message : "unknown"));
            if (err) g_error_free(err);
            return std::nullopt;
        }
        ElemPtr src(gst_bin_get_by_name(GST_BIN(pipe.get()), "src"));
        ElemPtr sink(gst_bin_get_by_name(GST_BIN(pipe.get()), "sink"));
        if (!src || !sink) {
            setErr(error, "appsrc/appsink not found");
            return std::nullopt;
        }

        if (gst_element_set_state(pipe.get(), GST_STATE_PLAYING) == GST_STATE_CHANGE_FAILURE) {
            setErr(error, "set PLAYING failed");
            gst_element_set_state(pipe.get(), GST_STATE_NULL);
            return std::nullopt;
        }

        // 타임스탬프는 클립 시작 기준 0 부터 (mp4 의 시간축). 간격은 원래 PTS 그대로.
        const std::uint64_t base = packets.front()->pts_steady_ns;
        for (std::size_t i = 0; i < packets.size(); ++i) {
            const auto& p = *packets[i];
            GstBuffer* b = gst_buffer_new_allocate(nullptr, p.data.size(), nullptr);
            gst_buffer_fill(b, 0, p.data.data(), p.data.size());
            GST_BUFFER_PTS(b) = p.pts_steady_ns - base;
            GST_BUFFER_DTS(b) = GST_BUFFER_PTS(b);       // bframes=0 → DTS = PTS
            std::uint64_t dur = p.duration_ns;
            if (dur == 0 && i + 1 < packets.size()) dur = packets[i + 1]->pts_steady_ns - p.pts_steady_ns;
            if (dur > 0) GST_BUFFER_DURATION(b) = dur;
            if (!p.keyframe) GST_BUFFER_FLAG_SET(b, GST_BUFFER_FLAG_DELTA_UNIT);
            if (gst_app_src_push_buffer(GST_APP_SRC(src.get()), b) != GST_FLOW_OK) {   // b 소유권 이전
                setErr(error, "push_buffer failed");
                gst_element_set_state(pipe.get(), GST_STATE_NULL);
                return std::nullopt;
            }
        }
        gst_app_src_end_of_stream(GST_APP_SRC(src.get()));

        std::string out;
        for (;;) {
            GstSample* s = gst_app_sink_try_pull_sample(GST_APP_SINK(sink.get()), kPullTimeout);
            if (!s) break;   // EOS 또는 시간 초과 — 아래에서 구분
            GstBuffer* b = gst_sample_get_buffer(s);
            GstMapInfo m;
            if (b && gst_buffer_map(b, &m, GST_MAP_READ)) {
                out.append(reinterpret_cast<const char*>(m.data), m.size);
                gst_buffer_unmap(b, &m);
            }
            gst_sample_unref(s);
        }
        const bool eos = gst_app_sink_is_eos(GST_APP_SINK(sink.get()));

        // 파이프라인 오류(협상 실패 등)는 bus 에 남는다
        std::string bus_err;
        if (GstBus* bus = gst_element_get_bus(pipe.get())) {
            if (GstMessage* msg = gst_bus_pop_filtered(bus, GST_MESSAGE_ERROR)) {
                GError* e = nullptr;
                gst_message_parse_error(msg, &e, nullptr);
                bus_err = e ? e->message : "error";
                if (e) g_error_free(e);
                gst_message_unref(msg);
            }
            gst_object_unref(bus);
        }
        gst_element_set_state(pipe.get(), GST_STATE_NULL);

        if (!bus_err.empty()) { setErr(error, "mux: " + bus_err); return std::nullopt; }
        if (!eos)             { setErr(error, "mux: timed out before EOS"); return std::nullopt; }
        if (out.empty())      { setErr(error, "mux: empty output"); return std::nullopt; }

        // 클립 길이 = 마지막 패킷 끝 − 첫 패킷 (RawClip::end_ns − start_ns 와 같은 정의)
        const auto& last = *packets.back();
        std::uint64_t last_dur = last.duration_ns;
        if (last_dur == 0 && packets.size() > 1)
            last_dur = last.pts_steady_ns - packets[packets.size() - 2]->pts_steady_ns;
        const std::uint64_t dur_ns = last.pts_steady_ns + last_dur - base;
        if (patchDurations(out, dur_ns) != 4 && error)
            *error = "warning: moov duration not fully patched (clip plays, seek before load may fail)";
        return out;
    }

}