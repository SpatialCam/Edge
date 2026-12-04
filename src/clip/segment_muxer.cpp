#include "clip/segment_muxer.hpp"

#include <gst/gst.h>
#include <gst/app/gstappsink.h>
#include <gst/app/gstappsrc.h>

#include <chrono>
#include <cstdint>
#include <memory>
#include <utility>

namespace edge::clip {

    namespace {
        // GStreamer 객체 RAII (mp4_muxer.cpp 와 같은 모양 — 파일 안에서만 쓰는 작은 도구라 공유하지 않는다)
        struct GstObjDel { void operator()(gpointer p) const { if (p) gst_object_unref(p); } };
        using ElemPtr = std::unique_ptr<GstElement, GstObjDel>;
        struct PipelineStop {
            GstElement* pipe;
            ~PipelineStop() { if (pipe) gst_element_set_state(pipe, GST_STATE_NULL); }
        };
        struct SampleDel { void operator()(GstSample* s) const { if (s) gst_sample_unref(s); } };
        struct MapGuard {
            GstBuffer* buf;
            GstMapInfo* info;
            ~MapGuard() { gst_buffer_unmap(buf, info); }
        };

        void setErr(std::string* e, std::string msg) { if (e) *e = std::move(msg); }

        bool popBusError(GstBus* bus, std::string& text) {
            if (!bus) return false;
            GstMessage* msg = gst_bus_pop_filtered(bus, GST_MESSAGE_ERROR);
            if (!msg) return false;
            GError* e = nullptr;
            gst_message_parse_error(msg, &e, nullptr);
            text = (e && e->message) ? e->message : "error";
            if (e) g_error_free(e);
            gst_message_unref(msg);
            return true;
        }

        // 조각 하나(기본 10 s ≈ 1.6 MB)의 mux 는 수십 ms. 멈춘 파이프라인이 조각 워커를 잡지 않게 전체 기한을 둔다.
        constexpr std::chrono::seconds kMuxDeadline{5};
        constexpr GstClockTime kPullStep = 100 * GST_MSECOND;

        constexpr std::size_t kTsPacket = 188;
        constexpr std::uint8_t kStreamTypeH264 = 0x1B;
    }

    std::optional<SegmentFormat> parseSegmentFormat(const std::string& name) {
        if (name == "ts") return SegmentFormat::Ts;
        if (name == "fmp4") return SegmentFormat::Fmp4;
        return std::nullopt;
    }

    const char* segmentFormatName(SegmentFormat f) { return f == SegmentFormat::Ts ? "ts" : "fmp4"; }

    std::optional<MuxedSegment> muxSegment(SegmentFormat format, const SegmentMuxRequest& req, std::string* error) {
        if (!req.packets || req.packets->empty() || !req.packets->front()->keyframe) {
            setErr(error, "segment must start with a keyframe");
            return std::nullopt;
        }
        if (req.packets->front()->pts_steady_ns < req.run_base_ns) {
            setErr(error, "segment starts before the run base");
            return std::nullopt;
        }
        MuxedSegment out;
        switch (format) {
        case SegmentFormat::Ts: {
            auto b = muxTsSegment(req, error);
            if (!b) return std::nullopt;
            out.bytes = std::move(*b);
            out.content_type = "video/mp2t";
            out.ext = ".ts";
            out.init_size = 0;
            return out;
        }
        case SegmentFormat::Fmp4: {
            std::uint32_t init = 0;
            auto b = muxFmp4Segment(req, &init, error);
            if (!b) return std::nullopt;
            out.bytes = std::move(*b);
            out.content_type = "video/mp4";
            out.ext = ".mp4";
            out.init_size = init;
            return out;
        }
        }
        setErr(error, "unknown segment format");
        return std::nullopt;
    }

    std::optional<std::string> muxTsSegment(const SegmentMuxRequest& req, std::string* error) {
        const auto& packets = *req.packets;
        gst_init(nullptr, nullptr);   // 이미 초기화됐으면 no-op

        // 조각마다 새 mpegtsmux: PAT/PMT 로 시작하는 독립 파일이 된다. 타임스탬프는 run 기준(아래)이라 조각끼리 이어진다.
        // config-interval=-1: 키프레임마다 SPS/PPS 를 다시 넣는다(입력에 이미 있어도 무해) → 조각 단독 디코드.
        GError* err = nullptr;
        ElemPtr pipe(gst_parse_launch(
            "appsrc name=src format=time is-live=false do-timestamp=false max-bytes=0 block=false "
            "caps=video/x-h264,stream-format=byte-stream,alignment=au "
            "! h264parse config-interval=-1 "
            "! mpegtsmux name=mux "
            "! appsink name=sink sync=false emit-signals=false max-buffers=0 drop=false",
            &err));
        if (err || !pipe) {
            setErr(error, std::string("parse: ") + (err ? err->message : "unknown"));
            if (err) g_error_free(err);
            return std::nullopt;
        }
        const PipelineStop stop_on_exit{pipe.get()};
        ElemPtr src(gst_bin_get_by_name(GST_BIN(pipe.get()), "src"));
        ElemPtr sink(gst_bin_get_by_name(GST_BIN(pipe.get()), "sink"));
        if (!src || !sink) {
            setErr(error, "appsrc/appsink not found");
            return std::nullopt;
        }
        if (gst_element_set_state(pipe.get(), GST_STATE_PLAYING) == GST_STATE_CHANGE_FAILURE) {
            setErr(error, "set PLAYING failed");
            return std::nullopt;
        }

        for (std::size_t i = 0; i < packets.size(); ++i) {
            const auto& p = *packets[i];
            GstBuffer* b = gst_buffer_new_allocate(nullptr, p.data.size(), nullptr);
            gst_buffer_fill(b, 0, p.data.data(), p.data.size());
            // run 기준 시각: 조각 k 의 마지막 프레임 다음이 조각 k+1 의 첫 프레임 → 이어 붙이면 PTS 가 끊기지 않는다
            GST_BUFFER_PTS(b) = p.pts_steady_ns - req.run_base_ns;
            GST_BUFFER_DTS(b) = GST_BUFFER_PTS(b);       // bframes=0 → DTS = PTS
            std::uint64_t dur = p.duration_ns;
            if (dur == 0) {
                if (i + 1 < packets.size()) dur = packets[i + 1]->pts_steady_ns - p.pts_steady_ns;
                else if (req.end_ns > p.pts_steady_ns) dur = req.end_ns - p.pts_steady_ns;
                else if (i > 0) dur = p.pts_steady_ns - packets[i - 1]->pts_steady_ns;
            }
            if (dur > 0) GST_BUFFER_DURATION(b) = dur;
            if (!p.keyframe) GST_BUFFER_FLAG_SET(b, GST_BUFFER_FLAG_DELTA_UNIT);
            if (gst_app_src_push_buffer(GST_APP_SRC(src.get()), b) != GST_FLOW_OK) {   // b 소유권 이전
                setErr(error, "push_buffer failed");
                return std::nullopt;
            }
        }
        gst_app_src_end_of_stream(GST_APP_SRC(src.get()));

        const std::unique_ptr<GstBus, GstObjDel> bus(gst_element_get_bus(pipe.get()));
        const auto deadline = std::chrono::steady_clock::now() + kMuxDeadline;
        std::string out, bus_err;
        bool eos = false;
        for (;;) {
            const std::unique_ptr<GstSample, SampleDel> s(
                gst_app_sink_try_pull_sample(GST_APP_SINK(sink.get()), kPullStep));
            if (s) {
                GstBuffer* b = gst_sample_get_buffer(s.get());
                GstMapInfo m;
                if (!b || !gst_buffer_map(b, &m, GST_MAP_READ)) {
                    setErr(error, "mux: cannot map output buffer");
                    return std::nullopt;
                }
                const MapGuard unmap{b, &m};
                out.append(reinterpret_cast<const char*>(m.data), m.size);
                continue;
            }
            if (gst_app_sink_is_eos(GST_APP_SINK(sink.get()))) { eos = true; break; }
            if (popBusError(bus.get(), bus_err)) break;
            if (std::chrono::steady_clock::now() >= deadline) break;
        }
        if (bus_err.empty()) popBusError(bus.get(), bus_err);
        if (!bus_err.empty()) {
            setErr(error, "mux: " + bus_err);
            return std::nullopt;
        }
        if (!eos) {
            setErr(error, "mux: no EOS within the deadline");
            return std::nullopt;
        }
        if (out.empty()) {
            setErr(error, "mux: empty output");
            return std::nullopt;
        }
        return out;
    }

    std::optional<TsCheck> verifyTsSegment(const std::string& ts, std::string* why) {
        const auto fail = [&](std::string msg) -> std::optional<TsCheck> {
            setErr(why, std::move(msg));
            return std::nullopt;
        };
        if (ts.empty() || ts.size() % kTsPacket != 0) return fail("size is not a multiple of 188");
        const auto* d = reinterpret_cast<const std::uint8_t*>(ts.data());
        const std::size_t n = ts.size() / kTsPacket;

        // PSI 섹션 하나의 시작(pointer_field 뒤)과 남은 길이. 섹션이 한 패킷 안에 있다고 본다(PAT·PMT 는 수십 바이트).
        struct Payload { const std::uint8_t* p = nullptr; std::size_t len = 0; bool start = false; };
        const auto payloadOf = [&](std::size_t i, std::string& bad) -> Payload {
            const std::uint8_t* k = d + i * kTsPacket;
            Payload out;
            const int afc = (k[3] >> 4) & 3;
            std::size_t off = 4;
            if (afc & 2) {
                off += 1 + static_cast<std::size_t>(k[4]);
                if (off > kTsPacket) { bad = "adaptation field longer than the packet"; return out; }
            }
            if (!(afc & 1)) return out;   // payload 없음
            out.p = k + off;
            out.len = kTsPacket - off;
            out.start = (k[1] & 0x40) != 0;
            return out;
        };

        int pmt_pid = -1, video_pid = -1;
        int video_streams = 0;
        int last_cc = -1;
        TsCheck chk;
        bool have_pts = false;
        std::string first_au;      // 첫 프레임의 ES bytes (SPS·PPS·IDR 확인용)
        bool collecting_first = false;

        for (std::size_t i = 0; i < n; ++i) {
            const std::uint8_t* k = d + i * kTsPacket;
            if (k[0] != 0x47) return fail("lost sync at packet " + std::to_string(i));
            const int pid = ((k[1] & 0x1F) << 8) | k[2];
            std::string bad;
            const Payload pl = payloadOf(i, bad);
            if (!bad.empty()) return fail(bad);

            if (pid == 0 && pmt_pid < 0) {
                if (!pl.p || !pl.start || pl.len < 1) continue;
                const std::size_t ptr = pl.p[0];
                if (pl.len < 1 + ptr + 12) return fail("PAT too short");
                const std::uint8_t* s = pl.p + 1 + ptr;
                const std::size_t avail = pl.len - 1 - ptr;
                if (s[0] != 0x00) return fail("PAT table id");
                const std::size_t sec_len = ((s[1] & 0x0F) << 8) | s[2];
                if (sec_len < 9 || 3 + sec_len > avail) return fail("PAT section length");
                for (std::size_t o = 8; o + 4 <= 3 + sec_len - 4; o += 4) {
                    const int prog = (s[o] << 8) | s[o + 1];
                    if (prog != 0) { pmt_pid = ((s[o + 2] & 0x1F) << 8) | s[o + 3]; break; }
                }
                if (pmt_pid < 0) return fail("PAT has no program");
                continue;
            }
            if (pid == pmt_pid && video_pid < 0) {
                if (!pl.p || !pl.start || pl.len < 1) continue;
                const std::size_t ptr = pl.p[0];
                if (pl.len < 1 + ptr + 16) return fail("PMT too short");
                const std::uint8_t* s = pl.p + 1 + ptr;
                const std::size_t avail = pl.len - 1 - ptr;
                if (s[0] != 0x02) return fail("PMT table id");
                const std::size_t sec_len = ((s[1] & 0x0F) << 8) | s[2];
                if (sec_len < 13 || 3 + sec_len > avail) return fail("PMT section length");
                const std::size_t info_len = ((s[10] & 0x0F) << 8) | s[11];
                const std::size_t end = 3 + sec_len - 4;   // CRC 앞
                std::size_t o = 12 + info_len;
                while (o + 5 <= end) {
                    const std::uint8_t type = s[o];
                    const int epid = ((s[o + 1] & 0x1F) << 8) | s[o + 2];
                    const std::size_t es_len = ((s[o + 3] & 0x0F) << 8) | s[o + 4];
                    if (type == kStreamTypeH264) {
                        if (video_streams == 0) video_pid = epid;
                        ++video_streams;
                    }
                    o += 5 + es_len;
                }
                if (video_streams != 1) return fail("want exactly one H.264 stream, found " + std::to_string(video_streams));
                continue;
            }
            if (pid != video_pid || video_pid < 0) continue;

            if (pl.p) {
                const int cc = k[3] & 0x0F;
                if (last_cc >= 0 && cc != ((last_cc + 1) & 0x0F))
                    return fail("continuity counter jump at packet " + std::to_string(i));
                last_cc = cc;
            }
            if (!pl.p) continue;
            if (pl.start) {
                if (pl.len < 9 || pl.p[0] != 0 || pl.p[1] != 0 || pl.p[2] != 1) return fail("PES start code");
                if ((pl.p[3] & 0xF0) != 0xE0) return fail("PES is not a video stream");
                const std::size_t hdr = 9 + static_cast<std::size_t>(pl.p[8]);
                if (!(pl.p[7] & 0x80) || pl.p[8] < 5 || hdr > pl.len) return fail("PES without PTS");
                const std::uint8_t* t = pl.p + 9;
                const std::uint64_t pts = (static_cast<std::uint64_t>((t[0] >> 1) & 0x07) << 30) |
                                          (static_cast<std::uint64_t>(t[1]) << 22) |
                                          (static_cast<std::uint64_t>((t[2] >> 1) & 0x7F) << 15) |
                                          (static_cast<std::uint64_t>(t[3]) << 7) |
                                          static_cast<std::uint64_t>((t[4] >> 1) & 0x7F);
                if (have_pts && pts <= chk.last_pts_90k)
                    return fail("PTS does not increase at frame " + std::to_string(chk.frames));
                if (!have_pts) chk.first_pts_90k = pts;
                chk.last_pts_90k = pts;
                have_pts = true;
                collecting_first = chk.frames == 0;
                ++chk.frames;
                if (collecting_first) first_au.append(reinterpret_cast<const char*>(pl.p + hdr), pl.len - hdr);
            } else if (collecting_first) {
                first_au.append(reinterpret_cast<const char*>(pl.p), pl.len);
            } else if (chk.frames == 0) {
                return fail("video data before the first PES start");
            }
        }
        if (pmt_pid < 0) return fail("no PAT");
        if (video_pid < 0) return fail("no PMT / no H.264 stream");
        if (chk.frames == 0) return fail("no video frames");

        // 첫 프레임: Annex-B NAL 종류 7(SPS)·8(PPS)·5(IDR) 이 모두 있어야 조각 단독으로 디코드된다
        bool sps = false, pps = false, idr = false;
        for (std::size_t i = 0; i + 3 < first_au.size(); ++i) {
            if (first_au[i] != 0 || first_au[i + 1] != 0 || first_au[i + 2] != 1) continue;
            const int type = static_cast<std::uint8_t>(first_au[i + 3]) & 0x1F;
            sps = sps || type == 7;
            pps = pps || type == 8;
            idr = idr || type == 5;
            i += 2;
        }
        if (!sps || !pps) return fail("first frame has no SPS/PPS");
        if (!idr) return fail("first frame is not an IDR");
        return chk;
    }

}
