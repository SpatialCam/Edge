#include "clip/fmp4_muxer.hpp"

#include <gst/gst.h>
#include <gst/app/gstappsink.h>
#include <gst/app/gstappsrc.h>
#include <spdlog/spdlog.h>

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <memory>
#include <mutex>

#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>

namespace edge::clip {

    namespace {
        // GStreamer 객체 RAII (이 파일 안에서만)
        struct GstObjDel { void operator()(gpointer p) const { if (p) gst_object_unref(p); } };
        using ElemPtr = std::unique_ptr<GstElement, GstObjDel>;

        void setErr(std::string* e, std::string msg) { if (e) *e = std::move(msg); }

        // 대기 상한: 정상 mux 는 ~1.5 MB 에 수~수십 ms. 멈춘 파이프라인이 클립 워커를 영원히 잡지 않게.
        constexpr GstClockTime kPullTimeout = 5 * GST_SECOND;

        // ---- faststart 임시 파일 (헤더 설명 참고) ----
        constexpr std::time_t kStaleSec = 600;   // 이보다 오래된 mux-* 는 죽은 프로세스의 잔여물

        // $TMPDIR(없으면 /tmp)/spatialcam-mux-<uid>: 없으면 0700 으로 만들고, 있으면 "내 소유 · 진짜 디렉터리 ·
        // group/other 권한 없음"을 확인한다(남이 미리 만들어 둔 디렉터리·심볼릭 링크로 파일을 가로채지 못하게).
        std::string privateMuxDir(std::string* why) {
            const char* t = std::getenv("TMPDIR");
            std::string dir = (t && *t) ? t : "/tmp";
            dir += "/spatialcam-mux-" + std::to_string(::getuid());
            if (::mkdir(dir.c_str(), 0700) != 0 && errno != EEXIST) {
                setErr(why, "mkdir " + dir + ": " + std::strerror(errno));
                return {};
            }
            struct stat st{};
            if (::lstat(dir.c_str(), &st) != 0) {
                setErr(why, "lstat " + dir + ": " + std::strerror(errno));
                return {};
            }
            if (!S_ISDIR(st.st_mode) || st.st_uid != ::getuid() || (st.st_mode & 077) != 0) {
                setErr(why, dir + " is not a private directory (want own directory, mode 0700)");
                return {};
            }
            return dir;
        }

        // 잔여 임시 파일 정리(프로세스당 1회). 다른 프로세스(clip_check 등)가 지금 쓰는 파일은 새것이라 남는다.
        void sweepStale(const std::string& dir) {
            DIR* d = ::opendir(dir.c_str());
            if (!d) return;
            const std::time_t now = std::time(nullptr);
            int n = 0;
            while (const dirent* e = ::readdir(d)) {
                if (std::strncmp(e->d_name, "mux-", 4) != 0) continue;
                const std::string p = dir + "/" + e->d_name;
                struct stat st{};
                if (::lstat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode) && now - st.st_mtime > kStaleSec &&
                    ::unlink(p.c_str()) == 0)
                    ++n;
            }
            ::closedir(d);
            if (n) spdlog::info("clip mux: removed {} stale temp file(s) in {}", n, dir);
        }

        // mkstemp(0600) 로 만들고 소멸 시 지운다 — 모든 반환 경로. qtmux 가 먼저 지웠으면 ENOENT 라 무해.
        // qtmux 는 이 경로를 "wb+" 로 다시 열어 쓰므로(잘라 쓰기) 권한 0600 이 그대로 유지된다.
        struct TempFile {
            std::string path;
            ~TempFile() { if (!path.empty()) ::unlink(path.c_str()); }
        };
        bool makeTemp(TempFile& tf, std::string* why) {
            static std::once_flag swept;
            const std::string dir = privateMuxDir(why);
            if (dir.empty()) return false;
            std::call_once(swept, [&] { sweepStale(dir); });
            std::string tmpl = dir + "/mux-XXXXXX";
            const int fd = ::mkstemp(tmpl.data());
            if (fd < 0) {
                setErr(why, "mkstemp in " + dir + ": " + std::strerror(errno));
                return false;
            }
            ::close(fd);
            tf.path = tmpl;
            return true;
        }

        // ---- MP4 구조 읽기 (verifyMp4Samples) ----
        std::uint32_t rd32(const std::string& b, std::size_t o) {
            return (std::uint32_t(std::uint8_t(b[o])) << 24) | (std::uint32_t(std::uint8_t(b[o + 1])) << 16) |
                   (std::uint32_t(std::uint8_t(b[o + 2])) << 8) | std::uint32_t(std::uint8_t(b[o + 3]));
        }
        std::uint64_t rd64(const std::string& b, std::size_t o) {
            return (std::uint64_t(rd32(b, o)) << 32) | rd32(b, o + 4);
        }
        struct Box { std::size_t off = 0, end = 0; };   // 내용 = [off + 8, end)
        // [off, end) 안에서 type 인 첫 자식 box (moov 안쪽 box 는 32비트 크기만 쓴다)
        std::optional<Box> findChild(const std::string& b, std::size_t off, std::size_t end, const char* type) {
            while (off + 8 <= end) {
                const std::uint32_t size = rd32(b, off);
                if (size < 8 || off + size > end) return std::nullopt;
                if (b.compare(off + 4, 4, type) == 0) return Box{off, off + size};
                off += size;
            }
            return std::nullopt;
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

    std::optional<std::string> muxMp4(const std::vector<PacketPtr>& packets, std::string* error) {
        if (packets.empty() || !packets.front()->keyframe) {
            setErr(error, "clip must start with a keyframe");
            return std::nullopt;
        }
        TempFile tmp;
        if (!makeTemp(tmp, error)) return std::nullopt;   // 사유는 makeTemp 가 채움
        gst_init(nullptr, nullptr);   // 이미 초기화됐으면 no-op

        // faststart=true: mdat 를 임시 파일에 모았다가 EOS 에 ftyp·moov·mdat 순서로 내보냄 → appsink(비 seekable)로 충분.
        GError* err = nullptr;
        ElemPtr pipe(gst_parse_launch(
            "appsrc name=src format=time is-live=false do-timestamp=false max-bytes=0 block=false "
            "caps=video/x-h264,stream-format=byte-stream,alignment=au "
            "! h264parse ! video/x-h264,stream-format=avc,alignment=au "
            "! mp4mux name=mux faststart=true "
            "! appsink name=sink sync=false emit-signals=false max-buffers=0 drop=false",
            &err));
        if (err || !pipe) {
            setErr(error, std::string("parse: ") + (err ? err->message : "unknown"));
            if (err) g_error_free(err);
            return std::nullopt;
        }
        ElemPtr src(gst_bin_get_by_name(GST_BIN(pipe.get()), "src"));
        ElemPtr mux(gst_bin_get_by_name(GST_BIN(pipe.get()), "mux"));
        ElemPtr sink(gst_bin_get_by_name(GST_BIN(pipe.get()), "sink"));
        if (!src || !mux || !sink) {
            setErr(error, "appsrc/mp4mux/appsink not found");
            return std::nullopt;
        }
        g_object_set(mux.get(), "faststart-file", tmp.path.c_str(), nullptr);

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
        return out;   // duration 은 moov 에 정확히 들어 있다(예전 fMP4 의 moov duration 덮어쓰기 불필요)
    }

    std::optional<std::size_t> verifyMp4Samples(const std::string& b, std::string* why) {
        auto fail = [&](std::string m) -> std::optional<std::size_t> {
            setErr(why, std::move(m));
            return std::nullopt;
        };
        if (b.size() < 16 || b.compare(4, 4, "ftyp") != 0) return fail("no ftyp at start");

        // 최상위: moov 가 mdat 보다 앞, fragment(moof) 없음
        Box moov;
        std::size_t mdat_off = 0;
        bool have_moov = false, have_mdat = false;
        for (std::size_t off = 0; off + 8 <= b.size();) {
            std::uint64_t size = rd32(b, off);
            std::size_t hdr = 8;
            if (size == 1 && off + 16 <= b.size()) { size = rd64(b, off + 8); hdr = 16; }   // largesize
            else if (size == 0) size = b.size() - off;                                       // 파일 끝까지
            if (size < hdr || size > b.size() - off) return fail("bad top-level box size at " + std::to_string(off));
            if (b.compare(off + 4, 4, "moof") == 0) return fail("fragmented output (moof)");
            if (!have_moov && b.compare(off + 4, 4, "moov") == 0) { moov = {off, off + size}; have_moov = true; }
            if (!have_mdat && b.compare(off + 4, 4, "mdat") == 0) { mdat_off = off; have_mdat = true; }
            off += size;
        }
        if (!have_moov || !have_mdat) return fail("moov or mdat missing");
        if (moov.off > mdat_off) return fail("moov after mdat (not faststart)");

        const auto trak = findChild(b, moov.off + 8, moov.end, "trak");
        if (!trak) return fail("no trak");
        if (findChild(b, trak->end, moov.end, "trak")) return fail("more than one track");
        const auto mdia = findChild(b, trak->off + 8, trak->end, "mdia");
        const auto minf = mdia ? findChild(b, mdia->off + 8, mdia->end, "minf") : std::nullopt;
        const auto stbl = minf ? findChild(b, minf->off + 8, minf->end, "stbl") : std::nullopt;
        if (!stbl) return fail("no stbl");
        const auto stsd = findChild(b, stbl->off + 8, stbl->end, "stsd");
        const auto stsz = findChild(b, stbl->off + 8, stbl->end, "stsz");
        const auto stsc = findChild(b, stbl->off + 8, stbl->end, "stsc");
        auto stco = findChild(b, stbl->off + 8, stbl->end, "stco");
        const bool co64 = !stco;
        if (co64) stco = findChild(b, stbl->off + 8, stbl->end, "co64");
        if (!stsd || !stsz || !stsc || !stco) return fail("stsd/stsz/stsc/stco missing");

        // NAL 길이 바이트 수 = avcC 의 lengthSizeMinusOne + 1 ([size][avcC][ver][profile][compat][level][..LL])
        const std::size_t avcc = b.find("avcC", stsd->off);
        if (avcc == std::string::npos || avcc + 9 > stsd->end) return fail("no avcC in stsd");
        const std::size_t len_bytes = (std::uint8_t(b[avcc + 8]) & 0x3) + 1;

        // 표 머리: version/flags 4 바이트 뒤
        if (stsz->off + 20 > stsz->end) return fail("short stsz");
        const std::uint32_t fixed_size = rd32(b, stsz->off + 12);
        const std::uint32_t n_samples = rd32(b, stsz->off + 16);
        if (fixed_size == 0 && stsz->off + 20 + std::uint64_t(n_samples) * 4 > stsz->end) return fail("short stsz table");
        if (stsc->off + 16 > stsc->end) return fail("short stsc");
        const std::uint32_t n_stsc = rd32(b, stsc->off + 12);
        if (n_stsc == 0 || stsc->off + 16 + std::uint64_t(n_stsc) * 12 > stsc->end) return fail("bad stsc table");
        if (stco->off + 16 > stco->end) return fail("short stco");
        const std::uint32_t n_chunks = rd32(b, stco->off + 12);
        if (stco->off + 16 + std::uint64_t(n_chunks) * (co64 ? 8 : 4) > stco->end) return fail("short stco table");

        auto sampleSize = [&](std::uint32_t i) { return fixed_size ? fixed_size : rd32(b, stsz->off + 20 + i * 4); };
        auto stscFirst = [&](std::uint32_t e) { return rd32(b, stsc->off + 16 + e * 12); };
        auto stscPer = [&](std::uint32_t e) { return rd32(b, stsc->off + 16 + e * 12 + 4); };

        std::uint32_t s = 0, e = 0;
        for (std::uint32_t c = 0; c < n_chunks; ++c) {
            while (e + 1 < n_stsc && stscFirst(e + 1) <= c + 1) ++e;   // chunk 번호는 1 부터
            std::uint64_t pos = co64 ? rd64(b, stco->off + 16 + std::size_t(c) * 8) : rd32(b, stco->off + 16 + std::size_t(c) * 4);
            for (std::uint32_t k = 0; k < stscPer(e); ++k, ++s) {
                if (s >= n_samples) return fail("chunk tables describe more samples than stsz (" + std::to_string(n_samples) + ")");
                const std::uint64_t size = sampleSize(s);
                if (size == 0 || pos + size > b.size())
                    return fail("sample " + std::to_string(s) + " outside the file (offset " + std::to_string(pos) + ")");
                // NAL 길이 사슬이 샘플을 정확히 채워야 한다
                bool idr = false;
                for (std::uint64_t q = pos, end = pos + size; q < end;) {
                    if (q + len_bytes > end) return fail("sample " + std::to_string(s) + ": truncated NAL length");
                    std::uint64_t len = 0;
                    for (std::size_t j = 0; j < len_bytes; ++j) len = (len << 8) | std::uint8_t(b[q + j]);
                    q += len_bytes;
                    if (len == 0 || q + len > end)
                        return fail("sample " + std::to_string(s) + ": NAL length " + std::to_string(len) + " > remaining " +
                                    std::to_string(end - q));
                    const std::uint8_t h = std::uint8_t(b[q]);
                    if (h & 0x80) return fail("sample " + std::to_string(s) + ": forbidden_zero_bit set");
                    if ((h & 0x1F) == 5) idr = true;
                    q += len;
                }
                if (s == 0 && !idr) return fail("first sample has no IDR");
                pos += size;
            }
        }
        if (s != n_samples) return fail("stsz has " + std::to_string(n_samples) + " samples, chunks cover " + std::to_string(s));
        return s;
    }

}