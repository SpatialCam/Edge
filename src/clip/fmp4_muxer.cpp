#include "clip/fmp4_muxer.hpp"
#include "common/safe_parent.hpp"

#include <gst/gst.h>
#include <gst/app/gstappsink.h>
#include <gst/app/gstappsrc.h>
#include <spdlog/spdlog.h>

#include <cerrno>
#include <chrono>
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

        // 대기 상한(EOS 를 넣은 뒤 전체): 정상 mux 는 ~1.5 MB 에 수~수십 ms. 멈춘 파이프라인이 클립 워커를 영원히
        // 잡지 않게. 한 번의 pull 은 짧게 끊어, 오류(임시 파일 ENOSPC 등 — appsink 에 EOS 가 오지 않는다)를
        // 5 s 를 다 기다리지 않고 bus 에서 알아챈다.
        constexpr std::chrono::seconds kMuxDeadline{5};
        constexpr GstClockTime kPullStep = 100 * GST_MSECOND;

        // 모든 반환 경로(예외 포함: out.append 의 std::bad_alloc)에서 파이프라인을 NULL 로 내린다.
        // NULL 이 되어야 qtmux 가 임시 파일을 닫고 streaming thread 가 끝난다. pipe 보다 뒤에 선언할 것(먼저 소멸).
        struct PipelineStop {
            GstElement* pipe;
            ~PipelineStop() { if (pipe) gst_element_set_state(pipe, GST_STATE_NULL); }
        };
        struct SampleDel { void operator()(GstSample* s) const { if (s) gst_sample_unref(s); } };
        struct MapGuard {   // append 가 던져도 unmap
            GstBuffer* buf;
            GstMapInfo* info;
            ~MapGuard() { gst_buffer_unmap(buf, info); }
        };

        // bus 에 ERROR 가 있으면 꺼내 문구를 남긴다(다른 종류의 메시지는 버려진다 — 여기서는 쓰지 않는다).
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

        // ---- faststart 임시 파일 (헤더 설명 참고) ----
        constexpr std::time_t kStaleSec = 600;   // 이보다 오래된 mux-* 는 죽은 프로세스의 잔여물

        // $TMPDIR(없으면 /tmp)/spatialcam-mux-<euid>: 없으면 0700 으로 만들고, 있으면 "내 소유 · 진짜 디렉터리 ·
        // group/other 권한 없음"을 확인한다(남이 미리 만들어 둔 디렉터리·심볼릭 링크로 파일을 가로채지 못하게).
        // 부모($TMPDIR)도 본다: 아래 lstat 확인 뒤에도 mkstemp·qtmux(faststart-file)는 경로로 다시 연다. 부모가
        // sticky 없이 남에게 쓰기 가능하면 그 사이에 우리 디렉터리를 rename·교체할 수 있다(TOCTOU). 그래서
        // sticky bit(/tmp 의 1777 — 남의 항목을 지우거나 바꾸지 못함)이 있거나, 소유자가 나 또는 root 이고
        // group/other 쓰기 권한이 없을 때만 쓴다. 링크는 따라간다(사용자가 고른 경로 — 대상 기준으로 판단).
        std::string privateMuxDir(std::string* why) {
            const char* t = std::getenv("TMPDIR");
            const std::string parent = (t && *t) ? t : "/tmp";
            const uid_t me = ::geteuid();
            struct stat ps{};
            if (::stat(parent.c_str(), &ps) != 0) {
                setErr(why, "stat temp parent " + parent + ": " + std::strerror(errno));
                return {};
            }
            // 규칙은 common/safe_parent.hpp (클립 스풀 root 의 부모와 같은 규칙)
            if (!edge::common::trustedParent(ps, me, ::getegid())) {
                setErr(why, "temp parent " + parent + " is not safe (want a directory owned by this user or root, "
                            "with the sticky bit or without other write / group write only for this user's group)");
                return {};
            }
            const std::string dir = parent + "/spatialcam-mux-" + std::to_string(me);
            if (::mkdir(dir.c_str(), 0700) != 0 && errno != EEXIST) {
                setErr(why, "mkdir " + dir + ": " + std::strerror(errno));
                return {};
            }
            struct stat st{};
            if (::lstat(dir.c_str(), &st) != 0) {
                setErr(why, "lstat " + dir + ": " + std::strerror(errno));
                return {};
            }
            if (!S_ISDIR(st.st_mode) || st.st_uid != me || (st.st_mode & 077) != 0) {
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
        // 내용 = [off + hdr, end). hdr 는 최상위 box 가 largesize(크기 필드 1 + 64비트 크기)일 때만 16.
        struct Box { std::size_t off = 0, end = 0, hdr = 8; };
        // [off, end) 안에서 type 인 첫 자식 box (moov 안쪽 box 는 32비트 크기만 쓴다)
        std::optional<Box> findChild(const std::string& b, std::size_t off, std::size_t end, const char* type) {
            while (off <= end && end - off >= 8) {
                const std::uint32_t size = rd32(b, off);
                if (size < 8 || size > end - off) return std::nullopt;   // off + size 로 쓰면 넘칠 수 있다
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
        const PipelineStop stop_on_exit{pipe.get()};   // 아래 모든 return·예외에서 NULL (tmp 삭제보다 먼저)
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
                return std::nullopt;
            }
        }
        gst_app_src_end_of_stream(GST_APP_SRC(src.get()));

        // 출력 수집. pull 이 빈손이면 EOS(정상 끝) → bus 의 ERROR(협상 실패·임시 파일 쓰기 실패 등) → 전체 기한 순으로 본다.
        // is_eos 는 "EOS 를 받았고 남은 샘플도 없음"이라, 빈손 직후에 샘플이 도착해도 잃지 않는다.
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
                // 버퍼를 못 읽으면 그 바이트가 빠진 MP4 가 된다(moov offset 이 어긋남) → 조용히 건너뛰지 않고 실패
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
        // EOS 까지 갔어도 오류가 남아 있으면 실패로 본다(예전과 같은 우선순위)
        if (bus_err.empty()) popBusError(bus.get(), bus_err);

        if (!bus_err.empty()) { setErr(error, "mux: " + bus_err); return std::nullopt; }
        if (!eos)             { setErr(error, "mux: timed out before EOS"); return std::nullopt; }
        if (out.empty())      { setErr(error, "mux: empty output"); return std::nullopt; }
        return out;   // duration 은 moov 에 정확히 들어 있다(예전 fMP4 의 moov duration 덮어쓰기 불필요)
    }

    std::optional<Mp4Check> verifyMp4Samples(const std::string& b, std::string* why) {
        auto fail = [&](std::string m) -> std::optional<Mp4Check> {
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
            if (!have_moov && b.compare(off + 4, 4, "moov") == 0) {
                moov = {off, static_cast<std::size_t>(off + size), hdr};   // largesize 면 자식은 off + 16 부터
                have_moov = true;
            }
            if (!have_mdat && b.compare(off + 4, 4, "mdat") == 0) { mdat_off = off; have_mdat = true; }
            off += size;
        }
        if (!have_moov || !have_mdat) return fail("moov or mdat missing");
        if (moov.off > mdat_off) return fail("moov after mdat (not faststart)");

        const auto trak = findChild(b, moov.off + moov.hdr, moov.end, "trak");
        if (!trak) return fail("no trak");
        if (findChild(b, trak->end, moov.end, "trak")) return fail("more than one track");
        const auto mdia = findChild(b, trak->off + 8, trak->end, "mdia");
        const auto mdhd = mdia ? findChild(b, mdia->off + 8, mdia->end, "mdhd") : std::nullopt;
        const auto minf = mdia ? findChild(b, mdia->off + 8, mdia->end, "minf") : std::nullopt;
        const auto stbl = minf ? findChild(b, minf->off + 8, minf->end, "stbl") : std::nullopt;
        if (!stbl) return fail("no stbl");
        const auto stsd = findChild(b, stbl->off + 8, stbl->end, "stsd");
        const auto stts = findChild(b, stbl->off + 8, stbl->end, "stts");
        const auto stsz = findChild(b, stbl->off + 8, stbl->end, "stsz");
        const auto stsc = findChild(b, stbl->off + 8, stbl->end, "stsc");
        auto stco = findChild(b, stbl->off + 8, stbl->end, "stco");
        const bool co64 = !stco;
        if (co64) stco = findChild(b, stbl->off + 8, stbl->end, "co64");
        if (!stsd || !stsz || !stsc || !stco) return fail("stsd/stsz/stsc/stco missing");
        if (!mdhd || !stts) return fail("mdhd or stts missing");
        // 아래의 "box 가 N 바이트 이상인가"는 end - off 로 본다(findChild 가 off + 8 <= end <= 파일 크기를 보장).
        auto boxLen = [](const Box& x) { return x.end - x.off; };

        // NAL 길이 바이트 수 = avcC 의 lengthSizeMinusOne + 1. 문자열 "avcC" 를 찾지 않고 구조대로 내려간다:
        // stsd = version/flags(4) + entry_count(4) + 첫 sample entry(avc1/avc3). entry 는 box 머리 8 +
        // SampleEntry 8(reserved 6 + data_reference_index 2) + visual 필드 70 = 86 바이트 뒤에 자식 box(avcC).
        // sample entry 는 정확히 1개만 받는다: 우리 mux 는 1개만 쓰고, 2개 이상이면 stsc 의 sample_description_index
        // 가 다른 entry(다른 NAL 길이 바이트 수)를 가리킬 수 있는데 아래 검사는 첫 entry 만 본다.
        if (boxLen(*stsd) < 16 + 8) return fail("stsd has no sample entry");
        const std::uint32_t n_entries = rd32(b, stsd->off + 12);
        if (n_entries != 1) return fail("stsd has " + std::to_string(n_entries) + " sample entries (want 1)");
        const std::size_t entry = stsd->off + 16;
        const std::uint32_t entry_size = rd32(b, entry);
        if (entry_size < 86 || entry_size > stsd->end - entry) return fail("bad sample entry size in stsd");
        const std::string entry_type = b.substr(entry + 4, 4);
        if (entry_type != "avc1" && entry_type != "avc3")
            return fail("sample entry is not avc1/avc3 (" + entry_type + ")");
        const auto avcc = findChild(b, entry + 86, entry + entry_size, "avcC");
        // avcC 내용: configurationVersion · profile · compatibility · level · (reserved 6비트 + lengthSizeMinusOne 2비트).
        // avc3 은 SPS/PPS 가 샘플 안(in-band)에 있어도 되지만 avcC box 자체(NAL 길이 바이트 수)는 둘 다 필수.
        if (!avcc || boxLen(*avcc) < 8 + 5)
            return fail("no avcC in the " + entry_type + " sample entry" +
                        (entry_type == "avc3" ? " (avc3 keeps SPS/PPS in-band but still needs avcC for the NAL length size)" : ""));
        const std::size_t len_bytes = (std::uint8_t(b[avcc->off + 8 + 4]) & 0x3) + 1;

        // 시간축: mdhd(FullBox) — version 0 은 32비트 시각이라 timescale 이 내용의 12, duration 16;
        // version 1 은 64비트 시각이라 timescale 20, duration 24 (내용 = box 머리 8 바이트 뒤).
        if (boxLen(*mdhd) < 8 + 4) return fail("short mdhd");
        const std::uint8_t mdhd_ver = std::uint8_t(b[mdhd->off + 8]);
        if (mdhd_ver > 1) return fail("unknown mdhd version " + std::to_string(mdhd_ver));
        if (boxLen(*mdhd) < (mdhd_ver == 1 ? 8u + 32u : 8u + 20u)) return fail("short mdhd");
        const std::uint32_t timescale = rd32(b, mdhd->off + 8 + (mdhd_ver == 1 ? 20 : 12));
        const std::uint64_t mdhd_dur = mdhd_ver == 1 ? rd64(b, mdhd->off + 8 + 24) : rd32(b, mdhd->off + 8 + 16);
        if (timescale == 0) return fail("mdhd timescale is 0");
        if (mdhd_dur == 0) return fail("mdhd duration is 0");

        // 표 머리: version/flags 4 바이트 뒤
        if (boxLen(*stsz) < 20) return fail("short stsz");
        const std::uint32_t fixed_size = rd32(b, stsz->off + 12);
        const std::uint32_t n_samples = rd32(b, stsz->off + 16);
        if (fixed_size == 0 && std::uint64_t(n_samples) * 4 > boxLen(*stsz) - 20) return fail("short stsz table");
        if (boxLen(*stsc) < 16) return fail("short stsc");
        const std::uint32_t n_stsc = rd32(b, stsc->off + 12);
        if (n_stsc == 0 || std::uint64_t(n_stsc) * 12 > boxLen(*stsc) - 16) return fail("bad stsc table");
        if (boxLen(*stco) < 16) return fail("short stco");
        const std::uint32_t n_chunks = rd32(b, stco->off + 12);
        if (std::uint64_t(n_chunks) * (co64 ? 8 : 4) > boxLen(*stco) - 16) return fail("short stco table");

        // stts: (sample_count, sample_delta) 쌍. 샘플 수는 stsz 와 같아야 하고, 길이(Σ count × delta)는 0 보다 커야 한다
        // — 위치·NAL 이 다 맞아도 delta 가 0 이면 플레이어에게는 길이 0 인 영상이다.
        if (boxLen(*stts) < 16) return fail("short stts");
        const std::uint32_t n_stts = rd32(b, stts->off + 12);
        if (std::uint64_t(n_stts) * 8 > boxLen(*stts) - 16) return fail("short stts table");
        std::uint64_t stts_samples = 0, stts_ticks = 0;
        for (std::uint32_t i = 0; i < n_stts; ++i) {
            const std::uint64_t count = rd32(b, stts->off + 16 + std::size_t(i) * 8);
            const std::uint64_t ticks = count * rd32(b, stts->off + 16 + std::size_t(i) * 8 + 4);   // 32 × 32 비트 → 안 넘침
            if (ticks > UINT64_MAX - stts_ticks) return fail("stts duration overflows");
            stts_samples += count;   // 항목 2^32 개 × 2^32 미만 → 안 넘침
            stts_ticks += ticks;
        }
        if (stts_samples != n_samples)
            return fail("stts has " + std::to_string(stts_samples) + " samples, stsz " + std::to_string(n_samples));
        if (stts_ticks == 0) return fail("stts duration is 0");

        auto sampleSize = [&](std::uint32_t i) {
            return fixed_size ? fixed_size : rd32(b, stsz->off + 20 + std::size_t(i) * 4);
        };
        auto stscFirst = [&](std::uint32_t e) { return rd32(b, stsc->off + 16 + std::size_t(e) * 12); };
        auto stscPer = [&](std::uint32_t e) { return rd32(b, stsc->off + 16 + std::size_t(e) * 12 + 4); };

        std::uint32_t s = 0, e = 0;
        for (std::uint32_t c = 0; c < n_chunks; ++c) {
            while (e + 1 < n_stsc && stscFirst(e + 1) <= c + 1) ++e;   // chunk 번호는 1 부터
            std::uint64_t pos = co64 ? rd64(b, stco->off + 16 + std::size_t(c) * 8) : rd32(b, stco->off + 16 + std::size_t(c) * 4);
            for (std::uint32_t k = 0; k < stscPer(e); ++k, ++s) {
                if (s >= n_samples) return fail("chunk tables describe more samples than stsz (" + std::to_string(n_samples) + ")");
                const std::uint64_t size = sampleSize(s);
                // pos + size 로 쓰면 co64 의 큰 offset 이 한 바퀴 돌아 통과할 수 있다 → 빼는 쪽으로 비교
                if (size == 0 || pos > b.size() || size > b.size() - pos)
                    return fail("sample " + std::to_string(s) + " outside the file (offset " + std::to_string(pos) + ")");
                // NAL 길이 사슬이 샘플을 정확히 채워야 한다 (여기부터 pos + size <= 파일 크기라 덧셈이 안전)
                bool idr = false;
                for (std::uint64_t q = pos, end = pos + size; q < end;) {
                    if (len_bytes > end - q) return fail("sample " + std::to_string(s) + ": truncated NAL length");
                    std::uint64_t len = 0;
                    for (std::size_t j = 0; j < len_bytes; ++j) len = (len << 8) | std::uint8_t(b[q + j]);
                    q += len_bytes;
                    if (len == 0 || len > end - q)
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
        // edts/elst(edit list)는 보지 않는다: 우리 mux 는 쓰지 않고, 재생 길이는 stts 로 잰다. 다른 도구가 만든
        // 파일의 elst 가 앞부분을 잘라 보이게 해도 duration_sec 는 그만큼 길게 나온다(구조 검사이지 재생 시뮬레이션이 아님).
        return Mp4Check{s, static_cast<double>(stts_ticks) / timescale};
    }

}