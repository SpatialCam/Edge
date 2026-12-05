// 클립 mux 자가 검증 (자동) — 카메라·모델·CUDA·서버·.env 불필요. GStreamer 만 쓴다(videotestsrc, x264enc,
// h264parse, mp4mux). clip_check 는 카메라가 있어야 돌고 사람이 결과를 봐야 해서, mux·검사 코드의 회귀를 따로 잡는다.
//
// 검증 항목:
//   1) 패킷 준비: videotestsrc → x264enc(byte-stream, AU 단위) 90 프레임 = 3 s, 첫 패킷 키프레임
//   2) muxMp4 성공, verifyMp4Samples: 샘플 수 = 패킷 수, 길이 3.0 s ± 1 프레임
//   3) 배치: ftyp 로 시작, moov 가 mdat 앞, moof 없음 (faststart — 12-03 fMP4 결함의 반대 조건)
//   4) 임시 디렉터리 $TMPDIR/spatialcam-mux-<euid>: mode 0700, mux 뒤 비어 있음
//   5) 손상 거부(좋은 파일의 복사본마다 한 곳만): stsz 항목 +1 / chunk offset +4 / mdat 중간에서 잘림 /
//      끝에 moof 추가 / 첫 샘플의 IDR(NAL 5)을 non-IDR(1)로. + moov 를 largesize(16바이트 머리)로 바꾼 파일은 통과
//   6) 키프레임으로 시작하지 않는 패킷·빈 입력은 거부, H.264 가 아닌 입력은 5 s 기한을 다 쓰지 않고 실패
//   7) 임시 디렉터리의 부모(TOCTOU): 0777(sticky 없음) → 부모를 이유로 실패하고 아무것도 만들지 않음,
//      1777(sticky) → 성공, 부모가 없음 → 실패
//   8) 녹화 조각(muxSegment, MPEG-TS): GOP 3개를 조각 3개로 — 구조 검사 통과, 프레임 수 = 패킷 수, PTS 가 run 기준으로
//      이어짐(경계 간격 = 프레임 하나), run 기준을 옮기면 그만큼 밀림, 키프레임으로 시작하지 않는 조각·빈 조각·run 기준보다
//      앞선 조각 거부, fmp4 는 형식 전환만 확인(내용은 fmp4_segment_check), 손상 거부(길이 / sync / continuity counter / 첫 프레임 non-IDR / 두 조각을 한 파일로)
//   9) StayPackager: RawSegment → TS → 메모리 스풀. 스풀 키(<run>-s<index>, 시작 시각, .ts), run 기준 시간축, 메타(14–18,
//      event_wall_ms = start, keyframe·extra 없음), 마감 사유·truncated 전달, mux 안 되는 형식은 버림, 워커 drain
//      fMP4 init 변화 감지: 같은 run + 같은 init → 0, 같은 run + 다른 SPS(해상도) → 1(조각은 그대로 스풀), 새 run → 0,
//      메타의 segment_init_size = 스풀된 조각의 실제 ftyp + moov 길이
//
// TMPDIR 은 시험 동안 mkdtemp 로 만든 디렉터리(0700, 내 소유)로 돌린다 → /tmp 를 건드리지 않고, 같은 기기에서 도는
// edge_capture 의 임시 파일과 섞이지 않는다. 끝나면 지우고 TMPDIR 을 되돌린다.
//
// 실행: ./clip_mux_check   (실패 시 exit 1)

#include "clip/mp4_muxer.hpp"
#include "clip/clip_spool.hpp"
#include "clip/i_clip_sender.hpp"
#include "clip/segment_muxer.hpp"
#include "clip/stay_packager.hpp"

#include <gst/gst.h>
#include <gst/app/gstappsink.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <system_error>
#include <vector>

#include <dirent.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

using namespace edge;

namespace {

    int g_pass = 0, g_fail = 0;

#define CHECK(cond, ...)                                                        \
    do {                                                                        \
        if (cond) { ++g_pass; }                                                 \
        else {                                                                  \
            ++g_fail;                                                           \
            std::printf("  FAIL %s:%d: %s — ", __FILE__, __LINE__, #cond);      \
            std::printf(__VA_ARGS__);                                           \
            std::printf("\n");                                                  \
        }                                                                       \
    } while (0)

    constexpr int kFrames = 90;
    constexpr int kFps = 30;

    std::vector<clip::PacketPtr> g_packets;
    std::string g_good;   // 정상 MP4 — 손상 시험은 이것의 복사본을 고친다

    bool contains(const std::string& s, const std::string& needle) { return s.find(needle) != std::string::npos; }

    std::uint32_t rd32(const std::string& b, std::size_t o) {
        return (std::uint32_t(std::uint8_t(b[o])) << 24) | (std::uint32_t(std::uint8_t(b[o + 1])) << 16) |
               (std::uint32_t(std::uint8_t(b[o + 2])) << 8) | std::uint32_t(std::uint8_t(b[o + 3]));
    }
    void wr32(std::string& b, std::size_t o, std::uint32_t v) {
        b[o] = char(v >> 24); b[o + 1] = char(v >> 16); b[o + 2] = char(v >> 8); b[o + 3] = char(v);
    }
    std::string be32(std::uint32_t v) {
        std::string s(4, '\0');
        wr32(s, 0, v);
        return s;
    }

    std::string muxDir() {
        const char* t = std::getenv("TMPDIR");
        return std::string((t && *t) ? t : "/tmp") + "/spatialcam-mux-" + std::to_string(::geteuid());
    }
    // 디렉터리 항목 수(. 과 .. 제외). 열 수 없으면 -1.
    int countEntries(const std::string& dir) {
        DIR* d = ::opendir(dir.c_str());
        if (!d) return -1;
        int n = 0;
        while (const dirent* e = ::readdir(d))
            if (std::strcmp(e->d_name, ".") != 0 && std::strcmp(e->d_name, "..") != 0) ++n;
        ::closedir(d);
        return n;
    }
    // 권한 비트(sticky 포함). 없으면 -1.
    int modeOf(const std::string& p) {
        struct stat st{};
        if (::lstat(p.c_str(), &st) != 0) return -1;
        return S_ISDIR(st.st_mode) ? int(st.st_mode & 07777) : -1;
    }

    // ---- 진짜 H.264 패킷 (카메라 없이) ----
    // tune=zerolatency 는 sliced-threads 라 프레임 1장이 slice NAL 여러 개일 수 있다(아래 non-IDR 시험이 전부 바꾸는 이유).
    bool makePackets(std::vector<clip::PacketPtr>& out, std::string& why, int width = 320, int height = 240) {
        const std::string desc =
            "videotestsrc num-buffers=" + std::to_string(kFrames) + " is-live=false "
            "! video/x-raw,width=" + std::to_string(width) + ",height=" + std::to_string(height) +
            ",framerate=" + std::to_string(kFps) + "/1 "
            "! x264enc tune=zerolatency speed-preset=ultrafast key-int-max=30 bframes=0 "
            "! video/x-h264,stream-format=byte-stream,alignment=au "
            "! appsink name=sink sync=false";
        GError* err = nullptr;
        GstElement* pipe = gst_parse_launch(desc.c_str(), &err);
        if (err || !pipe) {
            why = std::string("parse: ") + (err ? err->message : "unknown");
            if (err) g_error_free(err);
            if (pipe) gst_object_unref(pipe);
            return false;
        }
        GstElement* sink = gst_bin_get_by_name(GST_BIN(pipe), "sink");
        gst_element_set_state(pipe, GST_STATE_PLAYING);

        const std::uint64_t frame_ns = 1'000'000'000ULL / kFps;
        for (;;) {
            GstSample* s = gst_app_sink_try_pull_sample(GST_APP_SINK(sink), 5 * GST_SECOND);
            if (!s) break;   // EOS 또는 오류 — 아래에서 구분
            GstBuffer* b = gst_sample_get_buffer(s);
            GstMapInfo m;
            if (b && gst_buffer_map(b, &m, GST_MAP_READ)) {
                auto p = std::make_shared<capture::EncodedPacket>();
                p->data.assign(m.data, m.data + m.size);
                // PTS 를 그대로 steady 시각으로 쓴다(+1 s: 0 이 아닌 기준에서 시작해도 mux 가 0 부터 다시 매기는지).
                const std::uint64_t pts = GST_BUFFER_PTS_IS_VALID(b) ? GST_BUFFER_PTS(b) : out.size() * frame_ns;
                p->pts_steady_ns = pts + 1'000'000'000ULL;
                p->duration_ns = GST_BUFFER_DURATION_IS_VALID(b) ? GST_BUFFER_DURATION(b) : 0;
                p->keyframe = !GST_BUFFER_FLAG_IS_SET(b, GST_BUFFER_FLAG_DELTA_UNIT);
                gst_buffer_unmap(b, &m);
                out.push_back(std::move(p));
            }
            gst_sample_unref(s);
        }
        const bool eos = gst_app_sink_is_eos(GST_APP_SINK(sink));
        if (!eos) {
            why = "encoder pipeline did not reach EOS";
            if (GstBus* bus = gst_element_get_bus(pipe)) {
                if (GstMessage* msg = gst_bus_pop_filtered(bus, GST_MESSAGE_ERROR)) {
                    GError* e = nullptr;
                    gst_message_parse_error(msg, &e, nullptr);
                    if (e) { why += std::string(": ") + e->message; g_error_free(e); }
                    gst_message_unref(msg);
                }
                gst_object_unref(bus);
            }
        }
        gst_element_set_state(pipe, GST_STATE_NULL);
        gst_object_unref(sink);
        gst_object_unref(pipe);
        return eos;
    }

    // ---- MP4 읽기 (시험 쪽 — 검사 대상 코드와 따로 짠다) ----
    struct Top { std::string type; std::size_t off = 0, size = 0; };
    // 최상위 box 목록 (32비트 크기만 — mux 출력은 작다). 크기가 이상하면 거기서 멈춘다.
    std::vector<Top> topBoxes(const std::string& b) {
        std::vector<Top> v;
        for (std::size_t off = 0; off + 8 <= b.size();) {
            const std::size_t size = rd32(b, off);
            if (size < 8 || size > b.size() - off) break;
            v.push_back({b.substr(off + 4, 4), off, size});
            off += size;
        }
        return v;
    }

    struct Layout {
        std::size_t moov_off = 0, moov_size = 0, mdat_off = 0, mdat_size = 0;
        std::size_t stsz = 0, stco = 0;        // box 시작 위치
        bool co64 = false;
        std::uint32_t n_samples = 0, n_chunks = 0;
        std::size_t first_pos = 0, first_size = 0;   // 첫 샘플
    };
    // moov 안에서 type 문자열로 box 를 찾는다(시험용 — moov 는 작고 mdat 보다 앞이라 우연히 겹칠 일이 없다).
    std::size_t findInMoov(const std::string& b, const Layout& L, const char* type) {
        const std::size_t p = b.find(type, L.moov_off + 8);
        if (p == std::string::npos || p + 4 > L.moov_off + L.moov_size) return std::string::npos;
        return p - 4;
    }
    bool parseLayout(const std::string& b, Layout& L, std::string& why) {
        bool moov = false, mdat = false;
        for (const auto& t : topBoxes(b)) {
            if (t.type == "moov" && !moov) { L.moov_off = t.off; L.moov_size = t.size; moov = true; }
            if (t.type == "mdat" && !mdat) { L.mdat_off = t.off; L.mdat_size = t.size; mdat = true; }
        }
        if (!moov || !mdat) { why = "moov or mdat not found at top level"; return false; }
        L.stsz = findInMoov(b, L, "stsz");
        L.stco = findInMoov(b, L, "stco");
        if (L.stco == std::string::npos) { L.stco = findInMoov(b, L, "co64"); L.co64 = true; }
        if (L.stsz == std::string::npos || L.stco == std::string::npos) { why = "stsz or stco/co64 not found"; return false; }
        if (rd32(b, L.stsz + 12) != 0) { why = "stsz uses a fixed sample size"; return false; }
        L.n_samples = rd32(b, L.stsz + 16);
        L.n_chunks = rd32(b, L.stco + 12);
        if (L.n_samples == 0 || L.n_chunks == 0) { why = "empty sample tables"; return false; }
        if (L.co64 && rd32(b, L.stco + 16) != 0) { why = "co64 offset above 4 GB"; return false; }
        L.first_pos = rd32(b, L.stco + 16 + (L.co64 ? 4 : 0));   // co64 는 아래 32비트
        L.first_size = rd32(b, L.stsz + 20);
        if (L.first_pos > b.size() || L.first_size > b.size() - L.first_pos) { why = "first sample outside the file"; return false; }
        return true;
    }
    // chunk offset 표의 i 번째에 delta 를 더한다 (co64 는 아래 32비트 — 파일이 작아 올림 없음)
    void shiftChunk(std::string& b, const Layout& L, std::size_t stco, std::uint32_t i, std::uint32_t delta) {
        const std::size_t o = stco + 16 + std::size_t(i) * (L.co64 ? 8 : 4) + (L.co64 ? 4 : 0);
        wr32(b, o, rd32(b, o) + delta);
    }

    // 거부되어야 하는 파일: nullopt + 사유. expect 가 있으면 사유에 그 말이 들어 있어야 한다.
    void expectRejected(const std::string& bytes, const char* what, const char* expect) {
        std::string why;
        const auto r = clip::verifyMp4Samples(bytes, &why);
        CHECK(!r, "%s: accepted with %zu samples", what, r ? r->samples : std::size_t(0));
        CHECK(!why.empty() && (!expect || contains(why, expect)), "%s: reason '%s' (want '%s')", what, why.c_str(),
              expect ? expect : "any");
    }

    void testPackets() {
        std::printf("[1] H.264 packets from videotestsrc ! x264enc\n");
        std::string why;
        const bool ok = makePackets(g_packets, why);
        CHECK(ok, "%s", why.c_str());
        CHECK(g_packets.size() == std::size_t(kFrames), "got %zu packets, want %d", g_packets.size(), kFrames);
        CHECK(!g_packets.empty() && g_packets.front()->keyframe, "first packet is not a keyframe");
    }

    void testMuxAndVerify() {
        std::printf("[2] muxMp4 + verifyMp4Samples\n");
        std::string err;
        const auto t0 = std::chrono::steady_clock::now();
        auto mp4 = clip::muxMp4(g_packets, &err);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        CHECK(mp4.has_value(), "mux failed: %s", err.c_str());
        if (!mp4) return;
        g_good = std::move(*mp4);
        std::printf("    %zu packets -> %zu bytes, mux %.1f ms\n", g_packets.size(), g_good.size(), ms);

        std::string why;
        const auto chk = clip::verifyMp4Samples(g_good, &why);
        CHECK(chk.has_value(), "verify failed: %s", why.c_str());
        if (!chk) return;
        CHECK(chk->samples == g_packets.size(), "samples %zu, packets %zu", chk->samples, g_packets.size());
        const double want = double(kFrames) / kFps;
        CHECK(std::fabs(chk->duration_sec - want) <= 1.0 / kFps + 1e-3, "duration %.4f s, want %.1f s +- 1 frame",
              chk->duration_sec, want);
    }

    void testLayout() {
        std::printf("[3] faststart layout\n");
        CHECK(g_good.size() >= 8 && g_good.compare(4, 4, "ftyp") == 0, "does not start with ftyp");
        std::size_t covered = 0;
        int moov = -1, mdat = -1, moof = 0, i = 0;
        for (const auto& t : topBoxes(g_good)) {
            if (t.type == "moov" && moov < 0) moov = i;
            if (t.type == "mdat" && mdat < 0) mdat = i;
            if (t.type == "moof") ++moof;
            covered = t.off + t.size;
            ++i;
        }
        CHECK(covered == g_good.size(), "top-level boxes cover %zu of %zu bytes", covered, g_good.size());
        CHECK(moov >= 0 && mdat >= 0 && moov < mdat, "moov index %d, mdat index %d (want moov first)", moov, mdat);
        CHECK(moof == 0, "%d moof box(es) — fragmented output", moof);
    }

    void testTempDir() {
        std::printf("[4] private temp dir\n");
        const std::string dir = muxDir();
        CHECK(modeOf(dir) == 0700, "%s mode %o, want 700", dir.c_str(), unsigned(modeOf(dir)));
        CHECK(countEntries(dir) == 0, "%s has %d entries after mux, want 0", dir.c_str(), countEntries(dir));
    }

    void testCorruptions() {
        std::printf("[5] corrupted files are rejected\n");
        Layout L;
        std::string why;
        const bool ok = !g_good.empty() && parseLayout(g_good, L, why);
        CHECK(ok, "cannot read the good file: %s", why.c_str());
        if (!ok) return;
        CHECK(L.n_samples == g_packets.size(), "stsz count %u, packets %zu", L.n_samples, g_packets.size());

        {   // 샘플 크기 하나가 1 바이트 큼 → NAL 길이 사슬이 샘플을 채우지 못한다
            std::string b = g_good;
            wr32(b, L.stsz + 20, rd32(b, L.stsz + 20) + 1);
            expectRejected(b, "stsz entry +1", nullptr);
        }
        {   // chunk 위치가 4 바이트 밀림 → NAL 길이 자리에 payload 가 읽힌다 (12-03 결함과 같은 모양)
            std::string b = g_good;
            shiftChunk(b, L, L.stco, 0, 4);
            expectRejected(b, "chunk offset +4", nullptr);
        }
        {   // 업로드가 중간에 끊긴 파일
            std::string b = g_good.substr(0, L.mdat_off + L.mdat_size / 2);
            expectRejected(b, "truncated in mdat", nullptr);
        }
        {   // fragment 가 섞인 출력 (크기 8 짜리 빈 moof 면 충분 — 최상위 순회가 끝까지 가는지도 본다)
            std::string b = g_good + be32(8) + "moof";
            expectRejected(b, "moof appended", "moof");
        }
        {   // 첫 샘플의 IDR slice 를 전부 non-IDR 로 (NAL 머리의 type 5 → 1, forbidden_zero_bit·nal_ref_idc 유지)
            std::string b = g_good;
            int idr = 0;
            bool walked = true;
            for (std::size_t q = L.first_pos, end = L.first_pos + L.first_size; q < end;) {
                if (end - q < 5) { walked = false; break; }
                const std::size_t len = rd32(b, q);   // h264parse 의 avc 출력은 길이 4 바이트
                if (len == 0 || len > end - q - 4) { walked = false; break; }
                const std::uint8_t h = std::uint8_t(b[q + 4]);
                if ((h & 0x1F) == 5) { b[q + 4] = char((h & 0xE0) | 1); ++idr; }
                q += 4 + len;
            }
            CHECK(walked && idr > 0, "first sample: NAL walk %s, %d IDR NAL(s)", walked ? "ok" : "broken", idr);
            expectRejected(b, "first sample non-IDR", "IDR");
        }
        {   // stsd entry_count 2 → 첫 entry 만 보는 검사가 다른 entry 를 놓치지 않게 거부 (post-freeze A)
            const std::size_t stsd = findInMoov(g_good, L, "stsd");
            CHECK(stsd != std::string::npos && rd32(g_good, stsd + 12) == 1, "stsd with one entry not found in the good file");
            if (stsd != std::string::npos) {
                std::string b = g_good;
                wr32(b, stsd + 12, 2);
                expectRejected(b, "stsd entry_count 2", "sample entries");
            }
        }
        // 표·상자 손상 (리뷰 후속): 각각 정상 파일의 복사본에서 한 가지만 바꾼다
        const std::size_t stts = findInMoov(g_good, L, "stts");
        CHECK(stts != std::string::npos && rd32(g_good, stts + 12) > 0, "stts not found in the good file");
        if (stts != std::string::npos && rd32(g_good, stts + 12) > 0) {
            {   // stts 샘플 수 ≠ stsz 샘플 수
                std::string b = g_good;
                wr32(b, stts + 16, rd32(b, stts + 16) + 1);
                expectRejected(b, "stts count != stsz", "stts");
            }
            {   // 길이 0: 모든 delta = 0 (위치·NAL 은 멀쩡해도 플레이어에겐 길이 0 영상)
                std::string b = g_good;
                for (std::uint32_t i = 0; i < rd32(b, stts + 12); ++i) wr32(b, stts + 16 + std::size_t(i) * 8 + 4, 0);
                expectRejected(b, "stts duration 0", "duration");
            }
        }
        for (const char* box : {"mdhd", "avcC"}) {   // 필수 box 가 없음: type 을 free 로 바꾼다(크기 그대로)
            const std::size_t at = findInMoov(g_good, L, box);
            CHECK(at != std::string::npos, "%s not found in the good file", box);
            if (at == std::string::npos) continue;
            std::string b = g_good;
            b.replace(at + 4, 4, "free");
            expectRejected(b, (std::string(box) + " missing").c_str(), box);
        }
        if (!L.co64) {   // stco → co64 로 다시 쓴 파일(정상)은 통과, 첫 offset 이 2^64 근처면(pos + size 가 한 바퀴) 거부
            const std::uint32_t n = L.n_chunks, grow = 4 * n;
            std::string b = g_good;
            // stco 를 품은 상자들(moov > trak > mdia > minf > stbl)의 크기를 늘린다 — 모두 stco 보다 앞에서 시작
            for (const char* box : {"trak", "mdia", "minf", "stbl"}) {
                const std::size_t at = findInMoov(b, L, box);
                if (at != std::string::npos && at < L.stco) wr32(b, at, rd32(b, at) + grow);
            }
            wr32(b, L.moov_off, rd32(b, L.moov_off) + grow);
            std::string co64 = be32(16 + 8 * n) + "co64" + b.substr(L.stco + 8, 8);   // version/flags + entry_count
            for (std::uint32_t i = 0; i < n; ++i) co64 += be32(0) + be32(rd32(g_good, L.stco + 16 + std::size_t(i) * 4) + grow);
            b = b.substr(0, L.stco) + co64 + b.substr(L.stco + 16 + std::size_t(n) * 4);
            std::string w;
            const auto r = clip::verifyMp4Samples(b, &w);
            CHECK(r && r->samples == g_packets.size(), "co64 rewrite: %s (samples %zu)", w.c_str(),
                  r ? r->samples : std::size_t(0));
            wr32(b, L.stco + 16, 0xFFFFFFFFu);   // 첫 offset = 2^64 - 16: offset + size 가 넘쳐 작은 값이 된다
            wr32(b, L.stco + 20, 0xFFFFFFF0u);
            expectRejected(b, "co64 offset near 2^64", "outside");
        }
        {   // moov 를 largesize 머리(크기 필드 1 + 64비트 크기)로 다시 쓴 파일은 같은 내용이므로 통과해야 한다.
            // 머리가 8 바이트 늘어 mdat 가 밀리므로 chunk offset 을 전부 +8.
            std::string b = g_good.substr(0, L.moov_off) + be32(1) + "moov" + be32(0) +
                            be32(std::uint32_t(L.moov_size + 8)) + g_good.substr(L.moov_off + 8, L.moov_size - 8) +
                            g_good.substr(L.moov_off + L.moov_size);
            for (std::uint32_t i = 0; i < L.n_chunks; ++i) shiftChunk(b, L, L.stco + 8, i, 8);
            std::string w;
            const auto r = clip::verifyMp4Samples(b, &w);
            CHECK(r && r->samples == g_packets.size(), "largesize moov: %s (samples %zu)", w.c_str(),
                  r ? r->samples : std::size_t(0));
        }
    }

    void testBadInput() {
        std::printf("[6] bad input\n");
        {
            const bool pre = g_packets.size() > 1 && !g_packets[1]->keyframe;
            CHECK(pre, "second packet is a keyframe — cannot build a non-keyframe start");
            if (pre) {
                const std::vector<clip::PacketPtr> tail(g_packets.begin() + 1, g_packets.end());
                std::string err;
                const auto r = clip::muxMp4(tail, &err);
                CHECK(!r && contains(err, "keyframe"), "non-keyframe start: %s, error '%s'", r ? "muxed" : "refused",
                      err.c_str());
            }
            std::string err;
            const auto r = clip::muxMp4({}, &err);
            CHECK(!r && !err.empty(), "empty input: %s", r ? "muxed" : "refused without a reason");
        }
        {   // H.264 가 아닌 bytes: 파이프라인이 오류를 내거나 빈 출력으로 끝난다 — 어느 쪽이든 실패여야 하고,
            // 전체 기한(5 s)을 다 기다리지 않아야 한다.
            std::vector<clip::PacketPtr> junk;
            for (int i = 0; i < 3; ++i) {
                auto p = std::make_shared<capture::EncodedPacket>();
                p->data.assign(std::size_t(4096), std::uint8_t(0x55));
                p->pts_steady_ns = 1'000'000'000ULL + std::uint64_t(i) * 33'333'333ULL;
                p->duration_ns = 33'333'333ULL;
                p->keyframe = (i == 0);
                junk.push_back(std::move(p));
            }
            std::string err;
            const auto t0 = std::chrono::steady_clock::now();
            const auto r = clip::muxMp4(junk, &err);
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            CHECK(!r && !err.empty(), "junk input: %s (%zu bytes)", r ? "muxed" : "failed without a reason",
                  r ? r->size() : std::size_t(0));
            // 판정은 사유 문구로: bus 오류로 끝나야지 전체 기한(5 s)까지 기다리면 안 된다. 시간은 느린 기기·부하를
            // 감안해 기한보다 조금 짧게만 본다(벽시계 3 s 는 Jetson 이 바쁠 때 흔들릴 수 있었다).
            CHECK(err.find("timed out") == std::string::npos && sec < 4.5,
                  "junk input ended by a pipeline error, not the deadline (%.2f s, '%s')", sec, err.c_str());
            CHECK(countEntries(muxDir()) == 0, "temp file left after a failed mux (%d entries)", countEntries(muxDir()));
        }
    }

    void testTempParent(const std::string& base) {
        std::printf("[7] temp parent (TOCTOU)\n");
        const std::string open_dir = base + "/open", sticky_dir = base + "/sticky", missing = base + "/missing";
        // chmod 로 맞춘다 — mkdir 의 mode 는 umask 에 깎인다
        const bool made = ::mkdir(open_dir.c_str(), 0700) == 0 && ::chmod(open_dir.c_str(), 0777) == 0 &&
                          ::mkdir(sticky_dir.c_str(), 0700) == 0 && ::chmod(sticky_dir.c_str(), 01777) == 0;
        CHECK(made && modeOf(open_dir) == 0777 && modeOf(sticky_dir) == 01777, "cannot prepare test dirs under %s",
              base.c_str());
        if (!made) return;
        const std::string sub = "/spatialcam-mux-" + std::to_string(::geteuid());

        {   // 남이 쓸 수 있고 sticky 가 없는 부모: 우리 디렉터리를 바꿔치기할 수 있다 → 쓰지 않는다
            ::setenv("TMPDIR", open_dir.c_str(), 1);
            std::string err;
            const auto r = clip::muxMp4(g_packets, &err);
            CHECK(!r && contains(err, "parent") && contains(err, open_dir), "0777 parent: %s, error '%s'",
                  r ? "muxed" : "refused", err.c_str());
            CHECK(countEntries(open_dir) == 0, "0777 parent: %d entries created inside", countEntries(open_dir));
        }
        {   // sticky(/tmp 와 같은 1777): 남이 우리 항목을 지우거나 바꾸지 못한다 → 쓴다
            ::setenv("TMPDIR", sticky_dir.c_str(), 1);
            std::string err, why;
            const auto r = clip::muxMp4(g_packets, &err);
            CHECK(r.has_value(), "1777 parent: mux failed: %s", err.c_str());
            const auto chk = r ? clip::verifyMp4Samples(*r, &why) : std::nullopt;
            CHECK(chk && chk->samples == g_packets.size(), "1777 parent: verify %s", why.c_str());
            CHECK(modeOf(sticky_dir + sub) == 0700 && countEntries(sticky_dir + sub) == 0,
                  "1777 parent: mux dir mode %o, %d entries", unsigned(modeOf(sticky_dir + sub)),
                  countEntries(sticky_dir + sub));
        }
        {   // 부모가 없음
            ::setenv("TMPDIR", missing.c_str(), 1);
            std::string err;
            const auto r = clip::muxMp4(g_packets, &err);
            CHECK(!r && contains(err, "parent"), "missing parent: %s, error '%s'", r ? "muxed" : "refused", err.c_str());
        }
    }

}

    // ---- 녹화 조각 (muxSegment) ----
    // g_packets(90 프레임, GOP 30)를 키프레임에서 3 조각으로 나눠 run 기준으로 mux 한다.
    std::vector<std::vector<clip::PacketPtr>> splitAtKeyframes(const std::vector<clip::PacketPtr>& in) {
        std::vector<std::vector<clip::PacketPtr>> out;
        for (const auto& p : in) {
            if (p->keyframe || out.empty()) out.emplace_back();
            out.back().push_back(p);
        }
        return out;
    }

    void testSegments() {
        std::printf("[8] recording segments (muxSegment: MPEG-TS)\n");
        const auto parts = splitAtKeyframes(g_packets);
        CHECK(parts.size() == 3, "want 3 GOPs, got %zu", parts.size());
        if (parts.size() != 3) return;
        const std::uint64_t base = g_packets.front()->pts_steady_ns;
        const std::uint64_t frame_ns = 1'000'000'000ULL / kFps;
        const std::uint64_t frame_90k = 90000 / kFps;

        std::vector<std::string> ts;
        std::vector<clip::TsCheck> chk;
        for (std::size_t i = 0; i < parts.size(); ++i) {
            clip::SegmentMuxRequest rq;
            rq.packets = &parts[i];
            rq.run_base_ns = base;
            rq.segment_index = static_cast<std::uint32_t>(i);
            rq.end_ns = i + 1 < parts.size() ? parts[i + 1].front()->pts_steady_ns : 0;
            std::string err;
            const auto t0 = std::chrono::steady_clock::now();
            auto seg = clip::muxSegment(clip::SegmentFormat::Ts, rq, &err);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            CHECK(seg.has_value(), "segment %zu mux failed: %s", i, err.c_str());
            if (!seg) return;
            CHECK(seg->content_type == "video/mp2t" && seg->ext == ".ts" && seg->init_size == 0,
                  "segment %zu: content type %s ext %s init %u (want video/mp2t, .ts, 0)", i, seg->content_type.c_str(),
                  seg->ext.c_str(), seg->init_size);
            std::string why;
            const auto c = clip::verifyTsSegment(seg->bytes, &why);
            CHECK(c.has_value(), "segment %zu verify failed: %s", i, why.c_str());
            if (!c) return;
            std::printf("    segment %zu: %zu packets -> %zu bytes, mux %.1f ms, pts %llu..%llu\n", i, parts[i].size(),
                        seg->bytes.size(), ms, static_cast<unsigned long long>(c->first_pts_90k),
                        static_cast<unsigned long long>(c->last_pts_90k));
            CHECK(c->frames == parts[i].size(), "segment %zu: %zu frames, %zu packets", i, c->frames, parts[i].size());
            ts.push_back(std::move(seg->bytes));
            chk.push_back(*c);
        }
        // 시간축은 run 기준으로 이어진다: 조각 k 의 첫 PTS − 조각 0 의 첫 PTS = 두 패킷의 steady 간격(90 kHz, ±1 tick),
        // 조각 경계의 간격 = 프레임 하나. mux 가 모든 조각에 같은 상수를 더하는 것은 괜찮다(차이만 본다).
        for (std::size_t i = 1; i < chk.size(); ++i) {
            const std::uint64_t want = clip::nsTo90k(parts[i].front()->pts_steady_ns - base);
            const std::uint64_t got = chk[i].first_pts_90k - chk[0].first_pts_90k;
            CHECK(got + 1 >= want && got <= want + 1, "segment %zu starts at +%llu ticks, want +%llu (run timeline)", i,
                  static_cast<unsigned long long>(got), static_cast<unsigned long long>(want));
            const std::uint64_t gap = chk[i].first_pts_90k - chk[i - 1].last_pts_90k;
            CHECK(gap + 1 >= frame_90k && gap <= frame_90k + 1, "boundary %zu: gap %llu ticks, want one frame (%llu)", i,
                  static_cast<unsigned long long>(gap), static_cast<unsigned long long>(frame_90k));
        }
        // 같은 조각을 다른 run 기준으로 mux 하면 그만큼 밀린다(조각마다 0 부터 다시 매기지 않는다)
        {
            clip::SegmentMuxRequest rq;
            rq.packets = &parts[0];
            rq.run_base_ns = base - 10 * frame_ns;
            std::string err;
            const auto seg = clip::muxSegment(clip::SegmentFormat::Ts, rq, &err);
            const auto c = seg ? clip::verifyTsSegment(seg->bytes) : std::nullopt;
            CHECK(c && c->first_pts_90k - chk[0].first_pts_90k + 1 >= 10 * frame_90k &&
                      c->first_pts_90k - chk[0].first_pts_90k <= 10 * frame_90k + 1,
                  "an earlier run base shifts the segment by 10 frames (%lld ticks)",
                  c ? static_cast<long long>(c->first_pts_90k - chk[0].first_pts_90k) : -1LL);
        }

        // 거부: 키프레임으로 시작하지 않음 · 빈 입력 · run 기준보다 앞
        {
            std::vector<clip::PacketPtr> tail(parts[0].begin() + 1, parts[0].end());
            clip::SegmentMuxRequest rq;
            rq.packets = &tail;
            rq.run_base_ns = base;
            std::string err;
            CHECK(!clip::muxSegment(clip::SegmentFormat::Ts, rq, &err) && contains(err, "keyframe"),
                  "a segment that does not start with a keyframe must be rejected (%s)", err.c_str());
            std::vector<clip::PacketPtr> none;
            rq.packets = &none;
            CHECK(!clip::muxSegment(clip::SegmentFormat::Ts, rq, &err), "an empty segment must be rejected");
            rq.packets = &parts[0];
            rq.run_base_ns = base + 1;
            CHECK(!clip::muxSegment(clip::SegmentFormat::Ts, rq, &err) && contains(err, "run base"),
                  "a segment before the run base must be rejected (%s)", err.c_str());
        }
        // 형식 전환: fmp4 는 video/mp4 + init 길이로 나온다(내용 검사는 fmp4_segment_check). 이름 ↔ 형식.
        {
            clip::SegmentMuxRequest rq;
            rq.packets = &parts[0];
            rq.run_base_ns = base;
            std::string err;
            const auto seg = clip::muxSegment(clip::SegmentFormat::Fmp4, rq, &err);
            if (seg) {
                CHECK(seg->content_type == "video/mp4" && seg->ext == ".mp4" && seg->init_size > 0 &&
                          seg->init_size < seg->bytes.size(),
                      "fmp4 segment: content type %s ext %s init %u of %zu bytes", seg->content_type.c_str(),
                      seg->ext.c_str(), seg->init_size, seg->bytes.size());
            } else {
                CHECK(!err.empty(), "a format that cannot mux must say why");
                std::printf("    fmp4: %s\n", err.c_str());
            }
            CHECK(clip::parseSegmentFormat("ts") == clip::SegmentFormat::Ts &&
                      clip::parseSegmentFormat("fmp4") == clip::SegmentFormat::Fmp4 && !clip::parseSegmentFormat("mp4") &&
                      std::string(clip::segmentFormatName(clip::SegmentFormat::Ts)) == "ts" &&
                      std::string(clip::segmentFormatName(clip::SegmentFormat::Fmp4)) == "fmp4",
                  "format names: ts / fmp4, anything else is unknown");
        }

        // 손상 거부 (좋은 조각의 복사본마다 한 곳만)
        const auto rejected = [&](std::string bytes, const char* what, const char* expect) {
            std::string why;
            const auto c = clip::verifyTsSegment(bytes, &why);
            CHECK(!c.has_value() && contains(why, expect), "%s: want rejection with '%s', got %s", what, expect,
                  c ? "accepted" : why.c_str());
        };
        const std::string& good = ts[0];
        rejected(good.substr(0, good.size() - 1), "one byte short", "188");
        rejected(std::string(), "empty", "188");
        {
            std::string b = good;
            b[188 * 3] = 0x48;
            rejected(b, "sync byte broken", "sync");
        }
        // 비디오 PID 의 두 번째 패킷을 지움 → continuity counter 가 건너뛴다
        {
            const auto* d = reinterpret_cast<const std::uint8_t*>(good.data());
            const auto pidOf = [&](std::size_t i) { return ((d[i * 188 + 1] & 0x1F) << 8) | d[i * 188 + 2]; };
            // 비디오 PID = 가장 많이 나오는 PID
            std::map<int, int> count;
            for (std::size_t i = 0; i < good.size() / 188; ++i) ++count[pidOf(i)];
            int vpid = -1, best = 0;
            for (const auto& [pid, n] : count) if (n > best) { best = n; vpid = pid; }
            std::size_t seen = 0, drop = 0, first = 0;
            for (std::size_t i = 0; i < good.size() / 188; ++i) {
                if (pidOf(i) != vpid) continue;
                if (seen == 0) first = i;
                if (++seen == 2) { drop = i; break; }
            }
            std::string b = good;
            b.erase(drop * 188, 188);
            rejected(b, "a video packet removed", "continuity");
            // 첫 프레임의 IDR(NAL 5)을 non-IDR(1)로 → 단독 디코드 불가
            std::string c = good;
            int changed = 0;
            for (std::size_t i = first * 188; i + 4 < c.size() && i < (first + 40) * 188; ++i)
                if (c[i] == 0 && c[i + 1] == 0 && c[i + 2] == 1 && (static_cast<std::uint8_t>(c[i + 3]) & 0x1F) == 5) {
                    c[i + 3] = static_cast<char>((static_cast<std::uint8_t>(c[i + 3]) & 0xE0) | 1);
                    ++changed;
                }
            CHECK(changed > 0, "test setup: no IDR NAL found in the first frame");
            rejected(c, "first frame IDR turned into non-IDR", "IDR");
            // 두 번째 조각을 첫 조각 뒤에 그대로 붙이면 한 파일로는 PAT 가 다시 나오지만 PTS 는 이어진다 — 검사는
            // 조각 하나를 본다: 붙인 파일은 continuity counter 가 다시 시작해 거부된다(조각은 하나씩 보낸다).
            rejected(good + ts[1], "two segments in one file", "continuity");
        }
    }

    // ---- 조각 packager: RawSegment → mux → 메타 → 스풀 ----
    struct MetaCapture : clip::IClipSender {
        mutable std::vector<clip::ClipMeta> metas;
        std::string encodeMeta(const clip::ClipMeta& m) const override { metas.push_back(m); return m.event_id; }
        clip::ClipSendResult sendOnce(const std::string&, const std::string&) override { return {clip::ClipOutcome::Ok, ""}; }
        void cancel() override {}
    };

    void testStayPackager() {
        std::printf("[9] StayPackager: segment -> TS + header fields -> spool\n");
        const auto parts = splitAtKeyframes(g_packets);
        if (parts.size() != 3) { CHECK(false, "want 3 GOPs"); return; }
        clip::RawSegment sg;
        sg.run_id = "cam-1-1700000000000-r4";
        sg.index = 1;
        sg.end = clip::SegmentEnd::Continues;
        sg.packets = parts[1];
        sg.run_base_ns = g_packets.front()->pts_steady_ns;
        sg.start_ns = parts[1].front()->pts_steady_ns;
        sg.end_ns = parts[2].front()->pts_steady_ns;
        sg.start_wall_ms = 1700000001000LL;
        sg.end_wall_ms = 1700000002000LL;
        sg.episode_ids = {"cam-1-1700000000000-ep2", "cam-1-1700000000000-ep3"};

        clip::ClipSpool spool(clip::ClipSpool::Params{});   // root 빈 값 = 메모리 스풀(디스크를 쓰지 않는다)
        MetaCapture enc;
        int stored = 0;
        clip::StayPackager::Params kp;
        kp.camera_id = "cam-1";
        kp.width = 320; kp.height = 240; kp.fps = kFps;
        clip::StayPackager pk(kp, spool, enc, [&] { ++stored; });
        clip::RawSegment copy = sg;
        pk.process(std::move(copy));
        const auto st = pk.stats();
        CHECK(st.packaged == 1 && st.mux_failed == 0 && st.verify_failed == 0 && stored == 1 && enc.metas.size() == 1,
              "one segment packaged and stored (packaged %llu, verify_failed %llu)",
              static_cast<unsigned long long>(st.packaged), static_cast<unsigned long long>(st.verify_failed));
        const auto item = spool.next();
        CHECK(item && item->ext == ".ts" && item->event_id == "cam-1-1700000000000-r4-s1" && item->wall_ms == sg.start_wall_ms,
              "spooled as .ts under <run>-s<index>, keyed by its start time");
        if (item) {
            const auto c = clip::verifyTsSegment(item->payload);
            const std::uint64_t want = clip::nsTo90k(sg.start_ns - sg.run_base_ns);
            CHECK(c && c->frames == sg.packets.size(), "the spooled payload is a valid TS segment with every frame");
            // 조각 0 을 같은 run 기준으로 mux 한 것과의 차이 = run 안 위치
            clip::SegmentMuxRequest rq;
            rq.packets = &parts[0];
            rq.run_base_ns = sg.run_base_ns;
            const auto s0 = clip::muxSegment(clip::SegmentFormat::Ts, rq);
            const auto c0 = s0 ? clip::verifyTsSegment(s0->bytes) : std::nullopt;
            CHECK(c && c0 && c->first_pts_90k - c0->first_pts_90k + 1 >= want && c->first_pts_90k - c0->first_pts_90k <= want + 1,
                  "its timestamps sit on the run timeline (the packager passes the run base, not the segment start)");
        }
        if (enc.metas.size() == 1) {
            const auto& m = enc.metas[0];
            CHECK(m.isSegment() && m.recording_run_id == sg.run_id && m.segment_index == 1 &&
                      m.event_id == "cam-1-1700000000000-r4-s1" && m.segment_end == clip::SegmentEnd::Continues,
                  "meta: run id, index, event id = <run>-s<index>, end kind");
            CHECK(m.start_wall_ms == sg.start_wall_ms && m.end_wall_ms == sg.end_wall_ms && m.event_wall_ms == sg.start_wall_ms,
                  "meta: start / exclusive end as recorded, event_wall_ms = start_wall_ms");
            CHECK(m.content_type == "video/mp2t" && m.segment_init_size == 0 && m.keyframe_jpeg.empty() &&
                      m.extra_event_ids.empty() && m.episode_ids == sg.episode_ids && !m.truncated && m.camera_id == "cam-1" &&
                      m.width == 320 && m.height == 240 && m.fps == kFps,
                  "meta: video/mp2t, init size 0, no keyframe, no extra ids, the episode ids, camera and encode size");
        }
        // truncated·마감 사유가 그대로 간다
        {
            clip::RawSegment last = sg;
            last.index = 2;
            last.end = clip::SegmentEnd::Interrupted;
            last.truncated = true;
            pk.process(std::move(last));
            CHECK(enc.metas.size() == 2 && enc.metas[1].segment_end == clip::SegmentEnd::Interrupted && enc.metas[1].truncated,
                  "an interrupted segment keeps its end kind and the truncated flag");
        }
        // mux 가 안 되는 형식: 조각을 버린다(raw H.264 로 보내지 않는다)
        {
            clip::ClipSpool sp2(clip::ClipSpool::Params{});
            MetaCapture enc2;
            clip::StayPackager::Params fp = kp;
            fp.format = clip::SegmentFormat::Fmp4;
            clip::StayPackager pf(fp, sp2, enc2, [] {});
            clip::RawSegment c2 = sg;
            pf.process(std::move(c2));
            const auto it2 = sp2.next();
            if (pf.stats().mux_failed == 1) {
                CHECK(!it2 && enc2.metas.empty() && pf.stats().packaged == 0,
                      "a segment that cannot be muxed is dropped and counted, nothing is spooled");
            } else {
                CHECK(it2 && it2->ext == ".mp4" && enc2.metas.size() == 1 && enc2.metas[0].content_type == "video/mp4" &&
                          enc2.metas[0].segment_init_size > 0,
                      "fmp4 segment spooled as .mp4 with its init size");
                CHECK(pf.stats().verify_failed == 0 && pf.stats().packaged == 1, "a good fmp4 segment passes the structure check");
            }
        }
        // fMP4 구조 검사: 좋은 조각은 통과, 깨진 조각·init 크기 불일치·샘플 수 불일치는 실패(process 가 verify_failed 로 센다)
        {
            clip::SegmentMuxRequest rq;
            rq.packets = &sg.packets;
            rq.run_base_ns = sg.run_base_ns;
            rq.segment_index = 1;
            rq.end_ns = sg.end_ns;
            std::string err, why;
            auto mx = clip::muxSegment(clip::SegmentFormat::Fmp4, rq, &err);
            if (mx) {
                const std::size_t n = sg.packets.size();
                CHECK(clip::StayPackager::verifyMuxed(clip::SegmentFormat::Fmp4, *mx, n, &why), "good fmp4 segment verifies (%s)",
                      why.c_str());
                clip::MuxedSegment bad = *mx;
                bad.bytes.resize(bad.bytes.size() - 7);   // mdat 가 잘림
                why.clear();
                CHECK(!clip::StayPackager::verifyMuxed(clip::SegmentFormat::Fmp4, bad, n, &why) && !why.empty(),
                      "a truncated fmp4 segment fails the check with a reason");
                bad = *mx;
                bad.init_size += 8;                        // 헤더의 segment_init_size 와 실제 init 이 다름
                CHECK(!clip::StayPackager::verifyMuxed(clip::SegmentFormat::Fmp4, bad, n), "an init size mismatch fails the check");
                why.clear();
                CHECK(!clip::StayPackager::verifyMuxed(clip::SegmentFormat::Fmp4, *mx, n + 1, &why) && contains(why, "count"),
                      "a sample count mismatch fails the check");
                CHECK(!clip::StayPackager::verifyMuxed(clip::SegmentFormat::Ts, *mx, n), "fmp4 bytes do not pass as TS");
            }
        }
        // fMP4 init 변화 감지(감지만): 같은 run 안에서 init(SPS/PPS 로 만든 ftyp + moov)이 달라지면 warn + init_changed,
        // 조각은 그대로 스풀에 들어간다. run 이 바뀌면 비교하지 않는다.
        {
            std::vector<clip::PacketPtr> other;   // 다른 해상도 = 다른 SPS → 다른 init
            std::string why;
            const bool made = makePackets(other, why, 640, 360);
            const auto oparts = made ? splitAtKeyframes(other) : std::vector<std::vector<clip::PacketPtr>>{};
            clip::SegmentMuxRequest probe;
            probe.packets = &sg.packets;
            probe.run_base_ns = sg.run_base_ns;
            const bool fmp4_ok = clip::muxSegment(clip::SegmentFormat::Fmp4, probe).has_value();
            CHECK(made && !oparts.empty(), "640x360 packets for the init change test: %s", why.c_str());
            // mux 가 안 되면 아래 시험이 통째로 건너뛰어진다 → 조용히 지나가지 않게 여기서 실패로 남긴다
            CHECK(fmp4_ok, "the fmp4 mux works for the init change test (otherwise the checks below are skipped)");
            if (fmp4_ok && made && !oparts.empty()) {
                clip::StayPackager::Params fp = kp;
                fp.format = clip::SegmentFormat::Fmp4;
                const auto seg = [&](const std::vector<clip::PacketPtr>& pkts, const char* run, int index) {
                    clip::RawSegment x = sg;
                    x.run_id = run;
                    x.index = index;
                    x.packets = pkts;
                    x.start_ns = pkts.front()->pts_steady_ns;
                    x.end_ns = pkts.back()->pts_steady_ns + 1'000'000'000ULL / kFps;
                    return x;
                };
                const auto initOf = [](const std::optional<clip::ClipSpool::Item>& it) -> std::size_t {
                    if (!it) return 0;
                    std::size_t n = 0;   // ftyp + moov
                    for (const auto& t : topBoxes(it->payload)) {
                        if (t.type != "ftyp" && t.type != "moov") break;
                        n += t.size;
                    }
                    return n;
                };
                clip::ClipSpool sp4(clip::ClipSpool::Params{});
                MetaCapture enc4;
                clip::StayPackager pi(fp, sp4, enc4, [] {});
                const auto n = [&] { return pi.stats().init_changed; };
                pi.process(seg(parts[0], "run-a", 0));
                pi.process(seg(parts[1], "run-a", 1));
                pi.process(seg(parts[2], "run-a", 2));
                CHECK(n() == 0 && pi.stats().packaged == 3, "same run, same init: no init change (%llu)",
                      static_cast<unsigned long long>(n()));
                pi.process(seg(oparts[0], "run-a", 3));
                CHECK(n() == 1, "same run, different SPS: one init change (%llu)", static_cast<unsigned long long>(n()));
                CHECK(pi.stats().packaged == 4 && pi.stats().verify_failed == 0 && sp4.stats().memory == 4 &&
                          enc4.metas.size() == 4 && enc4.metas[3].event_id == "run-a-s3" &&
                          enc4.metas[3].segment_init_size != enc4.metas[2].segment_init_size,
                      "the segment with the new init is still packaged and spooled, with its own init size");
                if (oparts.size() > 1) {
                    pi.process(seg(oparts[1], "run-a", 4));
                    CHECK(n() == 1, "the new init is remembered: the next segment with it is not counted again (%llu)",
                          static_cast<unsigned long long>(n()));
                }
                pi.process(seg(parts[0], "run-a", 5));
                CHECK(n() == 2, "changing back inside the run counts once more (%llu)", static_cast<unsigned long long>(n()));
                pi.process(seg(oparts[0], "run-b", 0));
                pi.process(seg(parts[0], "run-c", 0));
                CHECK(n() == 2, "a new run with a different init is not a change (%llu)", static_cast<unsigned long long>(n()));
                pi.process(seg(parts[1], "run-c", 1));
                CHECK(n() == 2 && pi.stats().mux_failed == 0, "and the new run compares against its own init");
                // 메타의 segment_init_size = 스풀된 조각의 실제 init 길이(서버는 이 값으로 init 을 떼어 낸다)
                bool sizes = enc4.metas.size() == sp4.stats().memory;
                std::size_t seen = 0;
                for (; sizes && seen < enc4.metas.size(); ++seen) {
                    const auto it = sp4.next();
                    if (!it) { sizes = false; break; }
                    const auto mt = std::find_if(enc4.metas.begin(), enc4.metas.end(),
                                                 [&](const clip::ClipMeta& x) { return x.event_id == it->event_id; });
                    sizes = mt != enc4.metas.end() && mt->segment_init_size > 0 && mt->segment_init_size == initOf(it);
                    sp4.done(*it);
                }
                CHECK(sizes && seen == enc4.metas.size(), "meta segment_init_size = ftyp + moov bytes of each spooled segment (%zu)",
                      seen);
                // TS: init 이 없다 → 세지 않는다
                clip::ClipSpool sp5(clip::ClipSpool::Params{});
                MetaCapture enc5;
                clip::StayPackager pt(kp, sp5, enc5, [] {});
                pt.process(seg(parts[0], "run-a", 0));
                pt.process(seg(oparts[0], "run-a", 1));
                CHECK(pt.stats().init_changed == 0 && pt.stats().packaged == 2, "TS segments have no init: never counted");
            }
        }
        // 워커 경로: submit → stop(drain) 뒤 스풀에 있다
        {
            clip::ClipSpool sp3(clip::ClipSpool::Params{});
            MetaCapture enc3;
            clip::StayPackager pw(kp, sp3, enc3, [] {});
            pw.start();
            for (int i = 0; i < 3; ++i) {
                clip::RawSegment c3 = sg;
                c3.index = i;
                pw.submit(std::move(c3));
            }
            pw.stop();
            CHECK(pw.stats().packaged == 3 && sp3.stats().memory == 3, "worker: stop() drains the queue (%llu packaged)",
                  static_cast<unsigned long long>(pw.stats().packaged));
        }
    }

int main(int argc, char** argv) {
    gst_init(&argc, &argv);

    // 시험용 TMPDIR: mkdtemp 는 0700·내 소유 → "소유자가 나 + group/other 쓰기 없음" 경로로 통과한다.
    const char* old = std::getenv("TMPDIR");
    const std::optional<std::string> saved = old ? std::optional<std::string>(old) : std::nullopt;
    std::string base = std::string((old && *old) ? old : "/tmp") + "/clip_mux_check-XXXXXX";
    if (!::mkdtemp(base.data())) {
        std::printf("clip_mux_check: mkdtemp %s failed\n", base.c_str());
        return 1;
    }
    ::setenv("TMPDIR", base.c_str(), 1);

    // 시험 영상을 만드는 플러그인(videotestsrc: base, x264enc: ugly)이 없는 기기에서는 건너뛴다 — 운영 경로(mp4mux)와 무관.
    // 건너뜀은 통과가 아니다: exit 77(automake/ctest 의 SKIP 관례)과 요약 줄 "SKIPPED" 로 구분한다. 0 passed 를
    // "실패 0" 으로 읽어 동결 시험을 통과로 적는 일이 없게.
    for (const char* f : {"videotestsrc", "x264enc"}) {
        if (GstElementFactory* fac = gst_element_factory_find(f)) { gst_object_unref(fac); continue; }
        std::printf("clip_mux_check: SKIP (GStreamer element %s not installed)\n", f);
        if (saved) ::setenv("TMPDIR", saved->c_str(), 1);
        else ::unsetenv("TMPDIR");
        std::error_code ec;
        std::filesystem::remove_all(base, ec);
        std::printf("\nclip_mux_check: SKIPPED — 0 passed, 0 failed, 1 skipped (exit 77, not a pass)\n");
        return 77;
    }

    testPackets();
    if (g_fail == 0) {
        testMuxAndVerify();
        testLayout();
        testTempDir();
        testCorruptions();
        testBadInput();
        testTempParent(base);
        testSegments();
        testStayPackager();
    }

    if (saved) ::setenv("TMPDIR", saved->c_str(), 1);
    else ::unsetenv("TMPDIR");
    std::error_code ec;
    std::filesystem::remove_all(base, ec);

    std::printf("\nclip_mux_check: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}