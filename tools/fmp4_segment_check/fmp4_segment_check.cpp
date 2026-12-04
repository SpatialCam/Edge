// fMP4 녹화 조각 자가 검증 (자동) — 카메라·모델·CUDA·서버·.env 불필요. GStreamer 는 시험 영상을 만드는 데만 쓴다
// (videotestsrc → x264enc → h264parse: 운영 클립 분기와 같은 인코더 설정). mux·검사 자체는 GStreamer 를 쓰지 않는다.
//
// 검증 항목:
//   1) 패킷 준비: 640x360 30 fps 90 프레임 = GOP 3개(운영 설정: zerolatency·ultrafast·bframes=0·key-int=fps·config-interval=-1)
//   2) GOP 3개를 조각 3개로 mux(muxSegment, fmp4): content_type video/mp4 · init_size, verifyFmp4Segment 통과,
//      샘플 수 = 패킷 수, sync 1개, 640x360(SPS crop), timescale 90000, sequence, tfdt·길이가 run 기준 틱과 정확히 같음
//   3) 배치(시험 쪽 reader 로 따로 읽는다): ftyp·moov·moof·mdat, init_size = ftyp + moov, trun 1개·flags 0x000701,
//      data_offset = moof 길이 + 8, tfhd = default-base-is-moof 뿐, Σ 샘플 크기 = mdat payload,
//      avcC 의 SPS/PPS = 입력의 SPS/PPS, 샘플의 NAL = 입력 NAL 에서 SPS/PPS 만 뺀 것(바이트까지), 샘플 안에 start code 없음
//   4) init: 조각 3개가 바이트까지 같음, 다른 해상도(SPS)면 달라짐, run 기준·순번·끝 시각과 무관
//   5) 이어짐: fmp4Continues(0→1, 1→2) 참, 건너뜀·역순 거짓. run 기준을 옮기면 tfdt 가 그만큼, 2^32 틱을 넘는 tfdt(64 bit),
//      끝 시각을 모르는 마지막 조각은 직전 프레임 간격, 두 GOP 를 한 조각으로(조각 중간 IDR — SPS/PPS 반복은 빠짐)
//   6) mux 거부: Annex-B 아님 / 첫 패킷에 SPS·PPS 없음 / 조각 안에서 SPS 가 바뀜 / PTS 가 늘지 않음 /
//      키프레임으로 시작하지 않음 / run 기준보다 앞
//   7) 검사 거부(좋은 조각의 복사본마다 한 곳만): data_offset +4 / 샘플 크기 +1 / 마지막 샘플을 trun 에서 뺌 / 파일 끝 잘림 /
//      fragment 둘 / trun 둘 / trun 에 data_offset 없음 / tfhd 에 default-base-is-moof 없음 / tfdt 없음 /
//      IDR 을 non-sync 로 / P 를 sync 로 / 첫 샘플 IDR 을 non-IDR 로 / 샘플 안에 SPS / duration 0 / init 을 떼어 냄 /
//      init 길이가 헤더와 다름
//   8) 디코더(ffmpeg·ffprobe 가 있을 때 — 없으면 건너뛰고 exit 77): 조각마다 프레임 수 = 패킷 수·오류 0·첫 PTS = tfdt,
//      EXT-X-MAP BYTERANGE 재생 목록(proto ClipHeader.segment_init_size 주석의 문법)으로 전체 프레임 수·PTS 간격,
//      init + 조각들의 moof·mdat 를 한 파일로 이은 것(MSE 가 받는 모양)도 같음
//
// 견본 만들기(브라우저 시험용, 사람 없음 — 움직이는 시험 무늬 + 시각 표시):
//   ./fmp4_segment_check --sample <dir> [조각 수=4] [조각 길이 s=10]
//   → <dir>/index.m3u8 + seg_NNN.mp4 (fMP4), <dir>/index_ts.m3u8 + seg_NNN.ts (같은 패킷의 MPEG-TS)
//
// 실행: ./fmp4_segment_check   (실패 시 exit 1)

#include "clip/fmp4_segment.hpp"
#include "clip/segment_muxer.hpp"

#include <gst/gst.h>
#include <gst/app/gstappsink.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <system_error>
#include <vector>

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

    using Packets = std::vector<clip::PacketPtr>;
    using ull = unsigned long long;

    constexpr int kFps = 30;
    constexpr std::uint64_t kFrameNs = 1'000'000'000ULL / kFps;
    // 시험 패킷의 steady 시각 시작(0 이 아닌 큰 값 — mux 가 run 기준으로 빼는지)
    constexpr std::uint64_t kSteadyStart = 5'000'000'000'000ULL;

    bool contains(const std::string& s, const std::string& needle) { return s.find(needle) != std::string::npos; }

    std::uint32_t rd16(const std::string& b, std::size_t o) {
        return (std::uint32_t(std::uint8_t(b[o])) << 8) | std::uint32_t(std::uint8_t(b[o + 1]));
    }
    std::uint32_t rd32(const std::string& b, std::size_t o) { return (rd16(b, o) << 16) | rd16(b, o + 2); }
    std::uint64_t rd64(const std::string& b, std::size_t o) { return (std::uint64_t(rd32(b, o)) << 32) | rd32(b, o + 4); }
    void wr32(std::string& b, std::size_t o, std::uint32_t v) {
        b[o] = char(v >> 24); b[o + 1] = char(v >> 16); b[o + 2] = char(v >> 8); b[o + 3] = char(v);
    }

    // ---- 진짜 H.264 패킷 (카메라 없이) — 운영 클립 분기(pipeline_config.cpp clip_branch_for)와 같은 인코더 설정 ----
    // overlay: 견본용(움직이는 무늬 + 시각 표시). timeoverlay 가 없으면 무늬만.
    bool makePackets(Packets& out, int width, int height, int frames, bool overlay, std::string& why) {
        std::string src = "videotestsrc num-buffers=" + std::to_string(frames) + " is-live=false";
        std::string deco;
        if (overlay) {
            src += " pattern=smpte horizontal-speed=4";
            if (GstElementFactory* f = gst_element_factory_find("timeoverlay")) {
                gst_object_unref(f);
                deco = " ! timeoverlay font-desc=\"Sans Bold 28\" halignment=left valignment=top shaded-background=true";
            }
        }
        const std::string desc =
            src + " ! video/x-raw,format=I420,width=" + std::to_string(width) + ",height=" + std::to_string(height) +
            ",framerate=" + std::to_string(kFps) + "/1" + deco +
            " ! x264enc tune=zerolatency speed-preset=ultrafast bframes=0 key-int-max=" + std::to_string(kFps) +
            " bitrate=1200 threads=2 byte-stream=true"
            " ! h264parse config-interval=-1"
            " ! video/x-h264,stream-format=byte-stream,alignment=au"
            " ! appsink name=sink sync=false max-buffers=0 drop=false";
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
        for (;;) {
            GstSample* s = gst_app_sink_try_pull_sample(GST_APP_SINK(sink), 10 * GST_SECOND);
            if (!s) break;
            GstBuffer* b = gst_sample_get_buffer(s);
            GstMapInfo m;
            if (b && gst_buffer_map(b, &m, GST_MAP_READ)) {
                auto p = std::make_shared<capture::EncodedPacket>();
                p->data.assign(m.data, m.data + m.size);
                const std::uint64_t pts = GST_BUFFER_PTS_IS_VALID(b) ? GST_BUFFER_PTS(b) : out.size() * kFrameNs;
                p->pts_steady_ns = kSteadyStart + pts;
                p->duration_ns = 0;   // 운영 패킷도 길이를 모를 수 있다 → mux 가 이웃 간격·조각 끝으로 채우는 경로
                p->keyframe = !GST_BUFFER_FLAG_IS_SET(b, GST_BUFFER_FLAG_DELTA_UNIT);
                gst_buffer_unmap(b, &m);
                out.push_back(std::move(p));
            }
            gst_sample_unref(s);
        }
        const bool eos = gst_app_sink_is_eos(GST_APP_SINK(sink));
        if (!eos) why = "encoder pipeline did not reach EOS";
        gst_element_set_state(pipe, GST_STATE_NULL);
        gst_object_unref(sink);
        gst_object_unref(pipe);
        return eos;
    }

    std::vector<Packets> splitAtKeyframes(const Packets& in) {
        std::vector<Packets> out;
        for (const auto& p : in) {
            if (p->keyframe || out.empty()) out.emplace_back();
            out.back().push_back(p);
        }
        return out;
    }

    // ---- 시험 쪽 reader (검사 대상 코드와 따로 짠다) ----
    struct Box { std::size_t off = 0, size = 0; bool ok = false; };
    // [from, to) 의 자식 중 type 의 n 번째(0 부터). 32 비트 크기만.
    Box child(const std::string& b, std::size_t from, std::size_t to, const char* type, int nth = 0) {
        for (std::size_t o = from; o + 8 <= to;) {
            const std::size_t size = rd32(b, o);
            if (size < 8 || size > to - o) break;
            if (b.compare(o + 4, 4, type) == 0 && nth-- == 0) return {o, size, true};
            o += size;
        }
        return {};
    }
    // 최상위에서 path 를 따라 내려간다(단순 컨테이너만)
    Box find(const std::string& b, std::initializer_list<const char*> path) {
        Box cur{0, b.size(), true};
        bool top = true;
        for (const char* t : path) {
            cur = child(b, top ? 0 : cur.off + 8, cur.off + cur.size, t);
            if (!cur.ok) return {};
            top = false;
        }
        return cur;
    }
    std::string topLayout(const std::string& b) {
        std::string s;
        for (std::size_t o = 0; o + 8 <= b.size();) {
            const std::size_t size = rd32(b, o);
            if (size < 8 || size > b.size() - o) { s += " ?"; break; }
            s += (s.empty() ? "" : " ") + b.substr(o + 4, 4);
            o += size;
        }
        return s;
    }
    // trun (우리 mux 의 모양: flags 0x000701): box 시작 T → flags T+8, count T+12, data_offset T+16, 표 T+20 (12 바이트/샘플)
    struct Trun {
        Box box;
        std::uint32_t flags = 0, count = 0, data_offset = 0;
        std::size_t table = 0;
    };
    Trun readTrun(const std::string& b) {
        Trun t;
        t.box = find(b, {"moof", "traf", "trun"});
        if (!t.box.ok || t.box.size < 20) return t;
        t.flags = rd32(b, t.box.off + 8) & 0xFFFFFF;
        t.count = rd32(b, t.box.off + 12);
        t.data_offset = rd32(b, t.box.off + 16);
        t.table = t.box.off + 20;
        return t;
    }
    std::uint32_t sampleDuration(const std::string& b, const Trun& t, std::size_t i) { return rd32(b, t.table + i * 12); }
    std::uint32_t sampleSize(const std::string& b, const Trun& t, std::size_t i) { return rd32(b, t.table + i * 12 + 4); }
    std::size_t sampleFlagsAt(const Trun& t, std::size_t i) { return t.table + i * 12 + 8; }

    // Annex-B → NAL 목록(시험 쪽 구현: start code 3 바이트를 찾고 뒤따르는 0 을 뗀다)
    std::vector<std::string> annexBNals(const std::vector<std::uint8_t>& d) {
        std::vector<std::size_t> starts;
        for (std::size_t i = 0; i + 3 <= d.size(); ++i)
            if (d[i] == 0 && d[i + 1] == 0 && d[i + 2] == 1) { starts.push_back(i); i += 2; }
        std::vector<std::string> out;
        for (std::size_t k = 0; k < starts.size(); ++k) {
            std::size_t a = starts[k] + 3, e = k + 1 < starts.size() ? starts[k + 1] : d.size();
            while (e > a && d[e - 1] == 0) --e;
            if (e > a) out.emplace_back(reinterpret_cast<const char*>(d.data()) + a, e - a);
        }
        return out;
    }
    int nalType(const std::string& n) { return std::uint8_t(n[0]) & 0x1F; }
    // 길이 4 바이트 사슬 → NAL 목록. 사슬이 구간을 정확히 채우지 않으면 ok = false.
    std::vector<std::string> lengthNals(const std::string& b, std::size_t from, std::size_t size, bool& ok) {
        std::vector<std::string> out;
        std::size_t o = from;
        const std::size_t end = from + size;
        ok = true;
        while (o < end) {
            if (end - o < 4) { ok = false; break; }
            const std::size_t len = rd32(b, o);
            o += 4;
            if (len == 0 || len > end - o) { ok = false; break; }
            out.push_back(b.substr(o, len));
            o += len;
        }
        return out;
    }
    Packets fromNals(const std::vector<std::vector<std::string>>& frames, const Packets& like) {
        Packets out;
        for (std::size_t i = 0; i < frames.size(); ++i) {
            auto p = std::make_shared<capture::EncodedPacket>(*like[i]);
            p->data.clear();
            for (const auto& n : frames[i]) {
                p->data.insert(p->data.end(), {0, 0, 0, 1});
                p->data.insert(p->data.end(), n.begin(), n.end());
            }
            out.push_back(std::move(p));
        }
        return out;
    }

    // ---- 재생 목록 (proto ClipHeader.segment_init_size 주석의 문법 그대로) ----
    //   EXT-X-MAP:URI="<run 의 첫 조각>",BYTERANGE="<init>@0" 한 번, 조각마다 EXT-X-BYTERANGE:<total − init>@<init>.
    //   EXTINF = end − start(배타적 끝), EXT-X-TARGETDURATION = ceil(가장 긴 조각). TS 는 init 이 없어 URI 만.
    struct Entry { std::string name; std::size_t total = 0; std::uint32_t init = 0; double sec = 0; };
    std::string playlist(const std::vector<Entry>& segs) {
        double longest = 0;
        for (const auto& s : segs) longest = std::max(longest, s.sec);
        const bool fmp4 = !segs.empty() && segs[0].init > 0;
        std::string m = "#EXTM3U\n";
        m += fmp4 ? "#EXT-X-VERSION:7\n" : "#EXT-X-VERSION:3\n";
        m += "#EXT-X-TARGETDURATION:" + std::to_string(static_cast<long>(std::ceil(longest - 1e-9))) + "\n";
        m += "#EXT-X-MEDIA-SEQUENCE:0\n";
        if (fmp4)
            m += "#EXT-X-MAP:URI=\"" + segs[0].name + "\",BYTERANGE=\"" + std::to_string(segs[0].init) + "@0\"\n";
        for (const auto& s : segs) {
            char inf[64];
            std::snprintf(inf, sizeof inf, "#EXTINF:%.3f,\n", s.sec);
            m += inf;
            if (fmp4) m += "#EXT-X-BYTERANGE:" + std::to_string(s.total - s.init) + "@" + std::to_string(s.init) + "\n";
            m += s.name + "\n";
        }
        m += "#EXT-X-ENDLIST\n";
        return m;
    }

    bool writeFile(const std::string& path, const std::string& bytes) {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        return static_cast<bool>(f.flush());
    }
    // 명령 실행 → stdout + stderr. 종료 코드는 *rc.
    std::string run(const std::string& cmd, int* rc = nullptr) {
        std::string out;
        FILE* p = ::popen((cmd + " 2>&1").c_str(), "r");
        if (!p) { if (rc) *rc = -1; return out; }
        char buf[4096];
        std::size_t n;
        while ((n = std::fread(buf, 1, sizeof buf, p)) > 0) out.append(buf, n);
        const int st = ::pclose(p);
        if (rc) *rc = st;
        return out;
    }
    bool haveTool(const char* name) {
        int rc = 1;
        run(std::string("command -v ") + name, &rc);
        return rc == 0;
    }

    struct Muxed { std::string bytes; clip::Fmp4Check chk; std::uint32_t init = 0; };
    std::optional<Muxed> muxOk(const Packets& packets, std::uint64_t base, std::uint32_t index, std::uint64_t end_ns,
                               std::string* why = nullptr) {
        clip::SegmentMuxRequest rq;
        rq.packets = &packets;
        rq.run_base_ns = base;
        rq.segment_index = index;
        rq.end_ns = end_ns;
        std::string err;
        auto seg = clip::muxSegment(clip::SegmentFormat::Fmp4, rq, &err);
        if (!seg) { if (why) *why = "mux: " + err; return std::nullopt; }
        const auto c = clip::verifyFmp4Segment(seg->bytes, seg->init_size, &err);
        if (!c) { if (why) *why = "verify: " + err; return std::nullopt; }
        return Muxed{std::move(seg->bytes), *c, seg->init_size};
    }
    std::string muxErr(const Packets& packets, std::uint64_t base) {
        clip::SegmentMuxRequest rq;
        rq.packets = &packets;
        rq.run_base_ns = base;
        std::string err;
        return clip::muxSegment(clip::SegmentFormat::Fmp4, rq, &err) ? std::string("(muxed)") : err;
    }

    // ---- 시험 ----
    Packets g_packets, g_small;
    std::vector<Packets> g_parts;
    std::vector<Muxed> g_segs;
    std::uint64_t g_base = 0;

    void testPackets() {
        std::printf("[1] packets (videotestsrc -> x264enc, production encoder settings)\n");
        std::string why;
        CHECK(makePackets(g_packets, 640, 360, 90, false, why), "640x360: %s", why.c_str());
        CHECK(makePackets(g_small, 320, 240, 30, false, why), "320x240: %s", why.c_str());
        CHECK(g_packets.size() == 90 && g_small.size() == 30, "want 90 + 30 packets, got %zu + %zu", g_packets.size(),
              g_small.size());
        if (g_packets.empty()) return;
        g_parts = splitAtKeyframes(g_packets);
        g_base = g_packets.front()->pts_steady_ns;
        CHECK(g_parts.size() == 3 && g_packets.front()->keyframe, "want 3 GOPs starting with a keyframe, got %zu",
              g_parts.size());
        std::size_t bytes = 0;
        for (const auto& p : g_packets) bytes += p->data.size();
        std::printf("    %zu packets, %zu bytes, %zu GOPs\n", g_packets.size(), bytes, g_parts.size());
    }

    void testMux() {
        std::printf("[2] mux 3 GOPs as 3 segments + verifyFmp4Segment\n");
        for (std::size_t i = 0; i < g_parts.size(); ++i) {
            clip::SegmentMuxRequest rq;
            rq.packets = &g_parts[i];
            rq.run_base_ns = g_base;
            rq.segment_index = static_cast<std::uint32_t>(i);
            // 배타적 끝: 다음 조각의 첫 키프레임, 마지막 조각은 마지막 프레임 + 1 프레임
            rq.end_ns = i + 1 < g_parts.size() ? g_parts[i + 1].front()->pts_steady_ns
                                               : g_parts[i].back()->pts_steady_ns + kFrameNs;
            std::string err, why;
            const auto t0 = std::chrono::steady_clock::now();
            auto seg = clip::muxSegment(clip::SegmentFormat::Fmp4, rq, &err);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            CHECK(seg.has_value(), "segment %zu mux failed: %s", i, err.c_str());
            if (!seg) return;
            CHECK(seg->content_type == "video/mp4" && seg->ext == ".mp4" && seg->init_size > 0 &&
                      seg->init_size < seg->bytes.size(),
                  "segment %zu: content type %s ext %s init %u of %zu bytes", i, seg->content_type.c_str(),
                  seg->ext.c_str(), seg->init_size, seg->bytes.size());
            const auto c = clip::verifyFmp4Segment(seg->bytes, seg->init_size, &why);
            CHECK(c.has_value(), "segment %zu verify failed: %s", i, why.c_str());
            if (!c) return;
            std::printf("    segment %zu: %zu packets -> %zu bytes (init %u), mux %.2f ms, tfdt %llu, duration %llu\n", i,
                        g_parts[i].size(), seg->bytes.size(), c->init_size, ms, ull(c->base_decode_time), ull(c->duration));
            CHECK(c->samples == g_parts[i].size(), "segment %zu: %zu samples, %zu packets", i, c->samples, g_parts[i].size());
            CHECK(c->sync_samples == 1, "segment %zu: %zu sync samples, want 1 (one GOP)", i, c->sync_samples);
            CHECK(c->width == 640 && c->height == 360, "segment %zu: %dx%d, want 640x360 (SPS crop)", i, c->width, c->height);
            CHECK(c->timescale == 90000 && c->sequence == i + 1, "segment %zu: timescale %u sequence %u", i, c->timescale,
                  c->sequence);
            const std::uint64_t want_t = clip::nsTo90k(g_parts[i].front()->pts_steady_ns - g_base);
            const std::uint64_t want_end = clip::nsTo90k(rq.end_ns - g_base);
            CHECK(c->base_decode_time == want_t, "segment %zu: tfdt %llu, want %llu", i, ull(c->base_decode_time), ull(want_t));
            CHECK(c->base_decode_time + c->duration == want_end, "segment %zu: ends at %llu, want %llu (exclusive end)", i,
                  ull(c->base_decode_time + c->duration), ull(want_end));
            g_segs.push_back({std::move(seg->bytes), *c, seg->init_size});
        }
        // verifyFmp4Segment 는 기대 init 길이를 몰라도(0) 통과한다
        CHECK(clip::verifyFmp4Segment(g_segs[0].bytes).has_value(), "verify without an expected init size");
    }

    void testLayout() {
        std::printf("[3] box layout (independent reader) + NAL round trip\n");
        for (std::size_t i = 0; i < g_segs.size(); ++i) {
            const std::string& b = g_segs[i].bytes;
            CHECK(topLayout(b) == "ftyp moov moof mdat", "segment %zu: top-level '%s'", i, topLayout(b).c_str());
            const Box ftyp = find(b, {"ftyp"}), moov = find(b, {"moov"}), moof = find(b, {"moof"}), mdat = find(b, {"mdat"});
            if (!ftyp.ok || !moov.ok || !moof.ok || !mdat.ok) return;
            CHECK(ftyp.off == 0 && moov.off == ftyp.size && g_segs[i].init == ftyp.size + moov.size &&
                      moof.off == g_segs[i].init,
                  "segment %zu: init %u, ftyp %zu + moov %zu, moof at %zu", i, g_segs[i].init, ftyp.size, moov.size, moof.off);
            CHECK(b.compare(8, 4, "iso6") == 0, "segment %zu: major brand '%s'", i, b.substr(8, 4).c_str());
            CHECK(find(b, {"moov", "mvex", "trex"}).ok, "segment %zu: no moov/mvex/trex", i);
            CHECK(find(b, {"moov", "trak", "mdia", "minf", "stbl", "stsd"}).ok, "segment %zu: no stsd", i);
            const Box mdhd = find(b, {"moov", "trak", "mdia", "mdhd"});
            CHECK(mdhd.ok && rd32(b, mdhd.off + 20) == 90000, "segment %zu: mdhd timescale", i);
            const Box mfhd = find(b, {"moof", "mfhd"}), traf = find(b, {"moof", "traf"});
            const Box tfhd = find(b, {"moof", "traf", "tfhd"}), tfdt = find(b, {"moof", "traf", "tfdt"});
            CHECK(mfhd.ok && rd32(b, mfhd.off + 12) == i + 1, "segment %zu: mfhd sequence", i);
            CHECK(tfhd.ok && tfhd.size == 16 && (rd32(b, tfhd.off + 8) & 0xFFFFFF) == 0x020000 && rd32(b, tfhd.off + 12) == 1,
                  "segment %zu: tfhd is not 'default-base-is-moof only, track 1'", i);
            CHECK(tfdt.ok && tfdt.size == 20 && std::uint8_t(b[tfdt.off + 8]) == 1 &&
                      rd64(b, tfdt.off + 12) == g_segs[i].chk.base_decode_time,
                  "segment %zu: tfdt is not version 1 with the checked time", i);
            CHECK(traf.ok && child(b, traf.off + 8, traf.off + traf.size, "trun", 0).ok &&
                      !child(b, traf.off + 8, traf.off + traf.size, "trun", 1).ok,
                  "segment %zu: want exactly one trun", i);
            const Trun t = readTrun(b);
            CHECK(t.box.ok && t.flags == 0x000701 && t.count == g_parts[i].size() && t.box.size == 20 + 12 * std::size_t(t.count),
                  "segment %zu: trun flags %06x count %u size %zu", i, t.flags, t.count, t.box.size);
            CHECK(t.data_offset == moof.size + 8 && moof.off + t.data_offset == mdat.off + 8,
                  "segment %zu: data_offset %u, moof size %zu", i, t.data_offset, moof.size);
            if (!t.box.ok || t.count != g_parts[i].size()) return;

            // 샘플: 크기의 합 = mdat payload, sync 플래그는 첫 샘플만, NAL = 입력에서 SPS/PPS 만 뺀 것
            std::size_t sum = 0, pos = mdat.off + 8, mismatched = 0, bad_chain = 0, bad_flags = 0, ps_inband = 0;
            std::vector<std::string> in_sps, in_pps;
            for (std::size_t k = 0; k < t.count; ++k) {
                const std::size_t size = sampleSize(b, t, k);
                sum += size;
                if (pos + size > b.size()) { ++bad_chain; break; }
                bool ok = false;
                const auto got = lengthNals(b, pos, size, ok);
                if (!ok) ++bad_chain;
                std::vector<std::string> want;
                for (auto& n : annexBNals(g_parts[i][k]->data)) {
                    if (nalType(n) == 7) { if (k == 0) in_sps.push_back(n); continue; }
                    if (nalType(n) == 8) { if (k == 0) in_pps.push_back(n); continue; }
                    want.push_back(std::move(n));
                }
                if (got != want) ++mismatched;
                for (const auto& n : got) ps_inband += nalType(n) == 7 || nalType(n) == 8;
                const std::uint32_t flags = rd32(b, sampleFlagsAt(t, k));
                if (flags != (k == 0 ? 0x02000000u : 0x01010000u)) ++bad_flags;
                pos += size;
            }
            CHECK(sum == mdat.size - 8, "segment %zu: sample sizes sum to %zu, mdat payload %zu", i, sum, mdat.size - 8);
            CHECK(bad_chain == 0 && mismatched == 0, "segment %zu: %zu broken NAL chains, %zu samples differ from the input",
                  i, bad_chain, mismatched);
            CHECK(ps_inband == 0, "segment %zu: %zu SPS/PPS NALs inside samples (avc1 keeps them in avcC only)", i, ps_inband);
            CHECK(bad_flags == 0, "segment %zu: %zu samples with unexpected flags", i, bad_flags);

            // avcC: SPS/PPS 가 입력의 것과 같다. stsd → avc1(8 + 78 뒤) → avcC
            const Box stsd = find(b, {"moov", "trak", "mdia", "minf", "stbl", "stsd"});
            const Box avc1 = child(b, stsd.off + 16, stsd.off + stsd.size, "avc1");
            const Box avcc = avc1.ok ? child(b, avc1.off + 8 + 78, avc1.off + avc1.size, "avcC") : Box{};
            CHECK(avcc.ok, "segment %zu: no avc1/avcC", i);
            if (!avcc.ok || in_sps.empty() || in_pps.empty()) return;
            const std::size_t a = avcc.off + 8;
            const std::size_t sps_len = rd16(b, a + 6);
            const std::size_t pps_at = a + 8 + sps_len;
            const std::size_t pps_len = rd16(b, pps_at + 1);
            CHECK(std::uint8_t(b[a]) == 1 && (std::uint8_t(b[a + 4]) & 3) == 3 && (std::uint8_t(b[a + 5]) & 0x1F) == 1 &&
                      b.substr(a + 8, sps_len) == in_sps[0] && std::uint8_t(b[pps_at]) == 1 &&
                      b.substr(pps_at + 3, pps_len) == in_pps[0],
                  "segment %zu: avcC does not carry the input SPS/PPS with 4-byte lengths", i);
            CHECK(std::uint8_t(b[a + 1]) == std::uint8_t(in_sps[0][1]) && std::uint8_t(b[a + 3]) == std::uint8_t(in_sps[0][3]),
                  "segment %zu: avcC profile/level differ from the SPS", i);
            if (i == 0)
                std::printf("    init %u bytes (ftyp %zu + moov %zu), moof %zu, profile %u level %u, SPS %zu B, PPS %zu B\n",
                            g_segs[i].init, ftyp.size, moov.size, moof.size, unsigned(std::uint8_t(in_sps[0][1])),
                            unsigned(std::uint8_t(in_sps[0][3])), sps_len, pps_len);
        }
    }

    void testInit() {
        std::printf("[4] init is identical across the run\n");
        const std::string init0 = g_segs[0].bytes.substr(0, g_segs[0].init);
        for (std::size_t i = 1; i < g_segs.size(); ++i)
            CHECK(g_segs[i].init == g_segs[0].init && g_segs[i].bytes.compare(0, g_segs[i].init, init0) == 0,
                  "segment %zu: init differs from segment 0 (%u vs %u bytes)", i, g_segs[i].init, g_segs[0].init);
        // run 기준·순번·끝 시각은 init 에 들어가지 않는다
        std::string why;
        const auto other = muxOk(g_parts[1], g_base - 123'456'789ULL, 41, 0, &why);
        CHECK(other && other->bytes.compare(0, other->init, init0) == 0 && other->init == init0.size(),
              "init depends on the run base / index / end (%s)", why.c_str());
        // SPS 가 다르면(다른 해상도) init 도 다르다
        const auto small = muxOk(g_small, g_small.front()->pts_steady_ns, 0, 0, &why);
        CHECK(small.has_value(), "320x240: %s", why.c_str());
        if (!small) return;
        CHECK(small->chk.width == 320 && small->chk.height == 240, "320x240 segment says %dx%d", small->chk.width,
              small->chk.height);
        CHECK(small->bytes.substr(0, small->init) != init0, "a different SPS must give a different init");
    }

    void testContinuity() {
        std::printf("[5] continuity on the run timeline\n");
        std::string why;
        for (std::size_t i = 1; i < g_segs.size(); ++i) {
            CHECK(clip::fmp4Continues(g_segs[i - 1].chk, g_segs[i].chk, &why), "segment %zu does not continue %zu: %s", i,
                  i - 1, why.c_str());
        }
        CHECK(!clip::fmp4Continues(g_segs[0].chk, g_segs[2].chk, &why) && contains(why, "tfdt"),
              "a missing segment must not count as continuous (%s)", why.c_str());
        CHECK(!clip::fmp4Continues(g_segs[1].chk, g_segs[0].chk, &why), "reversed order must not count as continuous");
        {   // 시각은 이어지는데 순번이 건너뜀
            clip::Fmp4Check next = g_segs[1].chk;
            next.sequence += 1;
            CHECK(!clip::fmp4Continues(g_segs[0].chk, next, &why) && contains(why, "sequence"), "sequence gap (%s)", why.c_str());
        }
        std::uint64_t total = 0;
        for (const auto& s : g_segs) total += s.chk.duration;
        const std::uint64_t want = clip::nsTo90k(g_packets.back()->pts_steady_ns + kFrameNs - g_base);
        CHECK(g_segs[0].chk.base_decode_time == 0 && total == want, "run: starts at %llu, total %llu ticks, want 0 and %llu",
              ull(g_segs[0].chk.base_decode_time), ull(total), ull(want));

        // run 기준을 10 프레임 앞으로 → tfdt 가 그만큼(조각마다 0 부터 다시 매기지 않는다)
        const auto shifted = muxOk(g_parts[0], g_base - 10 * kFrameNs, 0, 0, &why);
        CHECK(shifted && shifted->chk.base_decode_time == clip::nsTo90k(10 * kFrameNs),
              "an earlier run base shifts tfdt by 10 frames (%lld, %s)",
              shifted ? static_cast<long long>(shifted->chk.base_decode_time) : -1LL, why.c_str());
        // 20 h 된 run: tfdt 가 32 비트를 넘는다
        const std::uint64_t day = 20ULL * 3600 * 1'000'000'000ULL;
        const auto late = muxOk(g_parts[0], g_base - day, 7200, 0, &why);
        CHECK(late && late->chk.base_decode_time == clip::nsTo90k(day) && late->chk.base_decode_time > 0xFFFFFFFFULL,
              "tfdt beyond 32 bits (%s)", why.c_str());
        // 끝 시각을 모르면(0) 마지막 샘플은 직전 프레임 간격
        const auto open_end = muxOk(g_parts[2], g_base, 2, 0, &why);
        if (open_end) {
            const Trun t = readTrun(open_end->bytes);
            CHECK(t.count >= 2 && sampleDuration(open_end->bytes, t, t.count - 1) == sampleDuration(open_end->bytes, t, t.count - 2),
                  "unknown end: last duration should repeat the previous interval");
        } else {
            CHECK(false, "segment without an end: %s", why.c_str());
        }
        // 두 GOP 를 한 조각으로: 중간 IDR 의 SPS/PPS 반복(첫 것과 같음)은 빠지고 sync 는 2개
        Packets two = g_parts[0];
        two.insert(two.end(), g_parts[1].begin(), g_parts[1].end());
        const auto joined = muxOk(two, g_base, 0, g_parts[2].front()->pts_steady_ns, &why);
        CHECK(joined && joined->chk.samples == two.size() && joined->chk.sync_samples == 2 &&
                  joined->chk.duration == g_segs[0].chk.duration + g_segs[1].chk.duration,
              "two GOPs in one segment (%s)", why.c_str());
        CHECK(joined && clip::fmp4Continues([&] { auto c = joined->chk; c.sequence = 2; return c; }(), g_segs[2].chk, &why),
              "a two-GOP segment is followed by segment 2 (%s)", why.c_str());
    }

    void testMuxRejections() {
        std::printf("[6] mux rejections\n");
        {
            Packets junk;
            for (int i = 0; i < 3; ++i) {
                auto p = std::make_shared<capture::EncodedPacket>();
                p->data.assign(std::size_t(4096), std::uint8_t(0x55));
                p->pts_steady_ns = kSteadyStart + std::uint64_t(i) * kFrameNs;
                p->keyframe = i == 0;
                junk.push_back(std::move(p));
            }
            const std::string e = muxErr(junk, kSteadyStart);
            CHECK(contains(e, "Annex-B"), "non-H.264 bytes: %s", e.c_str());
        }
        {   // 첫 패킷에서 SPS/PPS 를 뺀다
            std::vector<std::vector<std::string>> frames;
            for (const auto& p : g_parts[0]) {
                frames.emplace_back();
                for (auto& n : annexBNals(p->data))
                    if (nalType(n) != 7 && nalType(n) != 8) frames.back().push_back(std::move(n));
            }
            const std::string e = muxErr(fromNals(frames, g_parts[0]), g_base);
            CHECK(contains(e, "SPS/PPS"), "first packet without SPS/PPS: %s", e.c_str());
        }
        {   // 640x360 GOP 뒤에 320x240 GOP: 조각 안에서 SPS 가 바뀐다 → avc1 로 표현할 수 없다
            Packets mixed = g_parts[0];
            std::uint64_t t = mixed.back()->pts_steady_ns;
            for (const auto& p : g_small) {
                auto q = std::make_shared<capture::EncodedPacket>(*p);
                q->pts_steady_ns = (t += kFrameNs);
                mixed.push_back(std::move(q));
            }
            const std::string e = muxErr(mixed, g_base);
            CHECK(contains(e, "parameter sets change"), "SPS change inside a segment: %s", e.c_str());
        }
        {   // 같은 시각의 패킷 둘
            Packets dup = g_parts[0];
            auto q = std::make_shared<capture::EncodedPacket>(*dup[5]);
            q->pts_steady_ns = dup[4]->pts_steady_ns;
            dup[5] = std::move(q);
            const std::string e = muxErr(dup, g_base);
            CHECK(contains(e, "PTS does not increase"), "repeated PTS: %s", e.c_str());
        }
        {
            const Packets tail(g_parts[0].begin() + 1, g_parts[0].end());
            std::string e = muxErr(tail, g_base);
            CHECK(contains(e, "keyframe"), "segment not starting with a keyframe: %s", e.c_str());
            e = muxErr(g_parts[0], g_base + 1);
            CHECK(contains(e, "run base"), "segment before the run base: %s", e.c_str());
            // muxFmp4Segment 를 직접 불러도(muxSegment 의 앞단 검사 없이) IDR 아닌 시작은 거부된다
            clip::SegmentMuxRequest rq;
            rq.packets = &tail;
            rq.run_base_ns = g_base;
            std::uint32_t init = 99;
            CHECK(!clip::muxFmp4Segment(rq, &init, &e) && init == 0 && contains(e, "SPS/PPS"),
                  "direct call with a P-frame start: %s (init %u)", e.c_str(), init);
        }
    }

    // box 하나의 크기를 delta 만큼 바꾼다(조상 포함해 호출자가 나열)
    void grow(std::string& b, std::initializer_list<Box> boxes, long delta) {
        for (const auto& x : boxes) wr32(b, x.off, static_cast<std::uint32_t>(static_cast<long>(x.size) + delta));
    }

    void testVerifyRejections() {
        std::printf("[7] verifyFmp4Segment rejections\n");
        const std::string& good = g_segs[0].bytes;
        const std::uint32_t init = g_segs[0].init;
        const auto rejected = [&](const std::string& bytes, const char* what, const char* expect, std::uint32_t want_init = 0) {
            std::string why;
            const auto c = clip::verifyFmp4Segment(bytes, want_init, &why);
            CHECK(!c.has_value() && contains(why, expect), "%s: want rejection with '%s', got %s", what, expect,
                  c ? "accepted" : why.c_str());
        };
        const Box moof = find(good, {"moof"}), traf = find(good, {"moof", "traf"}), mdat = find(good, {"mdat"});
        const Box tfhd = find(good, {"moof", "traf", "tfhd"}), tfdt = find(good, {"moof", "traf", "tfdt"});
        const Trun t = readTrun(good);
        CHECK(moof.ok && traf.ok && mdat.ok && tfhd.ok && tfdt.ok && t.box.ok && t.count >= 3, "test setup: boxes not found");
        if (g_fail) return;

        {   // 12-03 결함의 모양: data_offset 이 샘플 시작을 가리키지 않는다
            std::string b = good;
            wr32(b, t.box.off + 16, t.data_offset + 4);
            rejected(b, "data_offset +4", "data_offset");
        }
        {
            std::string b = good;
            wr32(b, t.table + 12 + 4, sampleSize(good, t, 1) + 1);
            rejected(b, "sample 1 size +1", "sample 1");
        }
        {   // trun 에서 마지막 샘플을 뺀다(box 크기·data_offset 도 맞춘다) → mdat 에 주인 없는 bytes 가 남는다
            std::string b = good;
            b.erase(t.box.off + t.box.size - 12, 12);
            grow(b, {moof, traf, t.box}, -12);
            wr32(b, t.box.off + 12, t.count - 1);
            wr32(b, t.box.off + 16, t.data_offset - 12);
            rejected(b, "last sample missing from trun", "sample sizes sum");
        }
        rejected(good.substr(0, good.size() - 100), "file cut short", "top-level");
        rejected(good + good.substr(init), "two fragments in one file", "more than one moof");
        {   // GStreamer mp4mux 처럼 trun 이 여럿
            std::string b = good;
            b.insert(t.box.off + t.box.size, good.substr(t.box.off, t.box.size));
            grow(b, {moof, traf}, static_cast<long>(t.box.size));
            rejected(b, "two trun boxes", "trun boxes, want exactly one");
        }
        {
            std::string b = good;
            wr32(b, t.box.off + 8, t.flags & ~1u);
            rejected(b, "trun without the data-offset flag", "no data_offset");
        }
        {
            std::string b = good;
            wr32(b, tfhd.off + 8, 0);
            rejected(b, "tfhd without default-base-is-moof", "default-base-is-moof");
        }
        {
            std::string b = good;
            b.replace(tfdt.off + 4, 4, "free");
            rejected(b, "no tfdt", "no tfdt");
        }
        {
            std::string b = good;
            wr32(b, sampleFlagsAt(t, 0), 0x01010000);
            rejected(b, "IDR flagged non-sync", "IDR flagged non-sync");
        }
        {
            std::string b = good;
            wr32(b, sampleFlagsAt(t, 2), 0x02000000);
            rejected(b, "P-frame flagged sync", "non-IDR flagged sync");
        }
        {   // 첫 샘플의 IDR(5) slice 를 전부 non-IDR(1)로, 그리고 둘째 샘플의 첫 NAL 을 SPS(7)로
            std::string b = good, c = good;
            std::size_t pos = mdat.off + 8, changed = 0;
            const std::size_t end0 = pos + sampleSize(good, t, 0);
            while (pos + 4 < end0) {
                const std::size_t len = rd32(good, pos);
                if ((std::uint8_t(good[pos + 4]) & 0x1F) == 5) {
                    b[pos + 4] = static_cast<char>((std::uint8_t(good[pos + 4]) & 0xE0) | 1);
                    ++changed;
                }
                pos += 4 + len;
            }
            CHECK(changed > 0 && pos == end0, "test setup: IDR NAL not found in the first sample");
            rejected(b, "first sample IDR turned into non-IDR", "first sample is not an IDR");
            c[end0 + 4] = static_cast<char>((std::uint8_t(good[end0 + 4]) & 0xE0) | 7);
            rejected(c, "SPS inside a sample", "SPS/PPS inside an avc1 sample");
        }
        {
            std::string b = good;
            wr32(b, t.table, 0);
            rejected(b, "duration 0", "duration 0");
        }
        rejected(good.substr(init), "init stripped (moof + mdat only)", "ftyp");
        rejected(good, "init size differs from the header", "init size", init + 1);
        rejected(std::string(), "empty", "ftyp");
    }

    // ffprobe: 디코드한 프레임 수 / 패킷 PTS(초) 목록
    long decodedFrames(const std::string& path) {
        const std::string o = run("ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames "
                                  "-of csv=p=0 '" + path + "'");
        char* endp = nullptr;
        const long n = std::strtol(o.c_str(), &endp, 10);
        return endp == o.c_str() ? -1 : n;
    }
    std::vector<double> packetPts(const std::string& path) {
        const std::string o = run("ffprobe -v error -select_streams v:0 -show_entries packet=pts_time -of csv=p=0 '" + path + "'");
        std::vector<double> v;
        const char* s = o.c_str();
        while (*s) {
            char* endp = nullptr;
            const double d = std::strtod(s, &endp);
            if (endp == s) { v.clear(); break; }   // 숫자가 아닌 줄(오류 문구) → 실패로
            v.push_back(d);
            s = endp;
            while (*s == '\n' || *s == '\r' || *s == ',' || *s == ' ') ++s;
        }
        return v;
    }
    // 전부 디코드하고 오류 줄이 없어야 한다
    std::string decodeErrors(const std::string& path) {
        int rc = 0;
        std::string o = run("ffmpeg -nostdin -v error -xerror -i '" + path + "' -map 0:v:0 -f null -", &rc);
        if (rc != 0 && o.empty()) o = "ffmpeg exit " + std::to_string(rc);
        return o;
    }
    // PTS 가 한 프레임씩 늘어나는가(±2 틱). 가장 크게 벗어난 간격을 돌려준다.
    double worstGap(const std::vector<double>& pts) {
        double worst = 0;
        for (std::size_t i = 1; i < pts.size(); ++i) worst = std::max(worst, std::fabs(pts[i] - pts[i - 1] - 1.0 / kFps));
        return worst;
    }

    bool testDecoder(const std::string& dir) {
        std::printf("[8] decoder (ffmpeg / ffprobe)\n");
        if (!haveTool("ffmpeg") || !haveTool("ffprobe")) {
            std::printf("    SKIP: ffmpeg/ffprobe not installed\n");
            return false;
        }
        std::vector<Entry> list;
        std::string joined = g_segs[0].bytes.substr(0, g_segs[0].init);
        long total = 0;
        for (std::size_t i = 0; i < g_segs.size(); ++i) {
            const std::string name = "seg_00" + std::to_string(i) + ".mp4", path = dir + "/" + name;
            CHECK(writeFile(path, g_segs[i].bytes), "cannot write %s", path.c_str());
            const long n = decodedFrames(path);
            const std::string errs = decodeErrors(path);
            const auto pts = packetPts(path);
            CHECK(n == static_cast<long>(g_parts[i].size()), "segment %zu alone: %ld frames decoded, %zu packets", i, n,
                  g_parts[i].size());
            CHECK(errs.empty(), "segment %zu alone: decode errors: %s", i, errs.c_str());
            const double want = static_cast<double>(g_segs[i].chk.base_decode_time) / 90000.0;
            CHECK(pts.size() == g_parts[i].size() && std::fabs(pts.front() - want) < 1e-4 && worstGap(pts) < 2.5 / 90000.0,
                  "segment %zu alone: %zu packets, first pts %.5f (want %.5f = tfdt), worst gap error %.6f s", i, pts.size(),
                  pts.empty() ? -1.0 : pts.front(), want, worstGap(pts));
            std::printf("    segment %zu alone: %ld frames, first pts %.5f s\n", i, n, pts.empty() ? -1.0 : pts.front());
            list.push_back({name, g_segs[i].bytes.size(), g_segs[i].init,
                            static_cast<double>(g_segs[i].chk.duration) / 90000.0});
            joined += g_segs[i].bytes.substr(g_segs[i].init);
            total += static_cast<long>(g_parts[i].size());
        }
        const auto whole = [&](const std::string& path, const char* what) {
            const long n = decodedFrames(path);
            const std::string errs = decodeErrors(path);
            const auto pts = packetPts(path);
            CHECK(n == total, "%s: %ld frames decoded, want %ld", what, n, total);
            CHECK(errs.empty(), "%s: decode errors: %s", what, errs.c_str());
            CHECK(pts.size() == static_cast<std::size_t>(total) && worstGap(pts) < 2.5 / 90000.0 &&
                      std::fabs(pts.back() - pts.front() - static_cast<double>(total - 1) / kFps) < 1e-3,
                  "%s: %zu packets, pts %.5f..%.5f, worst gap error %.6f s (a jump at a segment boundary?)", what, pts.size(),
                  pts.empty() ? -1.0 : pts.front(), pts.empty() ? -1.0 : pts.back(), worstGap(pts));
            std::printf("    %s: %ld frames, pts %.5f..%.5f s\n", what, n, pts.empty() ? -1.0 : pts.front(),
                        pts.empty() ? -1.0 : pts.back());
        };
        const std::string m3u8 = playlist(list);
        CHECK(contains(m3u8, "#EXT-X-MAP:URI=\"seg_000.mp4\",BYTERANGE=\"" + std::to_string(g_segs[0].init) + "@0\"") &&
                  contains(m3u8, "#EXT-X-BYTERANGE:" + std::to_string(g_segs[1].bytes.size() - g_segs[1].init) + "@" +
                                     std::to_string(g_segs[1].init) + "\nseg_001.mp4"),
              "playlist does not use the EXT-X-MAP / EXT-X-BYTERANGE form of the contract:\n%s", m3u8.c_str());
        CHECK(writeFile(dir + "/index.m3u8", m3u8), "cannot write the playlist");
        whole(dir + "/index.m3u8", "HLS playlist (EXT-X-MAP BYTERANGE)");
        CHECK(writeFile(dir + "/joined.mp4", joined), "cannot write the joined file");
        whole(dir + "/joined.mp4", "init + 3 x (moof + mdat) in one file");
        return true;
    }

    // ---- 견본 ----
    int makeSample(const std::string& dir, int n_segments, int seg_sec) {
        std::printf("sample: %d segments x %d s, 640x360 %d fps -> %s\n", n_segments, seg_sec, kFps, dir.c_str());
        Packets packets;
        std::string why;
        if (!makePackets(packets, 640, 360, n_segments * seg_sec * kFps, true, why)) {
            std::printf("sample: encoder failed: %s\n", why.c_str());
            return 1;
        }
        // 운영과 같은 자르기: 조각 길이가 지난 뒤 첫 키프레임에서
        std::vector<Packets> parts;
        const std::uint64_t seg_ns = std::uint64_t(seg_sec) * 1'000'000'000ULL;
        for (const auto& p : packets) {
            if (parts.empty() || (p->keyframe && p->pts_steady_ns - parts.back().front()->pts_steady_ns >= seg_ns))
                parts.emplace_back();
            parts.back().push_back(p);
        }
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        const std::uint64_t base = packets.front()->pts_steady_ns;
        std::vector<Entry> mp4, ts;
        std::optional<clip::Fmp4Check> prev;
        std::string init0;
        for (std::size_t i = 0; i < parts.size(); ++i) {
            clip::SegmentMuxRequest rq;
            rq.packets = &parts[i];
            rq.run_base_ns = base;
            rq.segment_index = static_cast<std::uint32_t>(i);
            rq.end_ns = i + 1 < parts.size() ? parts[i + 1].front()->pts_steady_ns : parts[i].back()->pts_steady_ns + kFrameNs;
            const double sec = static_cast<double>(rq.end_ns - parts[i].front()->pts_steady_ns) / 1e9;
            char name[32];
            for (const auto format : {clip::SegmentFormat::Fmp4, clip::SegmentFormat::Ts}) {
                std::string err;
                const auto seg = clip::muxSegment(format, rq, &err);
                if (!seg) {
                    std::printf("sample: segment %zu (%s) mux failed: %s\n", i, clip::segmentFormatName(format), err.c_str());
                    return 1;
                }
                std::snprintf(name, sizeof name, "seg_%03zu%s", i, seg->ext.c_str());
                if (!writeFile(dir + "/" + name, seg->bytes)) {
                    std::printf("sample: cannot write %s/%s\n", dir.c_str(), name);
                    return 1;
                }
                if (format == clip::SegmentFormat::Fmp4) {
                    const auto c = clip::verifyFmp4Segment(seg->bytes, seg->init_size, &err);
                    const std::string init = seg->bytes.substr(0, seg->init_size);
                    if (i == 0) init0 = init;
                    if (!c || c->samples != parts[i].size() || (prev && !clip::fmp4Continues(*prev, *c, &err)) || init != init0) {
                        std::printf("sample: segment %zu fmp4 check failed: %s\n", i, err.empty() ? "samples/init" : err.c_str());
                        return 1;
                    }
                    prev = c;
                    mp4.push_back({name, seg->bytes.size(), seg->init_size, sec});
                    std::printf("  %s  %8zu bytes  init %u  %zu frames  tfdt %llu  duration %llu (%.3f s)\n", name,
                                seg->bytes.size(), seg->init_size, c->samples, ull(c->base_decode_time), ull(c->duration), sec);
                } else {
                    const auto c = clip::verifyTsSegment(seg->bytes, &err);
                    if (!c || c->frames != parts[i].size()) {
                        std::printf("sample: segment %zu ts check failed: %s\n", i, err.c_str());
                        return 1;
                    }
                    ts.push_back({name, seg->bytes.size(), 0, sec});
                    std::printf("  %s   %8zu bytes  %zu frames  pts %llu..%llu\n", name, seg->bytes.size(), c->frames,
                                ull(c->first_pts_90k), ull(c->last_pts_90k));
                }
            }
        }
        if (!writeFile(dir + "/index.m3u8", playlist(mp4)) || !writeFile(dir + "/index_ts.m3u8", playlist(ts))) {
            std::printf("sample: cannot write the playlists\n");
            return 1;
        }
        std::printf("sample: %zu segments, %zu frames, index.m3u8 (fMP4) + index_ts.m3u8 (MPEG-TS)\n", parts.size(),
                    packets.size());
        return 0;
    }

}

int main(int argc, char** argv) {
    gst_init(&argc, &argv);

    // 시험 영상을 만드는 플러그인이 없는 기기에서는 건너뛴다. 건너뜀은 통과가 아니다: exit 77 + "SKIPPED".
    for (const char* f : {"videotestsrc", "x264enc", "h264parse"}) {
        if (GstElementFactory* fac = gst_element_factory_find(f)) { gst_object_unref(fac); continue; }
        std::printf("fmp4_segment_check: SKIP (GStreamer element %s not installed)\n", f);
        std::printf("\nfmp4_segment_check: SKIPPED — 0 passed, 0 failed, 1 skipped (exit 77, not a pass)\n");
        return 77;
    }

    if (argc >= 3 && std::string(argv[1]) == "--sample") {
        const int n = argc >= 4 ? std::atoi(argv[3]) : 4;
        const int sec = argc >= 5 ? std::atoi(argv[4]) : 10;
        if (n < 1 || n > 60 || sec < 1 || sec > 600) {
            std::printf("usage: fmp4_segment_check --sample <dir> [segments 1-60] [seconds 1-600]\n");
            return 2;
        }
        return makeSample(argv[2], n, sec);
    }

    const char* tmp = std::getenv("TMPDIR");
    std::string dir = std::string((tmp && *tmp) ? tmp : "/tmp") + "/fmp4_segment_check-XXXXXX";
    if (!::mkdtemp(dir.data())) {
        std::printf("fmp4_segment_check: mkdtemp %s failed\n", dir.c_str());
        return 1;
    }

    bool decoded = true;
    testPackets();
    if (g_fail == 0) testMux();
    if (g_fail == 0) {
        testLayout();
        testInit();
        testContinuity();
        testMuxRejections();
        testVerifyRejections();
        decoded = testDecoder(dir);
    }
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);

    if (g_fail == 0 && !decoded) {
        std::printf("\nfmp4_segment_check: %d passed, 0 failed, decoder checks SKIPPED (exit 77, not a full pass)\n", g_pass);
        return 77;
    }
    std::printf("\nfmp4_segment_check: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
