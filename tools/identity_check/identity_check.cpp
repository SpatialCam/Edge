// Unknown 무작위 id(unknown-<16 hex>) + 갤러리 파일 자가 검증.
//
// 검증 항목:
//   1) id 형식: "unknown-" + 소문자 16진수 16자리(0 채움), 새/예전 형식 판별(예전 = 십진수 1~9자리,
//      숫자로만 된 16자리 무작위 값은 새 형식)
//   2) 기본 생성기로 갤러리가 새 형식 id 를 발급, 연속 발급이 서로 다름, 예전 카운터는 건드리지 않음
//   3) 기본 난수원(getrandom) 10만 개 중복 0, 상위 비트도 고르게 나옴
//   4) 충돌 재생성: 주입 생성기로 기존 id 와 겹치면 다시 뽑음(횟수 집계), 계속 겹치면 Unknown 을 만들지 않음
//   5) 다른 프로세스 20개(fork)가 각자 만든 id 가 모두 다름 — 자식은 id 를 보낸 뒤 kill -9 (재시작 독립성)
//   6) 예전 unknown-N + 새 id + known 이 섞인 갤러리 저장 → 로드 왕복: id 그대로, next_unknown 보존(롤백 안전)
//   7) 예전 엣지가 쓴 v1 파일(unknown-0, unknown-1, next_unknown 2) 그대로 로드·매칭, 예전 카운터 max 규칙
//   8) Top-N 축출이 무작위 id 에서도 동작
//   9) durable 쓰기: saveGallery 뒤 .tmp 없음, 쓰기 지연 측정(평균/최대 ms)
//  10) 없어진 REID_UNKNOWN_SEQ_FILE / _LEASE: 값이 있으면 키마다 warn 1회, 없으면 조용, .seq 안 만듦
//  11) 생성기 예외 → Unknown 안 만듦, 재생성 로그 1..3 후 "used up"(4/3 없음), 숫자로만 된 16자리 무작위 id 는
//      예전 카운터에 안 섞임
//  12) 설정 파싱: 파일 파이프라인, PLACE_SEAT_TOP_FRAC, REID_OVERLAP_IOA([0, 1) — 1.0 은 무시)·REID_OBSERVE_MARGIN·
//      REID_MIN_TRACK_SEC(0..60)
//  13) 갤러리 touch: last_seen 만 갱신(대표 벡터 그대로) → Top-N 축출에서 살아남음, 없는 id 는 false / 클립 기본값 고정
//  14) 멀티 프로토타입(G): absorb → 하위 벡터 2개, 점수 = 최고 하위 벡터, observe 는 가장 닮은 하위 벡터에만,
//      상한 초과 시 가장 오래 매칭 안 된 것 버림, 하위 1개뿐이면 v1 로 저장(롤백), 여러 개면 v2 왕복, 깨진 v2 거부
//  15) 서버 동기화 적용(G): merged_from 채택·흡수·remap, 이름만 갱신 멱등, embedding 후퇴, 매칭 불가, Remove, reset·카메라 변경
//      (로컬 unknown 유지), 갤러리 파일에 sync_version·camera·origin 왕복, 동기화 전 파일은 키 없음
//   (5 의 fork 실패는 kill/waitpid 로 가지 않고 실패 처리 — kill(-1) 은 같은 사용자 프로세스 전부를 죽인다)
//
// 실행: ./identity_check [작업 폴더 기준, 기본 /tmp]   (실패 시 exit 1)

#include "common/durable_file.hpp"
#include "config/pipeline_config.hpp"
#include "identity/gallery_file.hpp"
#include "identity/in_memory_profile_gallery.hpp"
#include "identity/profile_sync_apply.hpp"
#include "identity/unknown_id.hpp"

#include <spdlog/spdlog.h>
#include <spdlog/sinks/ostream_sink.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#include <csignal>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

using namespace edge;
using identity::InMemoryProfileGallery;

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

    std::string g_dir;

    std::string path(const std::string& name) { return g_dir + "/" + name; }

    bool exists(const std::string& p) {
        struct stat st{};
        return ::stat(p.c_str(), &st) == 0;
    }

    std::string readAll(const std::string& p) {
        std::ifstream in(p, std::ios::binary);
        std::stringstream ss;
        ss << in.rdbuf();
        return ss.str();
    }

    void writeRaw(const std::string& p, const std::string& s) {
        std::ofstream out(p, std::ios::binary | std::ios::trunc);
        out << s;
    }

    std::vector<float> vec(int i) {   // 8-d one-hot: 서로 다른 사람
        std::vector<float> v(8, 0.0f);
        v[static_cast<std::size_t>(i % 8)] = 1.0f;
        return v;
    }

    std::set<std::string> ids(const InMemoryProfileGallery& g) {
        std::set<std::string> s;
        for (const auto& p : g.profiles()) s.insert(p.id);
        return s;
    }

    // ------------------------------------------------------------------
    void t1_format() {
        std::printf("[1] id format and old/new classification\n");
        CHECK(identity::formatUnknownId(0) == "unknown-0000000000000000", "zero-padded: %s",
              identity::formatUnknownId(0).c_str());
        CHECK(identity::formatUnknownId(0xffffffffffffffffULL) == "unknown-ffffffffffffffff", "max");
        CHECK(identity::formatUnknownId(0x3f9a0c17e2b84d56ULL) == "unknown-3f9a0c17e2b84d56", "example");
        for (const char* ok : {"unknown-0000000000000000", "unknown-3f9a0c17e2b84d56", "unknown-0123456789012345"})
            CHECK(identity::isRandomUnknownId(ok), "new: %s", ok);
        for (const char* no : {"unknown-3", "unknown-3F9A0C17E2B84D56", "unknown-3f9a0c17e2b84d5", "unknown-3f9a0c17e2b84d567",
                               "unknwn-3f9a0c17e2b84d56", "seungjun", ""})
            CHECK(!identity::isRandomUnknownId(no), "not new: '%s'", no);
        for (const char* ok : {"unknown-0", "unknown-3", "unknown-123456789"})
            CHECK(identity::isLegacyUnknownId(ok), "legacy: %s", ok);
        // 숫자로만 된 16자리 무작위 값(확률 약 5e-4)은 예전 형식으로 오인하지 않는다
        for (const char* no : {"unknown-", "unknown-1234567890", "unknown-0123456789012345", "unknown-3f9a", "seungjun"})
            CHECK(!identity::isLegacyUnknownId(no), "not legacy: '%s'", no);
    }

    void t2_galleryDefault() {
        std::printf("[2] gallery issues new-format ids by default\n");
        InMemoryProfileGallery g;
        const auto a = g.addUnknown(vec(0), 1), b = g.addUnknown(vec(1), 2);
        CHECK(identity::isRandomUnknownId(a) && identity::isRandomUnknownId(b) && a != b, "a=%s b=%s", a.c_str(),
              b.c_str());
        CHECK(g.legacyNextUnknown() == 0 && g.idCollisions() == 0, "legacy counter untouched (%d)", g.legacyNextUnknown());
    }

    void t3_uniqueness() {
        std::printf("[3] 100k ids from the default source: no duplicate\n");
        constexpr int N = 100000;
        std::unordered_set<std::uint64_t> seen;
        seen.reserve(N * 2);
        int high = 0;
        for (int i = 0; i < N; ++i) {
            const std::uint64_t v = identity::randomUnknownBits();
            seen.insert(v);
            if (v >> 63) ++high;
        }
        CHECK(static_cast<int>(seen.size()) == N, "unique %zu / %d", seen.size(), N);
        // 최상위 비트가 대략 절반 (0.48~0.52) — 시드 고정·상위 비트 0 같은 고장 감지
        CHECK(high > N * 48 / 100 && high < N * 52 / 100, "top bit set in %d / %d", high, N);
    }

    void t4_collision() {
        std::printf("[4] collision -> regenerate (max %d), keep colliding -> no Unknown\n",
                    InMemoryProfileGallery::kMaxIdRegenerations);
        InMemoryProfileGallery g;
        std::deque<std::uint64_t> script{7, 7, 7, 8};
        g.setIdGenerator([&] {
            const std::uint64_t v = script.empty() ? 7 : script.front();
            if (!script.empty()) script.pop_front();
            return v;
        });
        const auto a = g.addUnknown(vec(0), 1);
        CHECK(a == identity::formatUnknownId(7) && g.idCollisions() == 0, "first=%s", a.c_str());
        const auto b = g.addUnknown(vec(1), 2);   // 7, 7 겹침 → 8
        CHECK(b == identity::formatUnknownId(8) && g.idCollisions() == 2, "second=%s collisions=%lld", b.c_str(),
              g.idCollisions());
        // 이제 생성기는 계속 7 → 1 + 3 회 모두 겹침 → 만들지 않음
        const auto c = g.addUnknown(vec(2), 3);
        CHECK(c.empty() && g.size() == 2 && g.idCollisions() == 2 + 1 + InMemoryProfileGallery::kMaxIdRegenerations,
              "third='%s' size=%zu collisions=%lld", c.c_str(), g.size(), g.idCollisions());
    }

    void t5_processes() {
        std::printf("[5] 20 processes (each killed -9 after sending its id): all ids differ\n");
        std::set<std::string> got;
        int bad = 0;
        for (int it = 0; it < 20; ++it) {
            int fds[2];
            if (::pipe(fds) != 0) {
                CHECK(false, "pipe");
                return;
            }
            std::fflush(stdout);
            const pid_t pid = ::fork();
            if (pid < 0) {
                // fork 실패: kill(-1, …) 은 같은 사용자의 모든 프로세스를 죽인다 → 절대 kill/waitpid 로 가지 않는다
                ::close(fds[0]);
                ::close(fds[1]);
                CHECK(false, "fork failed at %d: %s", it, std::strerror(errno));
                return;
            }
            if (pid == 0) {
                ::alarm(10);   // 부모가 먼저 죽어도 자식이 남지 않게
                ::close(fds[0]);
                spdlog::set_level(spdlog::level::off);
                InMemoryProfileGallery g;
                const std::string id = g.addUnknown(vec(it), 1);
                char buf[32] = {0};
                std::snprintf(buf, sizeof(buf), "%s", id.c_str());
                if (::write(fds[1], buf, sizeof(buf)) != static_cast<ssize_t>(sizeof(buf))) ::_exit(3);
                for (;;) ::pause();   // 부모가 kill -9
            }
            ::close(fds[1]);
            char buf[32] = {0};
            const ssize_t n = ::read(fds[0], buf, sizeof(buf));
            ::close(fds[0]);
            ::kill(pid, SIGKILL);   // pid > 0 보장 (위에서 실패 처리)
            ::waitpid(pid, nullptr, 0);
            const std::string id(buf);
            if (n != static_cast<ssize_t>(sizeof(buf)) || !identity::isRandomUnknownId(id)) ++bad;
            got.insert(id);
        }
        InMemoryProfileGallery mine;
        got.insert(mine.addUnknown(vec(0), 1));
        CHECK(bad == 0 && got.size() == 21, "bad=%d unique=%zu / 21", bad, got.size());
    }

    void t6_mixedRoundTrip() {
        std::printf("[6] mixed gallery (legacy + random + known) save/load round trip\n");
        InMemoryProfileGallery g;
        InMemoryProfileGallery::Profile legacy;
        legacy.id = "unknown-3";
        legacy.subs.push_back({vec(0), {}, 1, 0});
        CHECK(g.restore(legacy), "restore legacy");
        CHECK(g.upsertKnown("seungjun", "성준", vec(1)), "known");
        g.setLegacyNextUnknown(7);
        const auto fresh = g.addUnknown(vec(2), 1);
        CHECK(identity::isRandomUnknownId(fresh), "fresh=%s", fresh.c_str());
        CHECK(identity::saveGallery(path("t6.yaml"), g), "save");

        InMemoryProfileGallery r;
        const auto lr = identity::loadGallery(path("t6.yaml"), r);
        CHECK(lr.ok && lr.profiles == 3 && lr.known == 1, "load ok=%d profiles=%zu known=%zu (%s)", lr.ok, lr.profiles,
              lr.known, lr.error.c_str());
        CHECK(ids(r) == ids(g), "ids preserved");
        CHECK(r.legacyNextUnknown() == 7, "legacy next preserved: %d", r.legacyNextUnknown());
        // 로드한 갤러리에서 새로 만들어도 예전 카운터는 그대로, 새 id 는 무작위
        const auto more = r.addUnknown(vec(3), 2);
        CHECK(identity::isRandomUnknownId(more) && r.legacyNextUnknown() == 7, "more=%s next=%d", more.c_str(),
              r.legacyNextUnknown());
        CHECK(identity::saveGallery(path("t6b.yaml"), r), "save again");
        CHECK(readAll(path("t6b.yaml")).find("next_unknown: 7") != std::string::npos, "file keeps next_unknown: 7");
        // 매칭: 예전 id·새 id 모두 그대로 찾아진다
        const auto m0 = r.rank(vec(0), 1), m2 = r.rank(vec(2), 1);
        CHECK(!m0.empty() && m0[0].profile_id == "unknown-3" && !m2.empty() && m2[0].profile_id == fresh,
              "rank legacy=%s fresh=%s", m0.empty() ? "-" : m0[0].profile_id.c_str(),
              m2.empty() ? "-" : m2[0].profile_id.c_str());
    }

    void t7_oldFile() {
        std::printf("[7] v1 file written by an old edge loads as-is\n");
        // 예전 엣지가 저장한 모양 (unknown-N, next_unknown) — 8-d 이므로 sum 은 8개
        const std::string oldyaml =
            "%YAML:1.0\n---\nformat: spatialcam-gallery\nversion: 1\ndim: 8\nnext_unknown: 2\nprofiles:\n"
            "   - { id: unknown-0, known: 0, label: \"\", observations: 3, sum: [ 1., 0., 0., 0., 0., 0., 0., 0. ] }\n"
            "   - { id: unknown-5, known: 0, label: \"\", observations: 1, sum: [ 0., 1., 0., 0., 0., 0., 0., 0. ] }\n";
        writeRaw(path("t7.yaml"), oldyaml);
        InMemoryProfileGallery g;
        const auto lr = identity::loadGallery(path("t7.yaml"), g);
        CHECK(lr.ok && lr.profiles == 2, "load ok=%d profiles=%zu (%s)", lr.ok, lr.profiles, lr.error.c_str());
        // 예전 카운터는 max(저장값 2, 최대 id 5 + 1) = 6 으로 보존 — 롤백한 엣지가 unknown-6 부터 이어 감
        CHECK(g.legacyNextUnknown() == 6, "legacy next=%d (want 6)", g.legacyNextUnknown());
        const auto m = g.rank(vec(0), 1);
        CHECK(!m.empty() && m[0].profile_id == "unknown-0", "old id still matches");
        CHECK(identity::isRandomUnknownId(g.addUnknown(vec(4), 1)), "new ids are random even in an old gallery");
    }

    void t8_evict() {
        std::printf("[8] Top-N eviction with random ids\n");
        InMemoryProfileGallery::Params p;
        p.max_unknown = 3;
        InMemoryProfileGallery g(p);
        std::vector<std::string> made;
        for (int i = 0; i < 5; ++i) made.push_back(g.addUnknown(vec(i), static_cast<std::uint64_t>(i + 1)));
        const auto left = ids(g);
        CHECK(g.size() == 3 && left.count(made[4]) && left.count(made[3]) && left.count(made[2]) && !left.count(made[0]),
              "size=%zu (oldest evicted)", g.size());
    }

    void t9_durable() {
        std::printf("[9] durable writes: no tmp left, latency\n");
        InMemoryProfileGallery g;
        for (int i = 0; i < 5; ++i) g.addUnknown(vec(i), 1);
        CHECK(identity::saveGallery(path("t9.yaml"), g) && !exists(path("t9.yaml.tmp")), "gallery save");
        std::string err;
        CHECK(common::commitTmpDurably(path("missing.tmp"), path("missing"), &err) == common::DurableWrite::Failed,
              "missing tmp must fail");
        double sum = 0.0, mx = 0.0;
        const int n = 50;
        for (int i = 0; i < n; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            common::writeFileDurably(path("lat.txt"), "line " + std::to_string(i) + "\n", &err);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            sum += ms;
            mx = std::max(mx, ms);
        }
        CHECK(readAll(path("lat.txt")) == "line " + std::to_string(n - 1) + "\n", "last value");
        std::printf("  durable small-file write x%d: avg %.2f ms, max %.2f ms (dir %s)\n", n, sum / n, mx, g_dir.c_str());
    }

    // spdlog 출력을 문자열로 잡는다
    struct LogCapture {
        std::ostringstream os;
        std::shared_ptr<spdlog::logger> prev;
        explicit LogCapture(spdlog::level::level_enum lvl = spdlog::level::warn) {
            prev = spdlog::default_logger();
            auto lg = std::make_shared<spdlog::logger>("capture",
                                                       std::make_shared<spdlog::sinks::ostream_sink_mt>(os));
            lg->set_level(lvl);
            lg->set_pattern("%l %v");
            spdlog::set_default_logger(lg);
        }
        ~LogCapture() { spdlog::set_default_logger(prev); }
        std::size_t count(const std::string& needle) const {
            const std::string s = os.str();
            std::size_t n = 0;
            for (auto p = s.find(needle); p != std::string::npos; p = s.find(needle, p + 1)) ++n;
            return n;
        }
    };

    void t10_seqKeys() {
        std::printf("[10] removed REID_UNKNOWN_SEQ_* keys warn and are ignored\n");
        ::setenv("REID_UNKNOWN_SEQ_FILE", "/tmp/old.seq", 1);
        ::setenv("REID_UNKNOWN_SEQ_LEASE", "16", 1);
        {
            LogCapture cap;
            (void)config::PipelineConfig::from_env();
            CHECK(cap.count("REID_UNKNOWN_SEQ_FILE=/tmp/old.seq is ignored") == 1 &&
                      cap.count("REID_UNKNOWN_SEQ_LEASE=16 is ignored") == 1,
                  "one warn per key");
        }
        ::unsetenv("REID_UNKNOWN_SEQ_FILE");
        ::unsetenv("REID_UNKNOWN_SEQ_LEASE");
        {
            LogCapture cap;
            (void)config::PipelineConfig::from_env();
            CHECK(cap.count("REID_UNKNOWN_SEQ") == 0, "no warn when unset");
        }
        CHECK(!exists("/tmp/old.seq"), "no seq file created");
    }

    // 조각 스풀 상한 경고: 녹화가 켜져 있을 때만, 가장 큰 조각(키프레임 없이 닫히는 3 × 조각 길이) 기준
    void t10b_staySpoolWarn() {
        std::printf("[10b] CLIP_STAY_SPOOL_MAX_GB below the largest segment warns only when stay recording is on\n");
        const char* needle = "CLIP_STAY_SPOOL_MAX_GB (";
        // 50000 kbps × 10 s = 62.5 MB, 3 배 = 187.5 MB = 0.1746 GiB. 스풀 상한은 GiB 로 적용된다(main: × 2^30)
        ::setenv("CLIP_BITRATE_KBPS", "50000", 1);
        ::setenv("CLIP_STAY_SEGMENT_SEC", "10", 1);
        ::setenv("CLIP_ENABLED", "1", 1);
        const auto warns = [&](const char* enabled, const char* spool_gb) {
            ::setenv("CLIP_STAY_ENABLED", enabled, 1);
            ::setenv("CLIP_STAY_SPOOL_MAX_GB", spool_gb, 1);
            LogCapture cap;
            (void)config::PipelineConfig::from_env();
            return cap.count(needle);
        };
        CHECK(warns("1", "0.01") == 1, "enabled, spool below one segment: one warn");
        CHECK(warns("0", "0.01") == 0, "disabled: no warn (the segment spool is not used)");
        CHECK(warns("1", "0.1") == 1, "enabled, spool holds a normal segment but not a 3x one: warn");
        CHECK(warns("1", "0.2") == 0, "enabled, spool above the 3x segment: no warn");
        // 단위: 0.18 GiB = 193.3 MB 는 187.5 MB 를 담는다(십진 GB 로 재면 0.18 < 0.1875 라 잘못 경고한다)
        CHECK(warns("1", "0.17") == 1 && warns("1", "0.18") == 0,
              "the threshold is in GiB like the real cap: 0.17 warns, 0.18 (193 MB >= 187.5 MB) does not");
        {
            LogCapture cap;
            ::setenv("CLIP_STAY_SPOOL_MAX_GB", "0.17", 1);
            (void)config::PipelineConfig::from_env();
            CHECK(cap.count("GiB) is smaller than the largest segment (about 0.175 GiB") == 1,
                  "the message gives both sizes in GiB");
        }
        // CLIP_ENABLED=0: 녹화가 아예 돌지 않는다 → 스풀 크기 경고는 없고, 그 사실을 알리는 경고 하나만
        ::setenv("CLIP_ENABLED", "0", 1);
        {
            ::setenv("CLIP_STAY_ENABLED", "1", 1);
            ::setenv("CLIP_STAY_SPOOL_MAX_GB", "0.01", 1);
            LogCapture cap;
            (void)config::PipelineConfig::from_env();
            CHECK(cap.count(needle) == 0 && cap.count("CLIP_STAY_ENABLED=1 but CLIP_ENABLED=0") == 1,
                  "CLIP_ENABLED=0: no spool warn, only the warn that stay recording cannot run");
        }
        for (const char* k : {"CLIP_BITRATE_KBPS", "CLIP_STAY_SEGMENT_SEC", "CLIP_STAY_ENABLED", "CLIP_STAY_SPOOL_MAX_GB",
                              "CLIP_ENABLED"})
            ::unsetenv(k);
    }

    // 설정 단위 시험이 이미 여기 있어(t10) 같이 둔다: VIDEO_SOURCE=file 파이프라인이 플랫폼(nvvidconv 유무)에 맞나
    void t12_filePipeline() {
        std::printf("[12] VIDEO_SOURCE=file pipeline: nvvidconv after decodebin only when available\n");
        ::setenv("VIDEO_SOURCE", "file", 1);
        ::setenv("VIDEO_FILE", "/tmp/x.mp4", 1);
        ::unsetenv("PIPELINE_STR");
        ::unsetenv("VIDEO_FILE_CONVERT");
        ::unsetenv("CLIP_ENABLED");   // 클립 분기 있는 문자열·fallback 둘 다 보려면 기본(켜짐)
        ::unsetenv("FRAME_WIDTH");
        ::unsetenv("FRAME_HEIGHT");
        const std::string nv = "decodebin ! nvvidconv ! video/x-raw,format=BGRx,width=1280,height=720 ! tee";
        config::PipelineConfig::set_element_probe(nullptr);
        {
            const auto c = config::PipelineConfig::from_env();
            CHECK(c.pipeline_str.find("decodebin ! tee") != std::string::npos &&
                      c.pipeline_str.find("nvvidconv") == std::string::npos && c.input_is_file,
                  "no probe (laptop) -> CPU path unchanged");
        }
        config::PipelineConfig::set_element_probe([](const char* n) { return std::string(n) == "nvvidconv"; });
        {
            const auto c = config::PipelineConfig::from_env();
            CHECK(c.pipeline_str.find(nv) != std::string::npos &&
                      c.pipeline_str.find("! videoconvert ! videoscale ! video/x-raw,format=BGR,") != std::string::npos &&
                      c.pipeline_str_fallback.find("decodebin ! nvvidconv ! video/x-raw,format=BGRx,width=1280,height=720 ! videoconvert") !=
                          std::string::npos,
                  "nvvidconv present (Jetson) -> system-memory BGRx then the CPU tail (with and without clip branch)");
        }
        // nvvidconv 출력 크기는 설정된 입력 해상도(FRAME_WIDTH/HEIGHT)다. 크기가 없으면 tee 뒤 클립 분기의 640x360 으로
        // 협상돼 추론 분기가 반해상도를 다시 키운 화면을 보게 된다.
        ::setenv("FRAME_WIDTH", "960", 1);
        ::setenv("FRAME_HEIGHT", "540", 1);
        {
            const auto c = config::PipelineConfig::from_env();
            CHECK(c.pipeline_str.find("nvvidconv ! video/x-raw,format=BGRx,width=960,height=540 ! tee") !=
                          std::string::npos &&
                      c.pipeline_str_fallback.find("nvvidconv ! video/x-raw,format=BGRx,width=960,height=540 !") !=
                          std::string::npos,
                  "nvvidconv output is pinned to FRAME_WIDTH x FRAME_HEIGHT (not left to tee negotiation)");
        }
        // 0 이하의 크기는 caps 에 넣지 않는다: warn 1회 후 둘 다 기본값(1280x720). 한쪽만 틀려도 둘 다 기본값.
        for (const auto& [w, h] : {std::pair<const char*, const char*>{"0", "540"}, {"960", "-1"}, {"-5", "0"}}) {
            ::setenv("FRAME_WIDTH", w, 1);
            ::setenv("FRAME_HEIGHT", h, 1);
            LogCapture cap;
            const auto c = config::PipelineConfig::from_env();
            CHECK(c.width == 1280 && c.height == 720 && cap.count("must be positive") == 1 &&
                      c.pipeline_str.find("width=1280,height=720") != std::string::npos &&
                      c.pipeline_str.find("width=" + std::string(w) + ",") == std::string::npos,
                  "FRAME_WIDTH=%s FRAME_HEIGHT=%s -> warned once (%zu) and default 1280x720 (got %dx%d), not in the caps",
                  w, h, cap.count("must be positive"), c.width, c.height);
        }
        ::unsetenv("FRAME_WIDTH");
        ::unsetenv("FRAME_HEIGHT");
        ::setenv("VIDEO_FILE_CONVERT", "none", 1);
        {
            const auto c = config::PipelineConfig::from_env();
            CHECK(c.pipeline_str.find("nvvidconv") == std::string::npos, "VIDEO_FILE_CONVERT=none -> CPU path");
        }
        ::setenv("VIDEO_FILE_CONVERT", "NONE", 1);
        {
            const auto c = config::PipelineConfig::from_env();
            CHECK(c.pipeline_str.find("nvvidconv") == std::string::npos, "VIDEO_FILE_CONVERT is case-insensitive");
        }
        ::setenv("VIDEO_FILE_CONVERT", "nvvid", 1);
        {
            LogCapture cap;
            const auto c = config::PipelineConfig::from_env();
            CHECK(cap.count("VIDEO_FILE_CONVERT='nvvid' unknown") == 1 && c.pipeline_str.find(nv) != std::string::npos,
                  "unknown VIDEO_FILE_CONVERT warns once and falls back to auto");
        }
        config::PipelineConfig::set_element_probe(nullptr);
        ::setenv("VIDEO_FILE_CONVERT", "nvvidconv", 1);
        {
            const auto c = config::PipelineConfig::from_env();
            CHECK(c.pipeline_str.find(nv) != std::string::npos, "VIDEO_FILE_CONVERT=nvvidconv forces it");
        }
        ::unsetenv("VIDEO_FILE_CONVERT");
        // PLACE_SEAT_TOP_FRAC 파싱(범위 0~1) — 의자·벤치 값으로 넣는 것은 main 의 덮어쓰기
        ::setenv("PLACE_SEAT_TOP_FRAC", "0.6", 1);
        {
            const auto c = config::PipelineConfig::from_env();
            CHECK(c.graph_tuning.place_seat_top_frac && *c.graph_tuning.place_seat_top_frac == 0.6f,
                  "PLACE_SEAT_TOP_FRAC=0.6 parsed");
        }
        ::setenv("PLACE_SEAT_TOP_FRAC", "1.5", 1);
        {
            const auto c = config::PipelineConfig::from_env();
            CHECK(!c.graph_tuning.place_seat_top_frac, "PLACE_SEAT_TOP_FRAC out of range ignored");
        }
        ::unsetenv("PLACE_SEAT_TOP_FRAC");
        // Re-ID 겹침 게이트·observe margin 파싱 (범위 밖은 무시 → 기본값)
        ::setenv("REID_OVERLAP_IOA", "0.3", 1);
        ::setenv("REID_OBSERVE_MARGIN", "0.05", 1);
        ::setenv("REID_OVERLAP_COVISIBLE_SEC", "0.5", 1);
        {
            const auto c = config::PipelineConfig::from_env();
            const auto& r = c.reid_tuning;
            CHECK(r.overlap_ioa && *r.overlap_ioa == 0.3f && r.observe_margin && *r.observe_margin == 0.05f &&
                      r.overlap_covisible_sec && *r.overlap_covisible_sec == 0.5f,
                  "REID_OVERLAP_IOA / REID_OBSERVE_MARGIN / REID_OVERLAP_COVISIBLE_SEC parsed");
        }
        ::setenv("REID_OVERLAP_IOA", "1.5", 1);
        ::setenv("REID_OBSERVE_MARGIN", "-0.1", 1);
        {
            const auto c = config::PipelineConfig::from_env();
            CHECK(!c.reid_tuning.overlap_ioa && !c.reid_tuning.observe_margin,
                  "REID_OVERLAP_IOA / REID_OBSERVE_MARGIN out of range ignored");
        }
        // REID_OVERLAP_IOA 유효 범위는 [0, 1): IoA 는 1 을 넘지 못해 1.0 은 절대 막지 않는다 → warn 1회 후 무시(기본 = 끔)
        ::unsetenv("REID_OBSERVE_MARGIN");
        ::setenv("REID_OVERLAP_IOA", "1.0", 1);
        {
            LogCapture cap;
            const auto c = config::PipelineConfig::from_env();
            CHECK(!c.reid_tuning.overlap_ioa && cap.count("can never gate") == 1,
                  "REID_OVERLAP_IOA=1.0 warned once and ignored (warns %zu)", cap.count("can never gate"));
        }
        ::setenv("REID_OVERLAP_IOA", "0.99", 1);
        {
            const auto c = config::PipelineConfig::from_env();
            CHECK(c.reid_tuning.overlap_ioa && *c.reid_tuning.overlap_ioa == 0.99f, "REID_OVERLAP_IOA=0.99 parsed");
        }
        // REID_MIN_TRACK_SEC (0..60 s). 범위 밖은 무시 → 기본값(ReIdPolicy 1.5 s)
        ::setenv("REID_MIN_TRACK_SEC", "2.5", 1);
        {
            const auto c = config::PipelineConfig::from_env();
            CHECK(c.reid_tuning.min_track_sec && *c.reid_tuning.min_track_sec == 2.5f, "REID_MIN_TRACK_SEC=2.5 parsed");
        }
        ::setenv("REID_MIN_TRACK_SEC", "0", 1);
        {
            const auto c = config::PipelineConfig::from_env();
            CHECK(c.reid_tuning.min_track_sec && *c.reid_tuning.min_track_sec == 0.0f, "REID_MIN_TRACK_SEC=0 (off) parsed");
        }
        ::setenv("REID_MIN_TRACK_SEC", "61", 1);
        {
            const auto c = config::PipelineConfig::from_env();
            CHECK(!c.reid_tuning.min_track_sec, "REID_MIN_TRACK_SEC=61 out of range ignored");
        }
        ::setenv("REID_MIN_TRACK_SEC", "-1", 1);
        {
            const auto c = config::PipelineConfig::from_env();
            CHECK(!c.reid_tuning.min_track_sec, "REID_MIN_TRACK_SEC=-1 out of range ignored");
        }
        ::unsetenv("REID_MIN_TRACK_SEC");
        ::unsetenv("REID_OVERLAP_IOA");
        ::unsetenv("REID_OVERLAP_COVISIBLE_SEC");
        ::unsetenv("VIDEO_SOURCE");
        ::unsetenv("VIDEO_FILE");
    }

    void t11_generatorFailures() {
        std::printf("[11] generator throws / regeneration log count\n");
        {
            InMemoryProfileGallery g;
            g.setIdGenerator([]() -> std::uint64_t { throw std::runtime_error("no entropy"); });
            LogCapture cap(spdlog::level::err);
            const auto id = g.addUnknown(vec(0), 1);
            CHECK(id.empty() && g.size() == 0 && cap.count("random source failed (no entropy)") == 1,
                  "throwing source -> no Unknown, error logged");
        }
        {
            InMemoryProfileGallery g;
            g.setIdGenerator([] { return std::uint64_t{7}; });
            CHECK(!g.addUnknown(vec(0), 1).empty(), "first id");
            LogCapture cap;
            CHECK(g.addUnknown(vec(1), 2).empty(), "always colliding -> none");
            const int max = InMemoryProfileGallery::kMaxIdRegenerations;
            CHECK(cap.count("regenerating (") == static_cast<std::size_t>(max) &&
                      cap.count("(" + std::to_string(max + 1) + "/") == 0 && cap.count("regenerations used up") == 1,
                  "logs regenerating 1..%d then used up (never %d/%d)", max, max + 1, max);
        }
        {
            // 숫자로만 된 16자리 무작위 id 는 옛 번호로 읽지 않는다 (예전 카운터에 영향 없음)
            const std::string y =
                "%YAML:1.0\n---\nformat: spatialcam-gallery\nversion: 1\ndim: 8\nnext_unknown: 3\nprofiles:\n"
                "   - { id: unknown-0123456789012345, known: 0, label: \"\", observations: 1, "
                "sum: [ 1., 0., 0., 0., 0., 0., 0., 0. ] }\n";
            writeRaw(path("t11.yaml"), y);
            InMemoryProfileGallery g;
            const auto lr = identity::loadGallery(path("t11.yaml"), g);
            CHECK(lr.ok && g.legacyNextUnknown() == 3, "all-digit random id ignored by legacy counter (next=%d)",
                  g.legacyNextUnknown());
        }
    }

    // 경계 매칭(match_thresh ≤ score < match_thresh + observe_margin)은 observe 대신 touch: last_seen 만 갱신.
    void t13_touchAndDefaults() {
        std::printf("[13] gallery touch (last_seen only) keeps a borderline-matched unknown from LRU eviction; clip defaults\n");
        InMemoryProfileGallery::Params p;
        p.max_unknown = 2;
        InMemoryProfileGallery g(p);
        const auto u1 = g.addUnknown(vec(0), 1), u2 = g.addUnknown(vec(1), 2);
        const auto before = g.rank(vec(0), 1);
        CHECK(g.touch(u1, 10), "touch on an existing id returns true");
        const auto after = g.rank(vec(0), 1);
        const auto& p1 = g.profiles().front();   // u1 (첫 프로필)
        CHECK(!before.empty() && !after.empty() && after[0].profile_id == u1 && after[0].score == before[0].score &&
                  p1.id == u1 && p1.observations == 1 && p1.last_seen_ns == 10,
              "touch leaves the prototype alone, only last_seen moves (obs %d, last_seen %llu)", p1.observations,
              static_cast<unsigned long long>(p1.last_seen_ns));
        CHECK(g.touch(u1, 5) && g.profiles().front().last_seen_ns == 10, "touch with an older ts does not move last_seen back");
        CHECK(!g.touch("unknown-ffffffffffffffff", 11) && g.size() == 2, "touch on an unknown id returns false, adds nothing");
        // u3 추가 → Unknown 3 > 2: last_seen 이 가장 오래된 u2(2)가 빠진다. touch 가 없었다면 u1(1)이 빠졌다.
        const auto u3 = g.addUnknown(vec(2), 11);
        const auto left = ids(g);
        CHECK(g.size() == 2 && left.count(u1) && left.count(u3) && !left.count(u2), "touched u1 kept, u2 evicted (size %zu)",
              g.size());

        // 클립 인코딩 기본값 고정 (8162859: 30 fps / 1200 kbps). 나머지 기본값(ReIdPolicy·fall)은 scene_check [21f].
        // GrpcClipSender::Params{}.stream_timeout(60000 ms)은 고정하지 않는다: grpc_clip_sender 를 링크하는 타깃은
        // grpc_auth_probe(시험이 아닌 probe)뿐이다.
        const config::PipelineConfig cfg{};
        CHECK(cfg.clip.fps == 30 && cfg.clip.bitrate_kbps == 1200, "clip defaults fps %d (want 30), bitrate %d kbps (want 1200)",
              cfg.clip.fps, cfg.clip.bitrate_kbps);
        // 체류 전체 영상(녹화 조각) 기본값 고정: 꺼짐(서버 구현 뒤에 켠다 — proto 주석과 같은 값), TS, 10 s, 2 h, 2 GiB
        const auto& cs = cfg.clip_stay;
        CHECK(!cs.enabled && cs.format == "ts" && cs.segment_sec == 10.0f && cs.max_sec == 7200.0f && cs.spool_max_gb == 2.0f &&
                  cs.stuck_max_transient == 20,
              "clip stay defaults enabled %d format %s segment %.0f s max %.0f s spool %.1f GB stuck %d (want 0, ts, 10, 7200, 2, 20)",
              cs.enabled, cs.format.c_str(), cs.segment_sec, cs.max_sec, cs.spool_max_gb, cs.stuck_max_transient);
    }

    void t14_multiPrototype() {
        std::printf("[14] multi-prototype profiles (absorb, best-sub rank, nearest-sub observe, cap, v1/v2 file)\n");
        auto mix = [](float a, int i, float b, int j) {
            std::vector<float> v(8, 0.0f);
            v[static_cast<std::size_t>(i)] = a;
            v[static_cast<std::size_t>(j)] = b;
            double n = 0;
            for (float x : v) n += static_cast<double>(x) * x;
            for (float& x : v) x = static_cast<float>(x / std::sqrt(n));
            return v;
        };
        InMemoryProfileGallery g;
        const auto black = g.addUnknown(vec(0), 1), green = g.addUnknown(vec(1), 2), other = g.addUnknown(vec(5), 3);
        CHECK(!g.absorb(black, black) && !g.absorb(black, "unknown-ffffffffffffffff") && g.size() == 3,
              "absorb rejects the same id and a missing id");
        CHECK(g.absorb(black, green) && g.size() == 2, "absorb removes the source (size %zu)", g.size());
        const auto& pb = g.profiles().front();
        CHECK(pb.id == black && pb.subs.size() == 2 && pb.observations == 2 && pb.last_seen_ns == 2,
              "target has 2 subs, obs 2, last_seen = later (subs %zu, obs %d, last_seen %llu)", pb.subs.size(),
              pb.observations, static_cast<unsigned long long>(pb.last_seen_ns));
        const auto r0 = g.rank(vec(0), 1), r1 = g.rank(vec(1), 1);
        CHECK(!r0.empty() && !r1.empty() && r0[0].profile_id == black && r1[0].profile_id == black &&
                  r0[0].score > 0.99f && r1[0].score > 0.99f,
              "both outfits match the merged profile at full score (%.3f, %.3f) - not an averaged 0.71",
              r0.empty() ? -1.0 : r0[0].score, r1.empty() ? -1.0 : r1[0].score);
        // 초록에 가까운 관측 → 초록 하위 벡터에만 반영, 검정 하위 벡터 그대로
        CHECK(g.observe(black, mix(0.2f, 0, 1.0f, 1), 20), "observe the merged profile");
        const auto& pb2 = g.profiles().front();
        CHECK(pb2.subs[0].observations == 1 && pb2.subs[1].observations == 2 && pb2.subs[0].prototype[0] > 0.999f,
              "only the nearest sub learns (black obs %d, green obs %d)", pb2.subs[0].observations,
              pb2.subs[1].observations);
        // 근접 쌍: 남(other 쪽에 가까운 사람)의 질의는 합친 프로필로 끌려가지 않는다
        const auto rq = g.rank(mix(0.3f, 0, 1.0f, 5), 2);
        CHECK(rq.size() == 2 && rq[0].profile_id == other, "a query near another person still ranks that person first");

        // v2 왕복 + 하위 1개뿐이면 v1
        CHECK(identity::saveGallery(path("t14.yaml"), g), "save multi");
        const std::string y = readAll(path("t14.yaml"));
        CHECK(y.find("version: 2") != std::string::npos && y.find("subs:") != std::string::npos,
              "a profile with 2 subs is saved as v2");
        InMemoryProfileGallery r;
        const auto lr = identity::loadGallery(path("t14.yaml"), r);
        const auto rr = r.rank(vec(1), 1);
        CHECK(lr.ok && r.size() == 2 && r.profiles().front().subs.size() == 2 && !rr.empty() && rr[0].profile_id == black &&
                  std::fabs(rr[0].score - g.rank(vec(1), 1)[0].score) < 1e-5f,
              "v2 round trip keeps subs and scores (%s)", lr.error.c_str());
        InMemoryProfileGallery single;
        single.addUnknown(vec(2), 1);
        CHECK(identity::saveGallery(path("t14s.yaml"), single) &&
                  readAll(path("t14s.yaml")).find("version: 1") != std::string::npos &&
                  readAll(path("t14s.yaml")).find("subs:") == std::string::npos,
              "single-sub galleries stay v1 (old edges can still read them)");

        // 상한: max_subs 3, 4개 합침 → 3개, 가장 오래 매칭 안 된 것이 빠짐
        InMemoryProfileGallery::Params cp;
        cp.max_subs = 3;
        InMemoryProfileGallery c(cp);
        const auto t = c.addUnknown(vec(0), 100);
        std::vector<std::string> src;
        for (int i = 1; i <= 3; ++i) src.push_back(c.addUnknown(vec(i), static_cast<std::uint64_t>(10 * i)));
        for (const auto& id : src) c.absorb(t, id);
        const auto& pc = c.profiles().front();
        bool dropped_oldest = true;
        for (const auto& sub : pc.subs) if (sub.prototype[1] > 0.5f) dropped_oldest = false;   // vec(1) 이 ts 10 (가장 오래)
        CHECK(c.size() == 1 && pc.subs.size() == 3 && dropped_oldest, "cap 3: %zu subs, least recently matched dropped %d",
              pc.subs.size(), dropped_oldest);

        // 리뷰 보강: source 가 target 보다 앞(erase 가 target 을 옮김), Known 보존, trim 뒤 observations, v2 재저장
        {
            InMemoryProfileGallery k(cp);   // max_subs 3
            const auto src_first = k.addUnknown(vec(1), 5);
            k.upsertKnown("dad", "아빠", vec(0), 6);
            const auto u = k.addUnknown(vec(2), 7);
            CHECK(k.absorb(u, src_first) && k.absorb(u, "dad") && k.size() == 1, "absorb with the source before the target");
            const auto& pk = k.profiles().front();
            CHECK(pk.id == u && pk.known && pk.label == "아빠" && pk.subs.size() == 3 && pk.first_seen_ns == 5,
                  "unknown target absorbing a known source stays known (known %d, label '%s', first_seen %llu)", pk.known,
                  pk.label.c_str(), static_cast<unsigned long long>(pk.first_seen_ns));
            const auto extra = k.addUnknown(vec(3), 8);
            k.observe(extra, vec(3), 9);
            CHECK(k.absorb(u, extra), "absorb over the cap");
            int sum = 0;
            for (const auto& sub : k.profiles().front().subs) sum += sub.observations;
            CHECK(k.profiles().front().subs.size() == 3 && k.profiles().front().observations == sum,
                  "after trim the profile observations equal the sum of kept subs (%d vs %d)",
                  k.profiles().front().observations, sum);
            k.upsertKnown(u, "아빠", vec(3), 10);   // multi-sub 에 upsertKnown → 가장 닮은 하위 벡터에만
            CHECK(k.profiles().front().subs.size() == 3, "upsertKnown on a multi-sub profile adds no sub");
        }
        {
            InMemoryProfileGallery again;
            CHECK(identity::loadGallery(path("t14.yaml"), again).ok && identity::saveGallery(path("t14r.yaml"), again) &&
                      readAll(path("t14r.yaml")).find("version: 2") != std::string::npos,
                  "a loaded v2 gallery saves as v2 again");
        }

        // 깨진 v2: subs 없음 / 상한 초과 / 하위 벡터 차원 불일치 → 전부 거부
        const std::string head = "%YAML:1.0\n---\nformat: spatialcam-gallery\nversion: 2\ndim: 8\nnext_unknown: 0\nprofiles:\n";
        writeRaw(path("t14bad.yaml"), head + "   - { id: a, known: 0, label: \"\" }\n");
        InMemoryProfileGallery b1;
        CHECK(!identity::loadGallery(path("t14bad.yaml"), b1).ok && b1.size() == 0, "v2 profile without subs is rejected");
        std::string many = head + "   - { id: a, known: 0, label: \"\", subs: [";
        for (int i = 0; i < 9; ++i) many += std::string(i ? ", " : "") + "{ observations: 1, sum: [ 1., 0., 0., 0., 0., 0., 0., 0. ] }";
        writeRaw(path("t14bad2.yaml"), many + "] }\n");
        InMemoryProfileGallery b2;
        const auto l2 = identity::loadGallery(path("t14bad2.yaml"), b2);
        CHECK(!l2.ok && b2.size() == 0, "9 subs (> max 8) is rejected (%s)", l2.error.c_str());
        writeRaw(path("t14bad3.yaml"), head + "   - { id: a, known: 0, label: \"\", subs: [ { observations: 1, sum: [ 1., 0., 0., 0., 0., 0., 0., 0. ] }, "
                                              "{ observations: 1, sum: [ 1., 0. ] } ] }\n");
        InMemoryProfileGallery b3;
        CHECK(!identity::loadGallery(path("t14bad3.yaml"), b3).ok && b3.size() == 0, "a v2 sub with the wrong dim is rejected");
    }

    void t15_syncApply() {
        std::printf("[15] profile sync apply (merged_from, rename, embedding fallback, remove, reset, file, sub_embeddings, rebuild pair)\n");
        using identity::SyncBatch;
        using identity::SyncChange;
        auto up = [](std::string id, std::string name, std::vector<std::string> merged, std::vector<float> emb = {}) {
            SyncChange c;
            c.upsert.profile_id = std::move(id);
            c.upsert.display_name = std::move(name);
            c.upsert.merged_from = std::move(merged);
            c.upsert.embedding = std::move(emb);
            return c;
        };
        auto rm = [](std::string id) {
            SyncChange c;
            c.remove = true;
            c.upsert.profile_id = std::move(id);
            return c;
        };
        identity::SyncApplyState st;
        InMemoryProfileGallery g;
        const auto black = g.addUnknown(vec(0), 1), green = g.addUnknown(vec(1), 2), kid = g.addUnknown(vec(2), 3);
        SyncBatch b;
        b.camera_id = "cam-1";
        b.version = 5;
        b.changes = {up("p-dad", "아빠", {black, green, "unknown-gone"})};
        auto r = identity::applyProfileChanges(g, b, st, 8);
        const auto rk = g.rank(vec(1), 1);
        CHECK(r.changed && g.has("p-dad") && !g.has(black) && !g.has(green) && g.has(kid) && g.size() == 2,
              "merged_from: first unknown adopted as p-dad, second absorbed, others untouched (size %zu)", g.size());
        CHECK(r.remaps.size() == 2 && r.remaps[0] == std::make_pair(black, std::string("p-dad")) &&
                  r.remaps[1] == std::make_pair(green, std::string("p-dad")) && r.ignored_merged == 1,
              "remaps (%zu) for both local ids, unknown-gone ignored (%d)", r.remaps.size(), r.ignored_merged);
        CHECK(!rk.empty() && rk[0].profile_id == "p-dad" && rk[0].known && rk[0].score > 0.99f,
              "both outfits now match p-dad as known");
        CHECK(g.syncVersion() == 5 && g.syncCamera() == "cam-1", "sync version/camera stored");
        // 같은 변경 다시(크래시 뒤 재수신) → 멱등, 이름만 바뀌면 이름만
        auto r2 = identity::applyProfileChanges(g, b, st, 8);
        CHECK(g.size() == 2 && r2.remaps.empty() && g.has("p-dad"), "replaying the same change is idempotent");
        b.changes = {up("p-dad", "아버지", {})};
        b.version = 6;
        identity::applyProfileChanges(g, b, st, 8);
        std::string label;
        for (const auto& p : g.profiles()) if (p.id == "p-dad") label = p.label;
        CHECK(label == "아버지", "rename only updates the label ('%s')", label.c_str());
        // 로컬에 없음 + embedding → 후퇴 생성 / embedding 차원 틀림·없음 → 매칭 불가
        b.changes = {up("p-mom", "엄마", {"unknown-evicted"}, vec(5)), up("p-x", "x", {}, std::vector<float>(4, 0.5f)),
                     up("p-y", "y", {})};
        b.version = 7;
        auto r3 = identity::applyProfileChanges(g, b, st, 8);
        CHECK(g.has("p-mom") && !g.has("p-x") && !g.has("p-y") && r3.created_from_embedding == 1 && r3.unmatched == 2,
              "embedding fallback creates p-mom; wrong-dim and empty embeddings stay unmatched (%d)", r3.unmatched);
        // 저장 → 로드: origin·sync 왕복
        CHECK(identity::saveGallery(path("t15.yaml"), g), "save synced gallery");
        const std::string y = readAll(path("t15.yaml"));
        InMemoryProfileGallery l;
        const auto lr = identity::loadGallery(path("t15.yaml"), l);
        int server = 0;
        for (const auto& p : l.profiles()) server += p.from_server ? 1 : 0;
        CHECK(lr.ok && l.syncVersion() == 7 && l.syncCamera() == "cam-1" && server == 2 &&
                  y.find("origin: server") != std::string::npos,
              "file keeps sync_version 7, camera, origin (server profiles %d)", server);
        // Remove → 지움, removed 목록
        b.changes = {rm("p-mom"), rm("p-none")};
        b.version = 8;
        auto r4 = identity::applyProfileChanges(g, b, st, 8);
        CHECK(!g.has("p-mom") && r4.removed == std::vector<std::string>{"p-mom"}, "remove deletes p-mom only");
        // reset: 서버 출처 전부 지우고 받은 것으로, 로컬 unknown·파일 편집 Known 은 유지
        g.upsertKnown("hand-edited", "수동", vec(6));
        b.reset = true;
        b.changes = {up("p-new", "새", {}, vec(7))};
        b.version = 2;
        auto r5 = identity::applyProfileChanges(g, b, st, 8);
        CHECK(!g.has("p-dad") && g.has(kid) && g.has("hand-edited") && g.has("p-new") && g.syncVersion() == 2 &&
                  std::find(r5.removed.begin(), r5.removed.end(), "p-dad") != r5.removed.end(),
              "reset removes server profiles, keeps local unknown and hand-edited known, version goes back to 2");
        // 다른 카메라 갤러리 → reset 처럼
        b.reset = false;
        b.camera_id = "cam-2";
        b.changes = {};
        auto r6 = identity::applyProfileChanges(g, b, st, 8);
        CHECK(!g.has("p-new") && g.has(kid) && g.syncCamera() == "cam-2" && r6.removed.size() == 1,
              "gallery moved to another camera -> server profiles dropped, local kept");
        // ---- 리뷰 G2 보강 ----
        {   // 빈 갤러리(재설치 직후): expected_dim 으로 embedding 후퇴 생성
            InMemoryProfileGallery e;
            identity::SyncApplyState es;
            SyncBatch eb;
            eb.camera_id = "cam-1";
            eb.version = 3;
            eb.changes = {up("p-dad", "아빠", {"unknown-lost"}, vec(0)), up("p-bad", "x", {}, std::vector<float>(8, 0.0f))};
            const auto er = identity::applyProfileChanges(e, eb, es, 8);
            CHECK(e.has("p-dad") && !e.has("p-bad") && er.created_from_embedding == 1 && e.dim() == 8,
                  "empty gallery: embedding fallback works with the expected dim; a zero vector is refused");
        }
        {   // reset 여러 페이지: 다시 온 프로필은 하위 벡터 유지·removed 아님, 끝내 안 온 것만 마지막 페이지에서 지움
            InMemoryProfileGallery m;
            identity::SyncApplyState ms;
            const auto a1 = m.addUnknown(vec(0), 1), a2 = m.addUnknown(vec(1), 2), c1 = m.addUnknown(vec(4), 3);
            SyncBatch mb;
            mb.camera_id = "cam-1";
            mb.version = 4;
            mb.changes = {up("p-a", "a", {a1, a2}), up("p-c", "c", {c1})};
            identity::applyProfileChanges(m, mb, ms, 8);
            mb.reset = true;
            mb.has_more = true;
            mb.version = 1;
            mb.changes = {};
            const auto p1 = identity::applyProfileChanges(m, mb, ms, 8);
            CHECK(m.has("p-a") && m.has("p-c") && p1.removed.empty(), "reset page 1: nothing removed yet");
            CHECK(m.syncVersion() == 4, "reset page 1: stored version stays 4 until the last page (crash-safe)");
            mb.reset = false;
            mb.has_more = false;
            mb.version = 2;
            mb.changes = {up("p-a", "a", {})};
            const auto p2 = identity::applyProfileChanges(m, mb, ms, 8);
            std::size_t subs = 0;
            for (const auto& pr : m.profiles()) if (pr.id == "p-a") subs = pr.subs.size();
            CHECK(m.has("p-a") && subs == 2 && !m.has("p-c") && p2.removed == std::vector<std::string>{"p-c"},
                  "last page: p-a kept with its 2 subs, only p-c (not re-sent) removed");
            CHECK(m.syncVersion() == 2, "last page stores the reset's version");
        }
        {   // 거부: camera 없음 / reset 아닌 version 역행. 변화 없는 재수신은 저장 안 함
            SyncBatch vb;
            vb.camera_id = "cam-2";
            vb.version = g.syncVersion() - 1;
            const auto r_old = identity::applyProfileChanges(g, vb, st, 8);
            vb.camera_id.clear();
            const auto r_cam = identity::applyProfileChanges(g, vb, st, 8);
            vb.camera_id = "cam-2";
            vb.version = g.syncVersion();
            const auto r_same = identity::applyProfileChanges(g, vb, st, 8);
            CHECK(r_old.rejected && r_old.resync && r_cam.rejected && !r_cam.resync && !r_same.changed && !r_same.rejected,
                  "older version and empty camera are rejected; a no-change replay does not ask to save");
        }
        {   // merged_from 에 로컬 unknown 이 아닌 것(서버 프로필·파일 편집 Known)은 흡수하지 않음
            InMemoryProfileGallery k;
            identity::SyncApplyState ks;
            const auto u1 = k.addUnknown(vec(0), 1);
            k.upsertKnown("hand", "수동", vec(3));
            SyncBatch kb;
            kb.camera_id = "cam-1";
            kb.version = 1;
            kb.changes = {up("p-1", "1", {u1})};
            identity::applyProfileChanges(k, kb, ks, 8);
            kb.version = 2;
            kb.changes = {up("p-2", "2", {"p-1", "hand"}, vec(6))};
            const auto kr = identity::applyProfileChanges(k, kb, ks, 8);
            CHECK(k.has("p-1") && k.has("hand") && k.has("p-2") && kr.ignored_merged == 2 && kr.remaps.empty(),
                  "server and hand-edited profiles in merged_from are not absorbed");
        }
        {   // 삭제 뒤 저장 파일에 그 id 가 없다(파일에서도 생체 벡터가 사라짐)
            InMemoryProfileGallery d;
            identity::SyncApplyState ds;
            d.addUnknown(vec(2), 1);
            SyncBatch db;
            db.camera_id = "cam-1";
            db.version = 1;
            db.changes = {up("p-del", "삭제", {}, vec(5))};
            identity::applyProfileChanges(d, db, ds, 8);
            CHECK(identity::saveGallery(path("t15d.yaml"), d) && readAll(path("t15d.yaml")).find("p-del") != std::string::npos,
                  "p-del saved");
            db.version = 2;
            db.changes = {rm("p-del")};
            identity::applyProfileChanges(d, db, ds, 8);
            CHECK(identity::saveGallery(path("t15d.yaml"), d) && readAll(path("t15d.yaml")).find("p-del") == std::string::npos,
                  "after remove + save the file no longer has p-del");
        }

        // ---- R2: sub_embeddings (적용 B) / 다시 만들기 쌍 (Remove(p) → Upsert(p)) ----
        auto ups = [&up](std::string id, std::string name, std::vector<std::vector<float>> subs, std::vector<float> emb = {},
                         std::vector<std::string> merged = {}) {
            SyncChange c = up(std::move(id), std::move(name), std::move(merged), std::move(emb));
            c.upsert.sub_embeddings = std::move(subs);
            return c;
        };
        auto scaled = [](std::vector<float> v, float k) {
            for (auto& x : v) x *= k;
            return v;
        };
        auto mix = [](int i, int j) {   // 두 방향의 평균(단위 벡터)
            std::vector<float> v(8, 0.0f);
            v[static_cast<std::size_t>(i)] = v[static_cast<std::size_t>(j)] = 0.70710678f;
            return v;
        };
        auto prof = [](const InMemoryProfileGallery& gg, const std::string& id) -> const InMemoryProfileGallery::Profile* {
            for (const auto& p : gg.profiles()) if (p.id == id) return &p;
            return nullptr;
        };
        auto top = [](const InMemoryProfileGallery& gg, const std::vector<float>& v) {
            const auto rr = gg.rank(v, 1);
            return rr.empty() ? graph::ProfileMatch{} : rr[0];
        };
        {   // B: 쓸 수 있는 원소마다 하위 벡터 1개. 서버 하위 벡터는 observations 1 / last_matched 0, 오래된 후보가 앞
            InMemoryProfileGallery s;
            identity::SyncApplyState ss;
            const auto kid2 = s.addUnknown(vec(2), 1);
            SyncBatch sb;
            sb.camera_id = "cam-1";
            sb.version = 1;
            sb.changes = {ups("p-s", "셋", {vec(0), vec(1), vec(3)}, mix(0, 1))};
            const auto r1 = identity::applyProfileChanges(s, sb, ss, 8);
            const auto* ps = prof(s, "p-s");
            bool fresh_subs = ps != nullptr;
            if (ps) for (const auto& sub : ps->subs) fresh_subs = fresh_subs && sub.observations == 1 && sub.last_matched_ns == 0;
            CHECK(ps && ps->subs.size() == 3 && ps->known && ps->from_server && ps->label == "셋" && ps->observations == 3 &&
                      r1.created_from_subs == 1 && r1.created_from_embedding == 0 && r1.bad_vectors == 0 && r1.changed,
                  "B: 3 usable sub_embeddings -> 3 subs (subs %zu, from_subs %d, from_embedding %d)", ps ? ps->subs.size() : 0,
                  r1.created_from_subs, r1.created_from_embedding);
            CHECK(fresh_subs && ps && ps->subs.front().prototype[3] > 0.99f && ps->subs.back().prototype[0] > 0.99f,
                  "B: server subs start at observations 1 / last_matched 0, oldest candidate first in the gallery");
            CHECK(top(s, vec(1)).profile_id == "p-s" && top(s, vec(1)).score > 0.99f && top(s, mix(0, 1)).score < 0.8f &&
                      s.has(kid2),
                  "B: each candidate matches on its own sub; the mean embedding is not used (score %.3f)",
                  top(s, mix(0, 1)).score);
            // v2 파일 왕복
            InMemoryProfileGallery l2;
            CHECK(identity::saveGallery(path("t15s.yaml"), s) && readAll(path("t15s.yaml")).find("version: 2") != std::string::npos &&
                      identity::loadGallery(path("t15s.yaml"), l2).ok && prof(l2, "p-s") && prof(l2, "p-s")->subs.size() == 3 &&
                      prof(l2, "p-s")->from_server && top(l2, vec(3)).profile_id == "p-s" && top(l2, vec(3)).score > 0.99f,
                  "B: the 3-sub server profile saves as v2 and loads back");
            // A: 이미 있으면 이름만 — sub_embeddings·embedding 은 쓰지 않는다
            sb.version = 2;
            sb.changes = {ups("p-s", "셋2", {vec(6), vec(7)}, vec(6))};
            const auto r2 = identity::applyProfileChanges(s, sb, ss, 8);
            ps = prof(s, "p-s");
            CHECK(ps && ps->subs.size() == 3 && ps->label == "셋2" && top(s, vec(6)).score < 0.5f && r2.created_from_subs == 0 &&
                      r2.bad_vectors == 0,
                  "A: an existing profile takes the name only, field 5 is ignored (subs %zu)", ps ? ps->subs.size() : 0);
            // 다시 만들기 쌍: 로컬 관측이 쌓인 p-s 에서 vec(3) 후보를 뺀다 → Remove 뒤 B 로 새로
            s.observe("p-s", vec(3), 50);
            sb.version = 3;
            sb.changes = {rm("p-s"), ups("p-s", "셋2", {vec(0), vec(1)}, mix(0, 1))};
            const auto r3 = identity::applyProfileChanges(s, sb, ss, 8);
            ps = prof(s, "p-s");
            CHECK(ps && ps->subs.size() == 2 && ps->observations == 2 && r3.removed == std::vector<std::string>{"p-s"} &&
                      r3.created_from_subs == 1 && top(s, vec(3)).score < 0.5f && top(s, vec(0)).profile_id == "p-s" &&
                      s.syncVersion() == 3,
                  "rebuild pair: p-s rebuilt from 2 subs, the removed candidate no longer matches (subs %zu, removed %zu)",
                  ps ? ps->subs.size() : 0, r3.removed.size());
            // 같은 응답 다시(크래시 뒤 재수신) → 같은 결과
            const auto r4 = identity::applyProfileChanges(s, sb, ss, 8);
            ps = prof(s, "p-s");
            CHECK(ps && ps->subs.size() == 2 && ps->observations == 2 && ps->label == "셋2" && s.size() == 2 &&
                      r4.removed == std::vector<std::string>{"p-s"} && top(s, vec(1)).score > 0.99f,
                  "rebuild pair replayed -> the same profile again (subs %zu, size %zu)", ps ? ps->subs.size() : 0, s.size());
            // p 가 없는 엣지: Remove 는 무시, Upsert 는 B
            sb.version = 4;
            sb.changes = {rm("p-new"), ups("p-new", "새", {vec(5)}, vec(5))};
            const auto r5 = identity::applyProfileChanges(s, sb, ss, 8);
            CHECK(r5.removed.empty() && prof(s, "p-new") && prof(s, "p-new")->subs.size() == 1 && r5.created_from_subs == 1,
                  "rebuild pair on an edge without p: Remove is a no-op, Upsert creates it");
        }
        {   // 못 쓰는 원소만 버린다(차원, norm 경계 0.9/1.1 포함, NaN, 빈 값) / 전부 못 쓰면 embedding / 그것도 없으면 unmatched
            InMemoryProfileGallery v;
            identity::SyncApplyState vs;
            v.addUnknown(vec(2), 1);
            std::vector<float> nan = vec(4);
            nan[1] = std::nanf("");
            SyncBatch vb;
            vb.camera_id = "cam-1";
            vb.version = 1;
            vb.changes = {ups("p-v", "v", {vec(0), std::vector<float>(4, 0.5f), scaled(vec(1), 1.2f), nan, scaled(vec(1), 0.9f),
                                            scaled(vec(1), 1.1f), {}, scaled(vec(3), 0.95f), scaled(vec(5), 1.05f)})};
            const auto r1 = identity::applyProfileChanges(v, vb, vs, 8);
            const auto* pv = prof(v, "p-v");
            CHECK(pv && pv->subs.size() == 3 && r1.bad_vectors == 6 && r1.created_from_subs == 1 &&
                      top(v, vec(1)).score < 0.5f && top(v, vec(3)).score > 0.99f && top(v, vec(5)).score > 0.99f,
                  "only bad elements are dropped: 3 subs kept, 6 dropped (subs %zu, bad %d)", pv ? pv->subs.size() : 0,
                  r1.bad_vectors);
            CHECK(pv && pv->subs.size() == 3 && std::abs(pv->subs[1].prototype[3] - 1.0f) < 1e-5f &&
                      std::abs(pv->subs[1].sum[3] - 1.0f) < 1e-5f && std::abs(pv->subs[0].sum[5] - 1.0f) < 1e-5f,
                  "kept vectors with norm 0.95 / 1.05 are stored at unit length (sum %.6f, %.6f)",
                  pv ? pv->subs[1].sum[3] : 0.0f, pv ? pv->subs[0].sum[5] : 0.0f);
            // 크기가 남으면 첫 로컬 관측과의 가중이 0.95:1 이 된다 → 단위 길이면 정확히 1:1(두 방향의 한가운데)
            v.observe("p-v", mix(3, 4), 5);
            pv = prof(v, "p-v");
            CHECK(pv && pv->subs[1].observations == 2 && std::abs(pv->subs[1].sum[3] - 1.70710678f) < 1e-5f,
                  "the first local observation is weighted 1:1 with the server vector (sum[3] %.6f)",
                  pv ? pv->subs[1].sum[3] : 0.0f);
            vb.version = 2;
            vb.changes = {ups("p-e", "e", {std::vector<float>(4, 0.5f), std::vector<float>(8, 0.0f)}, vec(6)),
                          ups("p-n", "n", {scaled(vec(7), 2.0f)}, std::vector<float>(8, 0.5f)), ups("p-z", "z", {})};
            const auto r2 = identity::applyProfileChanges(v, vb, vs, 8);
            CHECK(prof(v, "p-e") && prof(v, "p-e")->subs.size() == 1 && top(v, vec(6)).profile_id == "p-e" &&
                      r2.created_from_embedding == 1 && r2.created_from_subs == 0,
                  "all sub_embeddings unusable -> embedding fallback, 1 sub");
            CHECK(!v.has("p-n") && !v.has("p-z") && r2.unmatched == 2 && r2.bad_vectors == 4,
                  "no usable server vector and no local unknown -> unmatched (%d), bad vectors counted (%d)", r2.unmatched,
                  r2.bad_vectors);
        }
        {   // max_subs(8) 넘으면 앞에서 8개. 넘친 원소는 못 쓰는 벡터로 세지 않는다. 빈 갤러리는 expected_dim
            InMemoryProfileGallery m;
            identity::SyncApplyState ms;
            SyncBatch mb;
            mb.camera_id = "cam-1";
            mb.version = 1;
            std::vector<std::vector<float>> nine = {mix(0, 1)};
            for (int i = 0; i < 8; ++i) nine.push_back(vec(i));
            mb.changes = {ups("p-9", "9", nine)};
            const auto r1 = identity::applyProfileChanges(m, mb, ms, 8);
            const auto* p9 = prof(m, "p-9");
            CHECK(p9 && p9->subs.size() == 8 && m.dim() == 8 && r1.bad_vectors == 0 && top(m, mix(0, 1)).score > 0.99f &&
                      top(m, vec(6)).score > 0.99f && top(m, vec(7)).score < 0.5f,
                  "9 sub_embeddings -> the first 8 are taken, the 9th is left out (subs %zu, 9th score %.3f)",
                  p9 ? p9->subs.size() : 0, top(m, vec(7)).score);
        }
        {   // B + 로컬 merged_from: 서버 벡터로 만든 뒤 로컬 unknown 을 흡수 — 관측 수·first_seen·last_seen 이 넘어온다
            InMemoryProfileGallery a;
            identity::SyncApplyState as;
            const auto u = a.addUnknown(vec(4), 10);
            a.observe(u, vec(4), 20);
            a.observe(u, vec(4), 30);
            SyncBatch ab;
            ab.camera_id = "cam-1";
            ab.version = 1;
            ab.changes = {ups("p-a", "a", {vec(0), vec(1)}, mix(0, 1), {u, "unknown-gone"})};
            const auto r1 = identity::applyProfileChanges(a, ab, as, 8);
            const auto* pa = prof(a, "p-a");
            CHECK(pa && !a.has(u) && pa->subs.size() == 3 && r1.created_from_subs == 1 && r1.ignored_merged == 1 &&
                      r1.remaps.size() == 1 && r1.remaps[0] == std::make_pair(u, std::string("p-a")),
                  "B with a local merged_from: 2 server subs + the absorbed local sub (subs %zu, remaps %zu)",
                  pa ? pa->subs.size() : 0, r1.remaps.size());
            CHECK(pa && pa->observations == 5 && pa->subs.back().observations == 3 && pa->subs.back().last_matched_ns == 30 &&
                      pa->first_seen_ns == 10 && pa->last_seen_ns == 30 && pa->known && pa->from_server,
                  "absorb carries the local observation count, first_seen and last_seen (obs %d, first %llu, last %llu)",
                  pa ? pa->observations : 0, static_cast<unsigned long long>(pa ? pa->first_seen_ns : 0),
                  static_cast<unsigned long long>(pa ? pa->last_seen_ns : 0));
            // A + 로컬 merged_from: 기존 프로필이 흡수(이름·관측 유지), 서버 벡터는 쓰지 않음
            const auto u2 = a.addUnknown(vec(6), 40);
            ab.version = 2;
            ab.changes = {ups("p-a", "a", {vec(7)}, vec(7), {u2})};
            const auto r2 = identity::applyProfileChanges(a, ab, as, 8);
            pa = prof(a, "p-a");
            CHECK(pa && pa->subs.size() == 4 && pa->observations == 6 && pa->first_seen_ns == 10 && pa->last_seen_ns == 40 &&
                      !a.has(u2) && r2.remaps.size() == 1 && top(a, vec(7)).score < 0.5f,
                  "A absorbs a later local merged_from and ignores the server vectors (subs %zu, obs %d)",
                  pa ? pa->subs.size() : 0, pa ? pa->observations : 0);
            // 상한: 서버 3개(최근 → 오래된 순) + 로컬 1개, max_subs 3 → 서버 사본 중 가장 오래된 후보가 빠지고 로컬은 남는다
            // (로컬도 매칭 기록 0·관측 1 인 동률일 때 — 재시작 직후의 unknown)
            InMemoryProfileGallery::Params cp;
            cp.max_subs = 3;
            InMemoryProfileGallery c(cp);
            identity::SyncApplyState cs;
            const auto lu = c.addUnknown(vec(4), 0);
            ab.version = 1;
            ab.changes = {ups("p-c", "c", {vec(0), vec(1), vec(2), vec(3)}, {}, {lu})};
            identity::applyProfileChanges(c, ab, cs, 8);
            const auto* pc = prof(c, "p-c");
            CHECK(pc && pc->subs.size() == 3 && top(c, vec(0)).score > 0.99f && top(c, vec(1)).score > 0.99f &&
                      top(c, vec(4)).score > 0.99f && top(c, vec(2)).score < 0.5f && top(c, vec(3)).score < 0.5f,
                  "over the cap: wire elements past max_subs are not taken, then the oldest server copy goes first and the "
                  "local sub stays (subs %zu)", pc ? pc->subs.size() : 0);
        }
        {   // 서버 사본 8개 + 로컬 2개 흡수(16 차원): trim 이 두 번 이어져도 오래된 서버 사본 둘만 빠지고 최근 6개·로컬 둘은 남는다
            auto u16 = [](int i) {
                std::vector<float> w(16, 0.0f);
                w[static_cast<std::size_t>(i)] = 1.0f;
                return w;
            };
            InMemoryProfileGallery t;
            identity::SyncApplyState ts;
            const auto l1 = t.addUnknown(u16(8), 0), l2 = t.addUnknown(u16(9), 0);   // 재시작 직후처럼 매칭 기록 0
            SyncBatch tb;
            tb.camera_id = "cam-1";
            tb.version = 1;
            std::vector<std::vector<float>> eight;
            for (int i = 0; i < 8; ++i) eight.push_back(u16(i));   // 0 = 가장 최근 후보
            tb.changes = {ups("p-t", "t", eight, {}, {l1, l2})};
            const auto r1 = identity::applyProfileChanges(t, tb, ts, 16);
            const auto* pt = prof(t, "p-t");
            bool newest = true;
            for (int i = 0; i < 6; ++i) newest = newest && top(t, u16(i)).score > 0.99f;
            CHECK(pt && pt->subs.size() == 8 && pt->observations == 8 && r1.remaps.size() == 2 && newest &&
                      top(t, u16(8)).score > 0.99f && top(t, u16(9)).score > 0.99f && top(t, u16(6)).score < 0.5f &&
                      top(t, u16(7)).score < 0.5f,
                  "8 server subs + 2 absorbed locals: the 2 oldest server copies go, the 6 newest and both locals stay "
                  "(subs %zu)", pt ? pt->subs.size() : 0);
            // 매칭 기록이 있는 로컬 sub(last_matched > 0)는 기록 없는 서버 사본·로컬보다 늦게 빠진다(위치·관측 수와 무관)
            InMemoryProfileGallery::Params cp;
            cp.max_subs = 3;
            InMemoryProfileGallery m(cp);
            identity::SyncApplyState ms;
            const auto seen = m.addUnknown(u16(8), 100), cold = m.addUnknown(u16(9), 0);
            tb.changes = {ups("p-m", "m", {u16(0), u16(1)}, {}, {seen, cold})};
            identity::applyProfileChanges(m, tb, ms, 16);
            CHECK(prof(m, "p-m") && prof(m, "p-m")->subs.size() == 3 && top(m, u16(0)).score > 0.99f &&
                      top(m, u16(8)).score > 0.99f && top(m, u16(9)).score > 0.99f && top(m, u16(1)).score < 0.5f,
                  "cap 3, 2 server subs + a matched and an unmatched local: the older server copy goes");
            const auto later = m.addUnknown(u16(10), 200);
            tb.version = 2;
            tb.changes = {ups("p-m", "m", {}, {}, {later})};
            identity::applyProfileChanges(m, tb, ms, 16);
            CHECK(prof(m, "p-m")->subs.size() == 3 && top(m, u16(0)).score < 0.5f && top(m, u16(8)).score > 0.99f &&
                      top(m, u16(9)).score > 0.99f && top(m, u16(10)).score > 0.99f,
                  "next absorb: the last server copy (no match record, in front) goes before the locals");
            const auto cold2 = m.addUnknown(u16(11), 0);
            tb.version = 3;
            tb.changes = {ups("p-m", "m", {}, {}, {cold2})};
            identity::applyProfileChanges(m, tb, ms, 16);
            CHECK(prof(m, "p-m")->subs.size() == 3 && top(m, u16(8)).score > 0.99f && top(m, u16(10)).score > 0.99f &&
                      top(m, u16(11)).score > 0.99f && top(m, u16(9)).score < 0.5f,
                  "next absorb: the local sub with last_matched 100 outlives an unmatched local that sits behind it");
        }
        {   // graph_ops 는 적용 순서 그대로: Upsert(p ← u) 뒤 Remove(p) = remap, forget / 쌍 Remove(p) 뒤 Upsert(p ← u) = forget, remap
            InMemoryProfileGallery o;
            identity::SyncApplyState os;
            const auto u1 = o.addUnknown(vec(0), 1);
            SyncBatch ob;
            ob.camera_id = "cam-1";
            ob.version = 1;
            ob.changes = {up("p-o", "o", {u1}), rm("p-o"), rm("p-none")};
            const auto r1 = identity::applyProfileChanges(o, ob, os, 8);
            CHECK(r1.graph_ops.size() == 2 && !r1.graph_ops[0].forget && r1.graph_ops[0].id == u1 &&
                      r1.graph_ops[0].to == "p-o" && r1.graph_ops[1].forget && r1.graph_ops[1].id == "p-o" && !o.has("p-o") &&
                      r1.remaps.size() == 1 && r1.removed.size() == 1,
                  "graph ops: upsert then remove = remap, forget (%zu ops)", r1.graph_ops.size());
            const auto u2 = o.addUnknown(vec(1), 2), u3 = o.addUnknown(vec(2), 3);
            ob.version = 2;
            ob.changes = {ups("p-q", "q", {vec(5)})};
            identity::applyProfileChanges(o, ob, os, 8);
            ob.version = 3;
            ob.changes = {rm("p-q"), ups("p-q", "q", {vec(5)}, vec(5), {u2, u3})};
            const auto r2 = identity::applyProfileChanges(o, ob, os, 8);
            CHECK(r2.graph_ops.size() == 3 && r2.graph_ops[0].forget && r2.graph_ops[0].id == "p-q" &&
                      !r2.graph_ops[1].forget && r2.graph_ops[1].id == u2 && r2.graph_ops[1].to == "p-q" &&
                      !r2.graph_ops[2].forget && r2.graph_ops[2].id == u3 && o.has("p-q"),
                  "graph ops: rebuild pair = forget(p) first, then the remaps of its absorbed unknowns (%zu ops)",
                  r2.graph_ops.size());
        }
        {   // reset·since=0 응답 안의 다시 만들기 쌍: p 는 새로 만들어지고 sweep 대상이 아니다. 안 온 서버 프로필만 지운다
            InMemoryProfileGallery x;
            identity::SyncApplyState xs;
            SyncBatch xb;
            xb.camera_id = "cam-1";
            xb.version = 5;
            xb.changes = {ups("p-r", "r", {vec(0), vec(1), vec(2)}), ups("p-keep", "k", {vec(4)}), ups("p-gone", "g", {vec(5)})};
            identity::applyProfileChanges(x, xb, xs, 8);
            x.observe("p-keep", vec(4), 9);
            xb.reset = true;
            xb.has_more = true;
            xb.version = 6;
            xb.changes = {rm("p-r"), ups("p-r", "r", {vec(0), vec(1)}, mix(0, 1))};
            const auto p1 = identity::applyProfileChanges(x, xb, xs, 8);
            CHECK(prof(x, "p-r") && prof(x, "p-r")->subs.size() == 2 && p1.removed == std::vector<std::string>{"p-r"} &&
                      x.has("p-gone") && x.syncVersion() == 5,
                  "reset page 1 with a rebuild pair: p-r rebuilt, nothing swept yet, version not stored yet");
            xb.reset = false;
            xb.has_more = false;
            xb.version = 7;
            xb.changes = {ups("p-keep", "k2", {vec(6)}, vec(6))};
            const auto p2 = identity::applyProfileChanges(x, xb, xs, 8);
            const auto* pk = prof(x, "p-keep");
            CHECK(prof(x, "p-r") && prof(x, "p-r")->subs.size() == 2 && p2.removed == std::vector<std::string>{"p-gone"} &&
                      pk && pk->label == "k2" && pk->observations == 2 && top(x, vec(6)).score < 0.5f && x.syncVersion() == 7,
                  "last page: the rebuilt p-r survives the sweep, p-keep takes the name only (A), only p-gone is removed");
            // 한 페이지짜리 since=0 응답(agent 가 reset 으로 표시)도 같다
            xb.reset = true;
            xb.version = 8;
            xb.changes = {rm("p-r"), ups("p-r", "r", {vec(1)}, vec(1))};
            const auto p3 = identity::applyProfileChanges(x, xb, xs, 8);
            CHECK(prof(x, "p-r") && prof(x, "p-r")->subs.size() == 1 && !x.has("p-keep") && x.syncVersion() == 8 &&
                      p3.removed.size() == 2 && p3.removed.front() == "p-r" && p3.removed.back() == "p-keep",
                  "single-page reset with a rebuild pair: p-r rebuilt and kept, p-keep (not re-sent) swept (removed %zu)",
                  p3.removed.size());
        }

        // 동기화 전 갤러리 파일에는 sync 키가 없다(기존 파일 그대로)
        InMemoryProfileGallery fresh;
        fresh.addUnknown(vec(3), 1);
        CHECK(identity::saveGallery(path("t15f.yaml"), fresh) &&
                  readAll(path("t15f.yaml")).find("sync_version") == std::string::npos &&
                  readAll(path("t15f.yaml")).find("origin") == std::string::npos,
              "a never-synced gallery file has no sync keys");
    }

    // ---- [16] 다시 만들기: 프로필마다 적용한 rebuild_version 을 기억한다 (proto 8fd06d1, 사용자 결정 S2) ----
    void t16_rebuildVersion() {
        std::printf("[16] rebuild_version (rebuild once per new value, rule A when equal, pair Remove ignored, file)\n");
        using identity::SyncBatch;
        using identity::SyncChange;
        auto ups = [](std::string id, std::string name, std::int64_t rv, std::vector<std::vector<float>> subs,
                      std::vector<float> emb = {}, std::vector<std::string> merged = {}) {
            SyncChange c;
            c.upsert.profile_id = std::move(id);
            c.upsert.display_name = std::move(name);
            c.upsert.rebuild_version = rv;
            c.upsert.sub_embeddings = std::move(subs);
            c.upsert.embedding = std::move(emb);
            c.upsert.merged_from = std::move(merged);
            return c;
        };
        auto rm = [](std::string id, std::int64_t rv = 0) {   // rv > 0 = 다시 만들기 쌍의 Remove
            SyncChange c;
            c.remove = true;
            c.upsert.profile_id = std::move(id);
            c.upsert.rebuild_version = rv;
            return c;
        };
        auto mix = [](int i, int j) {
            std::vector<float> v(8, 0.0f);
            v[static_cast<std::size_t>(i)] = v[static_cast<std::size_t>(j)] = 0.70710678f;
            return v;
        };
        auto prof = [](const InMemoryProfileGallery& gg, const std::string& id) -> const InMemoryProfileGallery::Profile* {
            for (const auto& p : gg.profiles()) if (p.id == id) return &p;
            return nullptr;
        };
        auto score = [](const InMemoryProfileGallery& gg, const std::vector<float>& v) {
            const auto rr = gg.rank(v, 1);
            return rr.empty() ? -1.0f : rr[0].score;
        };
        auto rvOf = [&prof](const InMemoryProfileGallery& gg, const std::string& id) {
            const auto* p = prof(gg, id);
            return p ? static_cast<long long>(p->rebuild_version) : -1LL;
        };
        auto batch = [](std::int64_t version, std::vector<SyncChange> changes, bool reset = false, bool more = false) {
            SyncBatch b;
            b.camera_id = "cam-1";
            b.version = version;
            b.changes = std::move(changes);
            b.reset = reset;
            b.has_more = more;
            return b;
        };

        InMemoryProfileGallery g;
        identity::SyncApplyState st;
        g.addUnknown(vec(2), 1);
        // 등록(다시 만든 적 없음 = 0) + 엣지가 관측을 쌓음
        identity::applyProfileChanges(g, batch(1, {ups("p", "아빠", 0, {vec(0), vec(1), vec(3)}, mix(0, 1))}), st, 8);
        g.observe("p", vec(3), 10);
        g.observe("p", vec(3), 11);
        CHECK(prof(g, "p") && prof(g, "p")->subs.size() == 3 && prof(g, "p")->observations == 5 && rvOf(g, "p") == 0,
              "registered: 3 subs, 5 observations, applied rebuild_version 0");
        CHECK(identity::saveGallery(path("t16pre.yaml"), g) &&
                  readAll(path("t16pre.yaml")).find("rebuild_version") == std::string::npos,
              "a profile that was never rebuilt writes no rebuild_version key");

        // 첫 후보 빼기(0 → 10): 쌍의 Remove 는 무시, Upsert 의 값이 달라 다시 만든다
        const auto detach1 = batch(2, {rm("p", 10), ups("p", "아빠", 10, {vec(0), vec(1)}, mix(0, 1))});
        const auto r1 = identity::applyProfileChanges(g, detach1, st, 8);
        CHECK(r1.pair_removes_ignored == 1 && r1.rebuilt == 1 && r1.removed.empty() && r1.created_from_subs == 1 &&
                  r1.changed && r1.graph_ops.size() == 1 && r1.graph_ops[0].forget && r1.graph_ops[0].id == "p",
              "first detach: pair Remove ignored, rebuilt once, graph gets forget(p) (rebuilt %d, ops %zu)", r1.rebuilt,
              r1.graph_ops.size());
        CHECK(prof(g, "p") && prof(g, "p")->subs.size() == 2 && prof(g, "p")->observations == 2 && rvOf(g, "p") == 10 &&
                  score(g, vec(3)) < 0.5f && prof(g, "p")->known && prof(g, "p")->from_server && g.syncVersion() == 2,
              "first detach: 2 server subs, local accumulation dropped, removed candidate no longer matches, stored 10 (%lld)",
              rvOf(g, "p"));

        // 같은 값으로 다시(재수신·resync·reset): A — 쌓은 관측을 잃지 않는다
        g.observe("p", vec(0), 20);
        g.observe("p", vec(0), 21);
        const auto r2 = identity::applyProfileChanges(g, detach1, st, 8);
        CHECK(r2.rebuilt == 0 && r2.pair_removes_ignored == 1 && r2.graph_ops.empty() && r2.bad_vectors == 0 &&
                  prof(g, "p")->observations == 4 && rvOf(g, "p") == 10,
              "same value replayed: rule A, observations kept (%d)", prof(g, "p")->observations);
        const auto r3 = identity::applyProfileChanges(
            g, batch(3, {rm("p", 10), ups("p", "아버지", 10, {vec(0), vec(1)}, mix(0, 1))}, true), st, 8);
        CHECK(r3.rebuilt == 0 && r3.removed.empty() && r3.graph_ops.empty() && prof(g, "p") &&
                  prof(g, "p")->observations == 4 && prof(g, "p")->label == "아버지" && rvOf(g, "p") == 10 &&
                  g.syncVersion() == 3,
              "since=0 / reset with the same value: name only, p survives the sweep, observations kept (%d)",
              prof(g, "p") ? prof(g, "p")->observations : -1);

        // 두 번째 후보 빼기(10 → 20, 쌍 없이 Upsert 만 와도 된다)
        const auto r4 = identity::applyProfileChanges(g, batch(4, {ups("p", "아버지", 20, {vec(0)}, vec(0))}), st, 8);
        CHECK(r4.rebuilt == 1 && prof(g, "p")->subs.size() == 1 && prof(g, "p")->observations == 1 && rvOf(g, "p") == 20 &&
                  score(g, vec(1)) < 0.5f,
              "second detach: rebuilt again from the Upsert alone, stored 20 (%lld)", rvOf(g, "p"));

        // 서버 DB 복원: 값이 작아져도 '다르다' → 서버 벡터로 한 번 다시 만든다
        g.observe("p", vec(0), 30);
        const auto r5 = identity::applyProfileChanges(g, batch(5, {ups("p", "아버지", 10, {vec(0), vec(1)}, mix(0, 1))}), st, 8);
        CHECK(r5.rebuilt == 1 && prof(g, "p")->subs.size() == 2 && prof(g, "p")->observations == 2 && rvOf(g, "p") == 10,
              "server restore (20 -> 10): different value rebuilds, stored 10 (%lld)", rvOf(g, "p"));

        // 쓸 수 있는 서버 벡터가 없음: 다시 만들지 않는다. A 로 적용하고 저장값도 그대로 → 다음 Upsert 가 다시 시도
        g.observe("p", vec(1), 40);
        const auto r6 = identity::applyProfileChanges(
            g, batch(6, {ups("p", "아빠", 30, {std::vector<float>(4, 0.5f)}, std::vector<float>(8, 0.0f))}), st, 8);
        CHECK(r6.rebuilt == 0 && r6.rebuild_skipped == 1 && r6.bad_vectors == 2 && r6.graph_ops.empty() &&
                  prof(g, "p")->subs.size() == 2 && prof(g, "p")->observations == 3 && prof(g, "p")->label == "아빠" &&
                  rvOf(g, "p") == 10,
              "no usable server vector: not rebuilt, rule A (name), stored value kept at 10 (%lld, skipped %d)", rvOf(g, "p"),
              r6.rebuild_skipped);
        const auto r7 = identity::applyProfileChanges(g, batch(7, {ups("p", "아빠", 30, {vec(1)}, vec(1))}), st, 8);
        CHECK(r7.rebuilt == 1 && prof(g, "p")->subs.size() == 1 && rvOf(g, "p") == 30,
              "the next Upsert with a usable vector applies the pending rebuild (stored %lld)", rvOf(g, "p"));

        // 다시 만들기 + 로컬 merged_from: forget(p) 다음 remap(u → p) (S1 의 순서 경로)
        const auto u = g.addUnknown(vec(4), 50);
        const auto r8 = identity::applyProfileChanges(
            g, batch(8, {rm("p", 40), ups("p", "아빠", 40, {vec(1)}, vec(1), {u})}), st, 8);
        CHECK(r8.rebuilt == 1 && r8.graph_ops.size() == 2 && r8.graph_ops[0].forget && r8.graph_ops[0].id == "p" &&
                  !r8.graph_ops[1].forget && r8.graph_ops[1].id == u && r8.graph_ops[1].to == "p" && r8.removed.empty() &&
                  r8.remaps.size() == 1 && prof(g, "p")->subs.size() == 2 && !g.has(u) && rvOf(g, "p") == 40,
              "rebuild that absorbs a local unknown: forget(p) then remap(u -> p) (%zu ops)", r8.graph_ops.size());

        // 저장 → 로드: 값이 프로필과 함께 왕복
        InMemoryProfileGallery l;
        CHECK(identity::saveGallery(path("t16.yaml"), g) &&
                  readAll(path("t16.yaml")).find("rebuild_version: \"40\"") != std::string::npos &&
                  identity::loadGallery(path("t16.yaml"), l).ok && rvOf(l, "p") == 40 && l.syncVersion() == 8,
              "the applied value is saved in the gallery file with the profile and loads back (%lld)", rvOf(l, "p"));

        // 쌍의 Remove 만 와도 무시(지우지 않는다)
        const auto r9 = identity::applyProfileChanges(g, batch(9, {rm("p", 40)}), st, 8);
        CHECK(g.has("p") && r9.pair_removes_ignored == 1 && r9.removed.empty() && r9.graph_ops.empty() && rvOf(g, "p") == 40,
              "a Remove with rebuild_version > 0 is always ignored");
        // 진짜 삭제(0): 프로필과 저장값이 함께 사라진다. 다시 등록되면 B 로 만들고 그때 값을 저장한다
        const auto r10 = identity::applyProfileChanges(g, batch(10, {rm("p")}), st, 8);
        CHECK(!g.has("p") && r10.removed == std::vector<std::string>{"p"} && identity::saveGallery(path("t16d.yaml"), g) &&
                  readAll(path("t16d.yaml")).find("rebuild_version") == std::string::npos,
              "tombstone (0) deletes the profile and its stored value (not in the file either)");
        const auto r11 = identity::applyProfileChanges(g, batch(11, {ups("p", "아빠", 40, {vec(0)}, vec(0))}), st, 8);
        CHECK(r11.rebuilt == 0 && r11.created_from_subs == 1 && rvOf(g, "p") == 40,
              "absent p: rule B creates it and stores the Upsert's value (%lld), not counted as a rebuild", rvOf(g, "p"));

        // p 없음 + 만들 수 없음(unmatched) → 값을 저장하지 않는다. 로컬 unknown 채택으로 만들어지면 저장한다
        const auto lu = g.addUnknown(vec(6), 60);
        const auto r12 = identity::applyProfileChanges(
            g, batch(12, {ups("q", "q", 7, {}), ups("a", "a", 9, {}, {}, {lu})}), st, 8);
        CHECK(r12.unmatched == 1 && !g.has("q") && rvOf(g, "a") == 9 && !g.has(lu) && r12.rebuilt == 0,
              "unmatched Upsert stores nothing; a profile adopted from a local unknown stores the value (%lld)", rvOf(g, "a"));
        const auto r13 = identity::applyProfileChanges(g, batch(13, {ups("q", "q", 7, {vec(5)})}), st, 8);
        CHECK(r13.created_from_subs == 1 && r13.rebuilt == 0 && rvOf(g, "q") == 7, "q created later: value stored then");

        // 여러 페이지 reset 안의 다시 만들기: 새로 만든 p 는 sweep 대상이 아니고, 안 온 서버 프로필만 지운다
        const auto r14 = identity::applyProfileChanges(g, batch(14, {ups("p", "아빠", 50, {vec(1)}, vec(1))}, true, true), st, 8);
        const auto mid_version = g.syncVersion();   // reset 이 끝나기 전에는 응답 version 을 저장하지 않는다
        const auto r15 = identity::applyProfileChanges(g, batch(15, {ups("a", "a", 9, {})}), st, 8);
        CHECK(r14.rebuilt == 1 && mid_version == 13 && rvOf(g, "p") == 50 && r15.removed == std::vector<std::string>{"q"} &&
                  g.has("p") && g.has("a") && g.syncVersion() == 15 && score(g, vec(1)) > 0.99f,
              "rebuild inside a multi-page reset: p rebuilt and kept, only the profile that was not re-sent is swept");

        // reset 의 마지막 페이지에 쌍의 Remove 만 오고 Upsert 가 없어도 p 는 "목록에 있는 것" → sweep 이 지우지 않는다
        {
            const auto lone = identity::applyProfileChanges(g, batch(16, {rm("p", 50), ups("a", "a", 9, {})}, true), st, 8);
            CHECK(g.has("p") && rvOf(g, "p") == 50 && lone.pair_removes_ignored == 1 && lone.removed.empty() &&
                      lone.graph_ops.empty() && g.syncVersion() == 16,
                  "reset with a lone pair Remove(p, rv > 0): ignored, and p is not swept (removed %zu)", lone.removed.size());
        }
        // reset 도중 저장 → 크래시: 파일에는 옛 응답 version + 다시 만든 p 와 새 값이 함께 있다 → reset 을 다시 받으면 값이
        // 같으므로 A(다시 만들지 않고 그 사이 쌓은 관측을 지킨다)
        {
            InMemoryProfileGallery m;
            identity::SyncApplyState ms;
            identity::applyProfileChanges(m, batch(3, {ups("p", "아빠", 0, {vec(0), vec(1), vec(3)}, mix(0, 1))}), ms, 8);
            const auto page1 = batch(9, {rm("p", 60), ups("p", "아빠", 60, {vec(0), vec(1)}, mix(0, 1))}, true, true);
            const auto m1 = identity::applyProfileChanges(m, page1, ms, 8);
            m.observe("p", vec(0), 70);
            m.observe("p", vec(0), 71);
            CHECK(m1.rebuilt == 1 && m.syncVersion() == 3 && rvOf(m, "p") == 60 && identity::saveGallery(path("t16mid.yaml"), m),
                  "mid-reset: p rebuilt and saved before the response version (version still %lld)",
                  static_cast<long long>(m.syncVersion()));
            InMemoryProfileGallery n;
            identity::SyncApplyState ns;
            const auto lr = identity::loadGallery(path("t16mid.yaml"), n);
            CHECK(lr.ok && n.syncVersion() == 3 && rvOf(n, "p") == 60 && prof(n, "p") && prof(n, "p")->observations == 4,
                  "mid-reset file: old response version 3 with the new rebuild_version 60 and the rebuilt vectors");
            const auto n1 = identity::applyProfileChanges(n, page1, ns, 8);
            const auto n2 = identity::applyProfileChanges(n, batch(10, {}), ns, 8);
            CHECK(n1.rebuilt == 0 && n1.graph_ops.empty() && n2.removed.empty() && prof(n, "p") &&
                      prof(n, "p")->subs.size() == 2 && prof(n, "p")->observations == 4 && rvOf(n, "p") == 60 &&
                      n.syncVersion() == 10,
                  "the reset received again applies rule A: not rebuilt, observations kept (%d), version stored at the end",
                  prof(n, "p") ? prof(n, "p")->observations : -1);
        }
        // 음수 rebuild_version: Remove 는 삭제로 적용(삭제를 놓치지 않는 쪽), 갤러리 파일의 음수는 0 으로 읽는다
        {
            InMemoryProfileGallery x;
            identity::SyncApplyState xs;
            identity::applyProfileChanges(x, batch(1, {ups("p", "아빠", 5, {vec(0)}, vec(0))}), xs, 8);
            const auto x1 = identity::applyProfileChanges(x, batch(2, {rm("p", -3)}), xs, 8);
            CHECK(!x.has("p") && x1.removed == std::vector<std::string>{"p"} && x1.pair_removes_ignored == 0,
                  "a Remove with a negative rebuild_version is applied as a delete");
            writeRaw(path("t16neg.yaml"),
                     "%YAML:1.0\n---\nformat: spatialcam-gallery\nversion: 1\ndim: 8\nnext_unknown: 0\nprofiles:\n"
                     "   - { id: p-neg, known: 1, label: n, origin: server, rebuild_version: \"-5\", observations: 1, "
                     "sum: [ 1., 0., 0., 0., 0., 0., 0., 0. ] }\n");
            InMemoryProfileGallery y;
            CHECK(identity::loadGallery(path("t16neg.yaml"), y).ok && rvOf(y, "p-neg") == 0,
                  "a negative rebuild_version in the gallery file loads as 0 (%lld)", rvOf(y, "p-neg"));
            // 파일 편집 Known 이 서버 id 와 같고 rebuild_version 이 다름 → 서버 벡터로 바뀌고 서버 출처가 된다(warn)
            x.upsertKnown("hand", "수동", vec(6));
            const auto x2 = identity::applyProfileChanges(x, batch(3, {ups("hand", "서버", 4, {vec(1)}, vec(1))}), xs, 8);
            CHECK(x2.rebuilt == 1 && x2.created_from_subs == 1 && prof(x, "hand") && prof(x, "hand")->from_server &&
                      prof(x, "hand")->label == "서버" && rvOf(x, "hand") == 4 && score(x, vec(6)) < 0.5f,
                  "a hand-edited known with the server's id is rebuilt from the server vectors (also counted in created_*)");
        }
        // 크래시 뒤 재적용: 파일은 다시 만들기 전 상태(벡터·값·version 이 함께 옛값) → 같은 응답을 다시 받아 다시 만든다
        {
            InMemoryProfileGallery c;
            identity::SyncApplyState cs;
            const auto lr = identity::loadGallery(path("t16pre.yaml"), c);
            CHECK(lr.ok && c.syncVersion() == 1 && rvOf(c, "p") == 0 && prof(c, "p") && prof(c, "p")->subs.size() == 3,
                  "crash: the file is the state before the rebuild (version 1, value 0, 3 subs)");
            const auto cr = identity::applyProfileChanges(c, detach1, cs, 8);
            CHECK(cr.rebuilt == 1 && prof(c, "p")->subs.size() == 2 && rvOf(c, "p") == 10 && c.syncVersion() == 2 &&
                      score(c, vec(3)) < 0.5f,
                  "crash: the response is received again and the rebuild is applied again (stored %lld)", rvOf(c, "p"));
        }
        // 값이 없는 옛 갤러리 파일(서버 프로필 포함): 0 으로 읽는다 → 0 인 Upsert 는 A, 다른 값이면 한 번 다시 만든다
        {
            writeRaw(path("t16old.yaml"),
                     "%YAML:1.0\n---\nformat: spatialcam-gallery\nversion: 1\ndim: 8\nnext_unknown: 0\nsync_version: \"4\"\n"
                     "sync_camera: cam-1\nprofiles:\n"
                     "   - { id: p-old, known: 1, label: old, origin: server, observations: 6, sum: [ 0., 0., 0., 3., 0., 0., 0., 0. ] }\n");
            InMemoryProfileGallery o;
            identity::SyncApplyState os;
            const auto lr = identity::loadGallery(path("t16old.yaml"), o);
            CHECK(lr.ok && rvOf(o, "p-old") == 0 && prof(o, "p-old") && prof(o, "p-old")->from_server && o.syncVersion() == 4,
                  "old gallery file without the value loads as 0 (%s)", lr.error.c_str());
            const auto o1 = identity::applyProfileChanges(o, batch(5, {ups("p-old", "old", 0, {vec(0)}, vec(0))}), os, 8);
            CHECK(o1.rebuilt == 0 && prof(o, "p-old")->observations == 6 && score(o, vec(3)) > 0.99f,
                  "old file + rebuild_version 0: rule A, accumulated vector kept");
            const auto o2 = identity::applyProfileChanges(o, batch(6, {ups("p-old", "old", 5, {vec(0)}, vec(0))}), os, 8);
            CHECK(o2.rebuilt == 1 && rvOf(o, "p-old") == 5 && score(o, vec(3)) < 0.5f && score(o, vec(0)) > 0.99f,
                  "old file + a rebuild the edge has not applied: rebuilt once (stored %lld)", rvOf(o, "p-old"));
        }
    }

}  // namespace

int main(int argc, char** argv) {
    spdlog::set_level(spdlog::level::err);   // 갤러리 warn 로그 숨김 (테스트 출력만)
    std::string base = argc > 1 ? argv[1] : "/tmp";
    std::string tmpl = base + "/identity_check.XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    if (!::mkdtemp(buf.data())) {
        std::perror("mkdtemp");
        return 2;
    }
    g_dir = buf.data();
    std::printf("work dir: %s\n", g_dir.c_str());

    t1_format();
    t2_galleryDefault();
    t3_uniqueness();
    t4_collision();
    t5_processes();
    t6_mixedRoundTrip();
    t7_oldFile();
    t8_evict();
    t9_durable();
    t10_seqKeys();
    t10b_staySpoolWarn();
    t11_generatorFailures();
    t12_filePipeline();
    t13_touchAndDefaults();
    t14_multiPrototype();
    t15_syncApply();
    t16_rebuildVersion();

    std::printf("\nidentity_check: %d passed, %d failed\n", g_pass, g_fail);
    // 성공이면 작업 폴더 정리 (실패면 남겨 조사). 셸 없이 지운다 — system() 반환값 무시 경고·경로 따옴표 문제 없음.
    if (g_fail == 0) {
        std::error_code ec;
        std::filesystem::remove_all(g_dir, ec);
        if (ec) std::printf("note: could not remove %s (%s)\n", g_dir.c_str(), ec.message().c_str());
    }
    return g_fail == 0 ? 0 : 1;
}
