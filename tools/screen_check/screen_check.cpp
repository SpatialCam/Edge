// 화면 속 주체 억제(GRAPH_SCREEN_SUPPRESS, Params::screen_suppress) 자가 검증.
//
// 합성 Detection(tv + 사람)을 SpatioTemporalGraph 에 직접 넣는다 — 카메라·모델·CUDA·서버 불필요.
// Re-ID 는 가짜 추출기(박스 x / 100 → one-hot)·가짜 갤러리(scene_check 와 같은 방식). 10 fps.
//
//   ./screen_check          # 모든 검사 통과해야 exit 0
//   ./screen_check --dump   # 스위치 끔으로 시나리오를 돌려 이벤트·debug 로그를 찍는다(동결본 빌드와 diff 용)
//
// 동결본 비교: 같은 파일을 -DSCREEN_BASELINE 으로 동결본(626fccb) 소스에 대고 빌드해 --dump 출력을 diff 한다
// (끔 = 이벤트·순서·시각·로그·가구 위치 계측이 동결본과 같아야 한다). 스위치는 기본 켬이라 --dump 는 끔을 명시한다.
// BASELINE 빌드는 새 필드를 건드리지 않는다.
//
// 검사 항목 (스위치 켬, 기본 enter 0.5 s / release 2 s / 넓이 제한 없음):
//   A) tv 안의 작은 사람이 8 s 서 있다 사라짐 → 이벤트 0 (끔: STARTED · UnknownDetected · ENDED)
//   B) tv 와 겹치지만 안에 들지 않는 실제 사람 → STARTED · UnknownDetected 그대로, 화면 속 사람은 동반에서 빠짐
//   C) 화면 속에서 걸어 나와 다른 자리에 앉음 → 옛 자리 STARTED 없음, Transit · 새 자리 STARTED 는 끔과 같은 프레임,
//      UnknownDetected 는 풀린 뒤
//   C2) 같은 자리에서 박스가 커져 화면 판정이 끝남(클로즈업) → 미룬 STARTED 가 풀리는 프레임에 같은 구간으로 나감
//   D) STARTED 뒤에 tv 가 나타나 화면 속이 됨 → episode 는 그대로 닫힌다(소멸 ENDED / 관측 단절 ENDED), 끔과 같음
//   E) tv 안에서 넘어짐 → Fall 은 끔과 같은 프레임·시각으로 나감(정체성은 미해석 — Re-ID 를 건너뛰므로)
//   F) tv(오른쪽 변에 닿음) 안에서 오른쪽 끝으로 걸어가 사라짐 → ExitedFrame 없음 (끔: ExitedFrame)
//   G) 시작 직후 tv 와 화면 속 사람이 함께 나타남(기본 Re-ID 정책) → UnknownDetected 없음
//   H) 평활: 들어간 뒤 한 프레임 튐은 풀지 않음, 들어가기 전의 튐은 처음부터 다시 셈 / enter·release 0 = 판정 그대로
//   I) 잘못 인정된 tv(2.5 s 보이고 사라짐, 겹친 주체 때문에 캐시에 남음) 안의 실제 사람이 60 s 서 있다 넘어짐
//      → Fall 은 끔과 같은 프레임·시각·내용(정체성 제외)
//   J) tv 가장자리에서 화면 / 화면 아님이 섞임 (박스 6 px 이동 — 한 트랙): 1 화면 / 4 아님 → 들어가지 않음,
//      들어간 뒤 1 화면 / 2 아님 → 정해진 프레임에 풀림, 3 화면 / 1 아님 → 계속 화면 속
//   K) 미관측 공백을 사이에 둔 화면 판정: 관측 두 번(0.5 s 간격)으로는 안 들어감, 공백 뒤에는 관측 시간으로 셈
//   L) 반려동물(개)도 화면 속 주체 (place 의 주체 클래스와 같음)
//   M) 가림 이어받기(A): 화면 속 새 트랙은 가려져 사라진 사람의 episode 를 이어받지 않음 (끔: 이어받음)
//   N) 화면 클로즈업(tv 의 50–95 %, 들어간 뒤 잠깐 tv 안 0.83) → 억제. 넓이 0.5 = 예전 판정(억제 안 됨 = 끔과 같음)
//   O) tv 앞에 선 실제 사람(tv 보다 키가 커서 90 % 안에 들지 않음) → 억제되지 않음 (끔과 같음)
//   P) 큰 tv 안에 90 % 이상 들어간 tv 절반보다 큰 실제 사람 → 억제됨(감수하는 대가), Fall 은 끔과 같이 나감
//   Q) Params 기본 = 켬(모든 시나리오에서 명시적 켬과 같음), 명시적 끔은 화면 줄 없음, 가구 위치 계측은 스위치와 무관
#include "graph/spatio_temporal_graph.hpp"

#include <spdlog/sinks/ostream_sink.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace edge;
using graph::Event;
using graph::EventType;
using Params = graph::SpatioTemporalGraph::Params;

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

    constexpr int kW = 1280, kH = 720;
    constexpr std::uint64_t kStep = 100'000'000ULL;   // 10 fps
    constexpr int kPerson = 0, kDog = 16, kTv = 62;

    std::uint64_t tsOf(int frame) { return static_cast<std::uint64_t>(frame + 1) * kStep; }
    int frameOf(std::uint64_t ts) { return static_cast<int>(ts / kStep) - 1; }

    inference::Detection det(const cv::Rect& r, int cls = kPerson) {
        inference::Detection d{};
        d.box = r;
        d.confidence = 0.9f;
        d.class_id = cls;
        return d;
    }

    // ---- 가짜 Re-ID: 박스 x / 100 → 16-d one-hot (scene_check 와 같음) ----
    struct FakeExtractor : graph::IReIdExtractor {
        std::optional<inference::ReIdEmbedding> extract(const cv::Mat&, const cv::Rect& box) override {
            inference::ReIdEmbedding e;
            e.values.assign(16, 0.0f);
            e.values[std::min(15, std::max(0, box.x / 100))] = 1.0f;
            e.raw_norm = 1.0f;
            return e;
        }
    };
    int bucket(const std::vector<float>& v) {
        for (std::size_t i = 0; i < v.size(); ++i) if (v[i] > 0.5f) return static_cast<int>(i);
        return -1;
    }
    struct FakeGallery : graph::IProfileGallery {
        std::map<int, graph::ProfileMatch> by_bucket;
        int next_unknown = 1;
        std::vector<graph::ProfileMatch> rank(const std::vector<float>& v, std::size_t) const override {
            auto it = by_bucket.find(bucket(v));
            if (it == by_bucket.end()) return {};
            return {it->second};
        }
        std::string addUnknown(const std::vector<float>& v, std::uint64_t) override {
            const std::string id = "unknown-" + std::to_string(next_unknown++);
            by_bucket[bucket(v)] = graph::ProfileMatch{id, 1.0f, false};
            return id;
        }
        bool observe(const std::string&, const std::vector<float>&, std::uint64_t) override { return true; }
        std::size_t size() const override { return by_bucket.size(); }
    };

    // 운영 기본값에 가깝게 (loiter 3 s, settle 1 s, min_seen 1.5 s, merge 10 s, tracker 유지 2 s, 가림 이어받기 0.3).
    // Re-ID 는 표본 1장·간격 0.5 s·warm-up 1.5 s (G 만 기본 정책).
    Params baseParams() {
        Params p;
        p.reid.min_hits = 1;
        p.reid.samples = 1;
        p.reid.skip_border = false;
        return p;
    }

    // 시나리오 = 프레임 수 + 프레임별 검출
    struct Scenario {
        const char* name;
        int frames;
        std::function<std::vector<inference::Detection>(int)> at;
        bool end_observation = true;   // 끝에 endObservation (열린 episode 를 닫는다)
        bool default_reid = false;     // G: 기본 Re-ID 정책
    };

    struct RunResult {
        std::vector<Event> evs;
        std::string log;                       // debug 로그 ("%l %v")
        std::set<int> subject_tracks;          // tv 가 아닌 검출이 받은 track_id (한 트랙으로 유지됐는지)
        graph::SpatioTemporalGraph::SettleStats settle;
        graph::SpatioTemporalGraph::PlaceStats place;   // 가구 위치 판정 계측 (스위치와 무관해야 한다)
#ifndef SCREEN_BASELINE
        graph::SpatioTemporalGraph::ScreenStats sc;
        std::vector<int> enter_frames, leave_frames;   // 화면 속 상태 들어감 / 풀림이 일어난 프레임
#endif
    };

    // set_switch = false: screen_suppress 를 건드리지 않는다(Params 기본값 그대로 — 기본 켬 확인용)
    RunResult run(const Scenario& s, bool screen_on, float enter = -1.0f, float release = -1.0f, float area = -1.0f,
                  bool set_switch = true) {
        Params p = baseParams();
        if (s.default_reid) p.reid = graph::SpatioTemporalGraph::ReIdPolicy{};
#ifndef SCREEN_BASELINE
        if (set_switch) p.screen_suppress = screen_on;
        if (enter >= 0.0f) p.screen_enter_sec = enter;
        if (release >= 0.0f) p.screen_release_sec = release;
        if (area >= 0.0f) p.screen_area_ratio = area;
#else
        (void)screen_on;
        (void)enter;
        (void)release;
        (void)area;
        (void)set_switch;
#endif
        RunResult r;
        std::ostringstream os;
        auto prev = spdlog::default_logger();
        auto lg = std::make_shared<spdlog::logger>("capture", std::make_shared<spdlog::sinks::ostream_sink_st>(os));
        lg->set_level(spdlog::level::debug);
        lg->set_pattern("%l %v");
        spdlog::set_default_logger(lg);
        {
            FakeExtractor ex;
            FakeGallery gal;
            graph::SpatioTemporalGraph g(kW, kH, p, &ex, &gal);
            const cv::Mat frame(kH, kW, CV_8UC3, cv::Scalar(0, 0, 0));
            for (int i = 0; i < s.frames; ++i) {
                auto d = s.at(i);
                for (auto& e : g.update(d, tsOf(i), frame)) r.evs.push_back(std::move(e));
                for (const auto& x : d)
                    if (x.class_id != kTv) r.subject_tracks.insert(x.track_id);
#ifndef SCREEN_BASELINE
                const auto& sc = g.screenStats();
                if (sc.entered > r.sc.entered) r.enter_frames.push_back(i);
                if (sc.left > r.sc.left) r.leave_frames.push_back(i);
                r.sc = sc;
#endif
            }
            if (s.end_observation)
                for (auto& e : g.endObservation()) r.evs.push_back(std::move(e));
            r.settle = g.settleStats();
            r.place = g.placeStats();
#ifndef SCREEN_BASELINE
            r.sc = g.screenStats();
#endif
        }
        spdlog::set_default_logger(prev);
        r.log = os.str();
        return r;
    }

    const char* typeName(const Event& e) {
        switch (e.type) {
        case EventType::Loitering:
            return std::get<graph::LoiteringData>(e.payload).phase == graph::LoiterPhase::Started ? "STARTED" : "ENDED";
        case EventType::Fall: return "FALL";
        case EventType::Transit:
            return std::get<graph::TransitData>(e.payload).end == graph::TransitEnd::Settled ? "SETTLED" : "EXITED";
        case EventType::UnknownDetected: return "UNKNOWN";
        }
        return "?";
    }

    // with_identity = false: 주체 정체성(profile)과 그것이 들어가는 태그를 뺀다 (Fall 면제 비교 — 화면 속이면 미해석)
    std::string line(const Event& e, bool with_identity = true) {
        char buf[512];
        std::string extra;
        if (e.type == EventType::Loitering) {
            const auto& d = std::get<graph::LoiteringData>(e.payload);
            std::snprintf(buf, sizeof buf, " seq=%llu dwell=%.2f cut=%d start=%llu", (unsigned long long)d.episode_seq,
                          d.dwell_sec, d.observation_cut, (unsigned long long)d.episode_start_ns);
            extra = buf;
        } else if (e.type == EventType::Fall) {
            const auto& d = std::get<graph::FallData>(e.payload);
            std::snprintf(buf, sizeof buf, " aspect=%.3f->%.3f descent=%.3f transition=%.2f depth=%d", d.aspect_before,
                          d.aspect_after, d.descent_ratio, d.transition_sec, d.depth_confirmed);
            extra = buf;
        }
        std::string present;
        for (const auto& o : e.present) present += std::to_string(o.track_id) + "/" + o.profile_id + " ";
        std::string places;
        for (const auto& pl : e.places) places += std::to_string(pl.class_id) + ":" + std::to_string(static_cast<int>(pl.relation)) + " ";
        std::snprintf(buf, sizeof buf, "%s trk=%d cls=%d ts=%llu judged=%llu box=%d,%d,%dx%d profile=%s known=%d present=[%s] places=[%s]",
                      typeName(e), e.track_id, e.class_id, (unsigned long long)e.timestamp_ns,
                      (unsigned long long)e.judgedNs(), e.box.x, e.box.y, e.box.width, e.box.height,
                      with_identity ? e.profile_id.c_str() : "-", with_identity ? e.profile_known : 0, present.c_str(),
                      places.c_str());
        return std::string(buf) + extra + (with_identity ? " tag=\"" + graph::describe(e) + "\"" : std::string());
    }

    int count(const std::vector<Event>& evs, const char* type, int track = -1) {
        int n = 0;
        for (const auto& e : evs)
            if (std::strcmp(typeName(e), type) == 0 && (track < 0 || e.track_id == track)) ++n;
        return n;
    }
    const Event* first(const std::vector<Event>& evs, const char* type, int track = -1) {
        for (const auto& e : evs)
            if (std::strcmp(typeName(e), type) == 0 && (track < 0 || e.track_id == track)) return &e;
        return nullptr;
    }

    // ---- 기하 ----
    const cv::Rect kTvBox(900, 100, 380, 300);    // 오른쪽 변에 닿음, 넓이 114000 (절반 57000)
    const cv::Rect kInTv(950, 150, 60, 150);      // tv 안 작은 사람 (넓이 9000, 다 들어감)
    const cv::Rect kTv2(700, 50, 500, 400);       // E·I: 큰 tv (가장자리에 안 닿음)

    std::vector<inference::Detection> withTv(std::vector<inference::Detection> d, const cv::Rect& tv = kTvBox) {
        d.push_back(det(tv, kTv));
        return d;
    }

    // A: tv 3 s → 화면 속 사람 8 s → 사라짐(트랙 소멸)
    Scenario scenA() {
        return {"A contained small person", 145, [](int i) {
                    if (i >= 30 && i < 110) return withTv({det(kInTv)});
                    return withTv({});
                }, false};
    }
    // B: 실제 사람(tv 와 겹치지만 안에 들지 않음, tv 보다 큼) + 화면 속 사람
    const cv::Rect kRealB(820, 200, 160, 450);
    const cv::Rect kInTvB(1100, 150, 60, 150);
    Scenario scenB() {
        return {"B real person overlapping the tv", 100, [](int i) {
                    if (i >= 30) return withTv({det(kRealB), det(kInTvB)});
                    return withTv({});
                }};
    }
    // C: 화면 속 4 s → 왼쪽 아래로 걸어 나옴(25 프레임) → (700,450) 에 앉음
    cv::Rect walkC(int i) {
        if (i < 70) return kInTv;
        const int k = std::min(25, i - 69);
        return cv::Rect(950 - 10 * k, 150 + 12 * k, 60, 150);
    }
    Scenario scenC() {
        return {"C walks out of the screen and sits", 170, [](int i) {
                    if (i >= 30) return withTv({det(walkC(i))});
                    return withTv({});
                }};
    }
    // C2: 화면 속 4 s → 같은 자리(중심 고정)에서 박스가 10 프레임에 걸쳐 커짐(클로즈업) → 화면 판정 끝
    cv::Rect growC2(int i) {
        if (i < 70) return kInTv;
        const int k = std::min(10, i - 69);
        const int w = 60 + 16 * k, h = 150 + 15 * k;
        return cv::Rect(980 - w / 2, 225 - h / 2, w, h);
    }
    Scenario scenC2() {
        return {"C2 grows in place (close-up)", 140, [](int i) {
                    if (i >= 30) return withTv({det(growC2(i))});
                    return withTv({});
                }};
    }
    // D: tv 없이 앉아 STARTED → 5 s 에 tv 가 나타나 화면 속이 됨 → 사라짐(소멸) / D2: 끝까지 있다 관측 단절
    Scenario scenD() {
        return {"D open episode, then on a screen, then lost", 150, [](int i) {
                    std::vector<inference::Detection> d;
                    if (i < 120) d.push_back(det(kInTv));
                    if (i >= 50) d.push_back(det(kTvBox, kTv));
                    return d;
                }, false};
    }
    Scenario scenD2() {
        return {"D2 open episode, then on a screen, observation cut", 120, [](int i) {
                    std::vector<inference::Detection> d{det(kInTv)};
                    if (i >= 50) d.push_back(det(kTvBox, kTv));
                    return d;
                }};
    }
    // 넘어짐: 직립 → 사이 2 프레임 → 누움 (연속 프레임 IoU ≥ 0.4 — 한 트랙)
    const cv::Rect kFallSeq[] = {{900, 80, 80, 200},  {895, 110, 90, 180}, {885, 150, 110, 150},
                                 {875, 200, 130, 120}, {865, 250, 160, 100}, {860, 280, 180, 90}};
    // E: 큰 tv 안에서 서 있다 넘어짐
    Scenario scenE() {
        return {"E falls inside the tv", 90, [](int i) {
                    if (i < 30) return withTv({}, kTv2);
                    const int k = i < 60 ? 0 : std::min(5, i - 59);
                    return withTv({det(kFallSeq[k])}, kTv2);
                }};
    }
    // F: tv(오른쪽 변에 닿음) 안 2.5 s → 오른쪽 끝으로 걸어감(15 px/프레임) → 사라짐
    Scenario scenF() {
        return {"F walks to the right edge inside the tv", 100, [](int i) {
                    if (i < 30 || i > 72) return withTv({});
                    const int k = i < 55 ? 0 : i - 54;
                    return withTv({det(cv::Rect(950 + 15 * k, 150, 60, 150))});
                }, false};
    }
    // G: 시작부터 tv 와 화면 속 사람이 함께 (가구 인정 1.5 s 전에는 화면 판정이 없다), 기본 Re-ID 정책
    Scenario scenG() {
        Scenario s{"G tv and screen person appear together at startup", 100,
                   [](int) { return withTv({det(kInTv)}); }};
        s.default_reid = true;
        return s;
    }
    // H: 화면 속 사람이 한 프레임 tv 밖으로 튐(박스 아래로 크게) — i == jitter 프레임
    Scenario scenH(int jitter_frame) {
        return {"H one odd frame", 100, [jitter_frame](int i) {
                    if (i < 30) return withTv({});
                    if (i == jitter_frame) return withTv({det(cv::Rect(950, 150, 60, 300))});   // 아래로 튀어 tv 밖
                    return withTv({det(kInTv)});
                }};
    }
    // I: "tv"(창문·모니터 오검출) 가 0–2.4 s 만 보이고 사라짐. 실제 사람이 1 s 부터 그 자리에 60 s 서 있다 넘어짐.
    //    tv 는 인정된 뒤(1.5 s) 겹친 사람 때문에 가려짐으로 캐시에 남는다 → 사람은 계속 화면 속.
    Scenario scenI() {
        return {"I real person inside a falsely accepted tv falls", 650, [](int i) {
                    std::vector<inference::Detection> d;
                    if (i < 25) d.push_back(det(kTv2, kTv));
                    if (i >= 10) {
                        const int k = i < 610 ? 0 : std::min(5, i - 609);
                        d.push_back(det(kFallSeq[k]));
                    }
                    return d;
                }};
    }
    // J: tv 왼쪽 가장자리. x=896 → tv 안 0.93(화면), x=890 → 0.83(화면 아님). 6 px 이동이라 한 트랙.
    cv::Rect edgeBox(bool screen) { return cv::Rect(screen ? 896 : 890, 150, 60, 150); }
    Scenario scenJ1() {   // 1 화면 / 4 아님 (7 s)
        return {"J1 edge: 1 screen / 4 not", 100, [](int i) {
                    if (i < 30) return withTv({});
                    return withTv({det(edgeBox((i - 30) % 5 == 0))});
                }};
    }
    Scenario scenJ2() {   // 3 s 계속 화면 → 1 화면 / 2 아님 (7 s)
        return {"J2 edge: steady, then 1 screen / 2 not", 130, [](int i) {
                    if (i < 30) return withTv({});
                    if (i < 60) return withTv({det(edgeBox(true))});
                    return withTv({det(edgeBox((i - 60) % 3 == 0))});
                }};
    }
    Scenario scenJ3() {   // 3 s 계속 화면 → 3 화면 / 1 아님 (9 s)
        return {"J3 edge: steady, then 3 screen / 1 not", 150, [](int i) {
                    if (i < 30) return withTv({});
                    if (i < 60) return withTv({det(edgeBox(true))});
                    return withTv({det(edgeBox((i - 60) % 4 != 3))});
                }};
    }
    // K1: 관측 두 번(30, 35)뿐 — 사이 미관측. K2: 30·31 관측 → 32–41 미관측(1 s, 트랙 유지) → 42 부터 계속 관측
    Scenario scenK1() {
        return {"K1 two observations 0.5 s apart", 70, [](int i) {
                    if (i == 30 || i == 35) return withTv({det(kInTv)});
                    return withTv({});
                }};
    }
    Scenario scenK2() {
        return {"K2 screen judgments around an unobserved gap", 80, [](int i) {
                    if (i == 30 || i == 31 || i >= 42) return withTv({det(kInTv)});
                    return withTv({});
                }};
    }
    // L: tv 안의 작은 개
    Scenario scenL() {
        return {"L dog inside the tv", 100, [](int i) {
                    if (i >= 30) return withTv({det(cv::Rect(1000, 250, 100, 70), kDog)});
                    return withTv({});
                }};
    }
    // M: P(실제 사람, tv 와 겹치지만 화면 아님) 가 앉아 STARTED → B 가 앞에 섬 → P 가 B 에 가려진 채 사라짐(79 가 마지막)
    //    → 85 에 화면 속 새 트랙 N 이 P 자리(중심 20 px)에 나타나 앉음. B 는 끝까지 보임(가린 사람 행방 설명됨).
    const cv::Rect kP(900, 150, 160, 380), kB(880, 200, 200, 400), kN(950, 250, 60, 140);
    Scenario scenM() {
        return {"M screen track vs occlusion carry-over", 200, [](int i) {
                    std::vector<inference::Detection> d;
                    if (i >= 30 && i < 80) d.push_back(det(kP));
                    if (i >= 70) d.push_back(det(kB));
                    if (i >= 85) d.push_back(det(kN));
                    return withTv(d);
                }};
    }

    // N: 화면 클로즈업 — tv(kTvBox, 넓이 114000) 안에 다 들어간 박스가 3 s 에 걸쳐 tv 의 50.2 % → 94.8 % 로 커진다.
    //    40–42 는 왼쪽으로 92 px 밀려 tv 안 0.83 (들어간 뒤의 짧은 이탈 — 라이브 trk 236 의 ov 0.83). 13 s.
    cv::Rect closeUp(int i) {
        const int t = std::min(30, std::max(0, i - 30));
        const int w = 260 + 110 * t / 30, h = 220 + 72 * t / 30;
        const int x = 960 - 55 * t / 30, y = 140 - 37 * t / 30;
        if (i >= 40 && i <= 42) return cv::Rect(900 - (17 * w + 50) / 100, y, w, h);   // tv 안 0.83
        return cv::Rect(x, y, w, h);
    }
    Scenario scenN() {
        return {"N close-up on the tv", 130, [](int i) {
                    if (i >= 30) return withTv({det(closeUp(i))});
                    return withTv({});
                }};
    }
    // O: tv 앞에 선 실제 사람 — tv 보다 키가 커서 tv 박스 안 0.67 (90 % 안에 들지 않음). 위아래로 조금 흔들림.
    Scenario scenO() {
        return {"O real person in front of the tv, taller than it", 120, [](int i) {
                    if (i < 30) return withTv({});
                    return withTv({det(cv::Rect(1000, 80 + (i % 4), 120, 450))});
                }};
    }
    // P: 세로로 긴 큰 "tv"(문·거울 오인 같은 것, 240x480 넓이 115200) 안에 90 % 이상 들어간 실제 사람(176x440, tv 의 67 %)이
    //    서 있다 넘어짐. 넘어짐 박스는 E 의 순서를 2.2 배 한 것(누운 박스는 tv 밖으로 나간다).
    const cv::Rect kTvTall(650, 20, 240, 480);
    cv::Rect bigFall(int k) {
        const cv::Rect& b = kFallSeq[k];
        return cv::Rect(680 + (b.x - 900) * 22 / 10, 40 + (b.y - 80) * 22 / 10, b.width * 22 / 10, b.height * 22 / 10);
    }
    Scenario scenP() {
        return {"P real person mostly inside a large tv falls", 120, [](int i) {
                    if (i < 30) return withTv({}, kTvTall);
                    const int k = i < 80 ? 0 : std::min(5, i - 79);
                    return withTv({det(bigFall(k))}, kTvTall);
                }};
    }

    std::vector<Scenario> allScenarios() {
        return {scenA(),  scenB(),  scenC(),  scenC2(), scenD(),  scenD2(), scenE(),  scenF(),  scenG(),
                scenH(33), scenH(45), scenI(), scenJ1(), scenJ2(), scenJ3(), scenK1(), scenK2(), scenL(), scenM(),
                scenN(),  scenO(),  scenP()};
    }

    std::string placeLine(const graph::SpatioTemporalGraph::PlaceStats& p) {
        char buf[160];
        std::snprintf(buf, sizeof buf, "place judged=%lld pairs=%lld on=%lld front=%lld behind=%lld screen=%lld", p.judged,
                      p.pairs, p.on, p.in_front, p.behind, p.screen);
        return buf;
    }

    // 로그의 시간 측정값(ms)은 실행마다 다르다 → diff 용으로 지운다
    std::string normalizeLog(const std::string& s) {
        static const std::regex ms(R"([0-9]+\.[0-9]+ms)");
        return std::regex_replace(s, ms, "Xms");
    }

    int dump() {
        for (const auto& s : allScenarios()) {
            const RunResult r = run(s, false);
            std::printf("=== %s\n", s.name);
            for (const auto& e : r.evs) std::printf("%s\n", line(e).c_str());
            std::printf("%s\n", placeLine(r.place).c_str());
            std::printf("--- log\n%s", normalizeLog(r.log).c_str());
        }
        return 0;
    }

#ifndef SCREEN_BASELINE
    std::string frames(const std::vector<int>& v) {
        std::string s = "[";
        for (std::size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + std::to_string(v[i]);
        return s + "]";
    }

    void printEvents(const char* tag, const RunResult& r) {
        std::printf("  %s:\n", tag);
        for (const auto& e : r.evs) std::printf("    %s\n", line(e).c_str());
        std::printf("    screen entered=%lld%s left=%lld%s held(loiter=%lld transit=%lld) dropped(exited=%lld) "
                    "fall_on_screen=%lld reid_skipped=%lld tracks=%zu\n",
                    r.sc.entered, frames(r.enter_frames).c_str(), r.sc.left, frames(r.leave_frames).c_str(),
                    r.sc.loiter_held, r.sc.transit_held, r.sc.exited_dropped, r.sc.fall_on_screen, r.sc.reid_skipped,
                    r.subject_tracks.size());
    }

    std::size_t countLines(const std::string& log, const std::string& needle) {
        std::size_t n = 0;
        for (auto p = log.find(needle); p != std::string::npos; p = log.find(needle, p + 1)) ++n;
        return n;
    }

    void testA() {
        std::printf("[A] contained small person on the tv -> no events\n");
        const auto off = run(scenA(), false), on = run(scenA(), true);
        printEvents("off", off);
        printEvents("on", on);
        CHECK(count(off.evs, "STARTED") == 1 && count(off.evs, "ENDED") == 1 && count(off.evs, "UNKNOWN") == 1,
              "off must have STARTED/ENDED/UNKNOWN (scenario sanity), got %zu events", off.evs.size());
        CHECK(on.evs.empty(), "on: %zu events", on.evs.size());
        CHECK(on.sc.entered == 1 && on.sc.left == 0, "entered=%lld left=%lld", on.sc.entered, on.sc.left);
        CHECK(on.enter_frames == std::vector<int>{35}, "enter frame %s (want 35: 6 frames, 0.5 s)",
              frames(on.enter_frames).c_str());
        CHECK(on.sc.loiter_held == 1, "loiter_held=%lld (once per segment)", on.sc.loiter_held);
        CHECK(on.sc.reid_skipped >= 1, "reid_skipped=%lld", on.sc.reid_skipped);
        CHECK(off.sc.entered == 0 && off.sc.reid_skipped == 0, "off must not touch screen state");
        // info 줄: 들어감 1 · 미룬 STARTED 1 (끄면 없음). 기존 파서가 읽는 접두어(graph: trk=, graph: place trk=)와 겹치지 않음
        CHECK(countLines(on.log, "info graph screen: trk=1 class=0 on a screen") == 1, "info line on entering");
        CHECK(countLines(on.log, "info graph screen: trk=1 Loitering STARTED held") == 1, "info line for the held STARTED");
        CHECK(countLines(off.log, "graph screen") == 0, "off: no screen lines");
    }

    void testB() {
        std::printf("[B] real person overlapping the tv (not contained) -> events as before\n");
        const auto off = run(scenB(), false), on = run(scenB(), true);
        printEvents("on", on);
        int real = -1, screen = -1;
        for (const auto& e : off.evs)
            if (e.type == EventType::UnknownDetected) (e.box.x == kRealB.x ? real : screen) = e.track_id;
        CHECK(real >= 0 && screen >= 0, "off: both persons resolved (real=%d screen=%d)", real, screen);
        CHECK(count(on.evs, "STARTED", real) == 1 && count(on.evs, "UNKNOWN", real) == 1 && count(on.evs, "ENDED", real) == 1,
              "on: real person keeps STARTED/UNKNOWN/ENDED");
        CHECK(count(on.evs, "STARTED", screen) == 0 && count(on.evs, "UNKNOWN", screen) == 0 && count(on.evs, "ENDED", screen) == 0,
              "on: screen person has no events");
        const Event* s_off = first(off.evs, "STARTED", real);
        const Event* s_on = first(on.evs, "STARTED", real);
        if (s_off && s_on) {
            CHECK(s_off->judgedNs() == s_on->judgedNs() && s_off->timestamp_ns == s_on->timestamp_ns,
                  "real STARTED same frame on/off");
            bool off_has = false, on_has = false;
            for (const auto& o : s_off->present) off_has = off_has || o.track_id == screen;
            for (const auto& o : s_on->present) on_has = on_has || o.track_id == screen;
            CHECK(off_has && !on_has, "screen person is a companion only when off (off=%d on=%d)", off_has, on_has);
        }
        CHECK(on.sc.entered == 1, "only the screen person enters (entered=%lld)", on.sc.entered);
    }

    void testC() {
        std::printf("[C] walks out of the screen and sits elsewhere -> not suppressed after leaving\n");
        const auto off = run(scenC(), false), on = run(scenC(), true);
        printEvents("off", off);
        printEvents("on", on);
        CHECK(count(off.evs, "STARTED") == 2 && count(off.evs, "SETTLED") == 1, "off sanity");
        CHECK(count(on.evs, "STARTED") == 1, "on: only the new place STARTED (got %d)", count(on.evs, "STARTED"));
        // 화면 아님 첫 프레임 75(박스가 tv 밖으로 10 % 넘게) → 그 뒤 화면 아님 관측 2.0 s(20 프레임) = 94
        CHECK(on.leave_frames == std::vector<int>{94}, "released at %s (want 94)", frames(on.leave_frames).c_str());
        const Event* st_on = first(on.evs, "STARTED");
        const Event* st_off = nullptr;
        for (const auto& e : off.evs)
            if (std::strcmp(typeName(e), "STARTED") == 0) st_off = &e;   // 끔의 두 번째(새 자리)
        CHECK(st_on && st_off && st_on->judgedNs() == st_off->judgedNs() && st_on->timestamp_ns == st_off->timestamp_ns,
              "new place STARTED on=%d off=%d", st_on ? frameOf(st_on->judgedNs()) : -1,
              st_off ? frameOf(st_off->judgedNs()) : -1);
        const Event* tr_on = first(on.evs, "SETTLED");
        const Event* tr_off = first(off.evs, "SETTLED");
        CHECK(tr_on && tr_off && tr_on->judgedNs() == tr_off->judgedNs() && tr_on->timestamp_ns == tr_off->timestamp_ns,
              "Transit Settled on=%d off=%d", tr_on ? frameOf(tr_on->judgedNs()) : -1,
              tr_off ? frameOf(tr_off->judgedNs()) : -1);
        CHECK(count(on.evs, "ENDED") == 1 && first(on.evs, "ENDED") &&
                  std::get<graph::LoiteringData>(first(on.evs, "ENDED")->payload).observation_cut,
              "on: one ENDED (observation cut of the new episode)");
        const Event* u_on = first(on.evs, "UNKNOWN");
        const Event* u_off = first(off.evs, "UNKNOWN");
        CHECK(u_on && u_off && u_on->judgedNs() > u_off->judgedNs(), "UNKNOWN on=%d off=%d",
              u_on ? frameOf(u_on->judgedNs()) : -1, u_off ? frameOf(u_off->judgedNs()) : -1);
        CHECK(u_on && frameOf(u_on->judgedNs()) >= 95 && frameOf(u_on->judgedNs()) <= 95 + 6,
              "UNKNOWN frame %d (after the release at 94, within the Re-ID retry interval)",
              u_on ? frameOf(u_on->judgedNs()) : -1);
        CHECK(countLines(on.log, "info graph screen: trk=1 class=0 off the screen") == 1, "info line on release");
    }

    void testC2() {
        std::printf("[C2] stops being on a screen in place -> held STARTED goes out on release, same segment\n");
        const auto off = run(scenC2(), false), on = run(scenC2(), true);
        printEvents("off", off);
        printEvents("on", on);
        const Event* s_off = first(off.evs, "STARTED");
        const Event* s_on = first(on.evs, "STARTED");
        CHECK(s_off && s_on, "both have a STARTED");
        if (s_off && s_on) {
            const auto& d_off = std::get<graph::LoiteringData>(s_off->payload);
            const auto& d_on = std::get<graph::LoiteringData>(s_on->payload);
            CHECK(d_on.episode_start_ns == d_off.episode_start_ns, "same segment (episode start)");
            // 화면 아님 첫 프레임 77 (k=8: tv 안 0.89) → 화면 아님 관측 2.0 s(77–96) = 96
            CHECK(frameOf(s_on->judgedNs()) == 96, "held STARTED at frame %d (want 96 = release)",
                  frameOf(s_on->judgedNs()));
            CHECK(frameOf(s_off->judgedNs()) == 60, "off STARTED at frame %d (want 60)", frameOf(s_off->judgedNs()));
            CHECK(std::fabs(d_on.dwell_sec - 6.6f) < 0.05f, "dwell %.2f", d_on.dwell_sec);
        }
        CHECK(on.sc.loiter_held == 1 && on.sc.left == 1, "held=%lld left=%lld", on.sc.loiter_held, on.sc.left);
        CHECK(count(on.evs, "ENDED") == 1, "the late episode is closed (observation cut)");
    }

    void testD() {
        std::printf("[D] open episode, then on a screen -> the episode still ends\n");
        for (const auto& sc : {scenD(), scenD2()}) {
            const auto off = run(sc, false), on = run(sc, true);
            printEvents(sc.name, on);
            CHECK(count(on.evs, "STARTED") == 1 && count(on.evs, "ENDED") == 1, "%s: STARTED=%d ENDED=%d", sc.name,
                  count(on.evs, "STARTED"), count(on.evs, "ENDED"));
            const Event* s = first(on.evs, "STARTED");
            const Event* e = first(on.evs, "ENDED");
            if (s && e)
                CHECK(std::get<graph::LoiteringData>(s->payload).episode_seq ==
                          std::get<graph::LoiteringData>(e->payload).episode_seq,
                      "%s: ENDED closes the same episode", sc.name);
            CHECK(on.sc.entered == 1, "%s: became a screen subject (entered=%lld)", sc.name, on.sc.entered);
            bool same = off.evs.size() == on.evs.size();
            for (std::size_t i = 0; same && i < off.evs.size(); ++i) same = line(off.evs[i]) == line(on.evs[i]);
            CHECK(same, "%s: on == off", sc.name);
        }
    }

    // Fall 이 끔과 같은지: 프레임·시각·박스·payload·동반·가구 위치 (정체성 제외). 정체성은 화면 속이면 미해석.
    void checkFallSame(const char* name, const RunResult& off, const RunResult& on) {
        const Event* f_off = first(off.evs, "FALL");
        const Event* f_on = first(on.evs, "FALL");
        CHECK(f_off && f_on && count(off.evs, "FALL") == count(on.evs, "FALL"), "%s: Fall off=%d on=%d", name,
              count(off.evs, "FALL"), count(on.evs, "FALL"));
        if (!f_off || !f_on) return;
        CHECK(f_on->judgedNs() == f_off->judgedNs() && f_on->timestamp_ns == f_off->timestamp_ns,
              "%s: Fall frame on=%d off=%d", name, frameOf(f_on->judgedNs()), frameOf(f_off->judgedNs()));
        CHECK(line(*f_on, false) == line(*f_off, false), "%s: Fall fields differ\n    on : %s\n    off: %s", name,
              line(*f_on, false).c_str(), line(*f_off, false).c_str());
        CHECK(f_on->profile_id.empty() && !f_off->profile_id.empty(),
              "%s: identity on='%s' (unresolved: Re-ID skipped while on a screen) off='%s'", name,
              f_on->profile_id.c_str(), f_off->profile_id.c_str());
        CHECK(on.sc.fall_on_screen == 1, "%s: fall_on_screen=%lld", name, on.sc.fall_on_screen);
        CHECK(countLines(on.log, "info graph screen: trk=") >= 1 &&
                  countLines(on.log, "Fall sent while on a screen (Fall is exempt)") == 1,
              "%s: info line for the Fall", name);
    }

    void testE() {
        std::printf("[E] falls inside the tv -> Fall is sent as with the switch off\n");
        const auto off = run(scenE(), false), on = run(scenE(), true);
        printEvents("off", off);
        printEvents("on", on);
        checkFallSame("E", off, on);
        CHECK(count(on.evs, "STARTED") == 0 && count(on.evs, "UNKNOWN") == 0 && count(on.evs, "SETTLED") == 0,
              "E on: the other events stay held/skipped");
    }

    void testF() {
        std::printf("[F] walks to the right edge inside the tv -> no ExitedFrame\n");
        const auto off = run(scenF(), false), on = run(scenF(), true);
        printEvents("off", off);
        printEvents("on", on);
        CHECK(count(off.evs, "EXITED") == 1, "off sanity: ExitedFrame (got %d)", count(off.evs, "EXITED"));
        CHECK(count(on.evs, "EXITED") == 0 && on.sc.exited_dropped == 1, "on: dropped (%d, dropped=%lld)",
              count(on.evs, "EXITED"), on.sc.exited_dropped);
        CHECK(on.evs.empty(), "on: no events at all (%zu)", on.evs.size());
        CHECK(countLines(on.log, "info graph screen: trk=1 Transit ExitedFrame dropped") == 1,
              "info line for the dropped ExitedFrame");
    }

    void testG() {
        std::printf("[G] tv and screen person appear together at startup (default Re-ID policy)\n");
        const auto off = run(scenG(), false), on = run(scenG(), true);
        printEvents("off", off);
        printEvents("on", on);
        CHECK(count(off.evs, "UNKNOWN") == 1, "off sanity: UNKNOWN");
        CHECK(on.evs.empty(), "on: no events (%zu) — screen state (tv stable 1.5 s + enter 0.5 s) before Re-ID completes "
                              "(warm-up 1.5 s + 2 x 0.5 s)", on.evs.size());
    }

    void testH() {
        std::printf("[H] smoothing: one odd frame after entering does not release; before entering it restarts\n");
        {   // 들어간 뒤(35) 45 에 한 프레임 튐 → 그대로
            const auto on = run(scenH(45), true);
            CHECK(on.sc.entered == 1 && on.sc.left == 0 && on.evs.empty(), "after enter: entered=%lld left=%lld events=%zu",
                  on.sc.entered, on.sc.left, on.evs.size());
        }
        {   // 들어가기 전(30 에 나타남) 33 에 한 프레임 튐 → 34 부터 다시 세어 39 에 들어감
            const auto on = run(scenH(33), true);
            CHECK(on.enter_frames == std::vector<int>{39} && on.evs.empty(), "before enter: enter=%s events=%zu",
                  frames(on.enter_frames).c_str(), on.evs.size());
        }
        {   // enter 0 · release 0: 판정 그대로 (30 에 들어감, 45 튀는 프레임에 풀리고 46 에 다시)
            const auto on = run(scenH(45), true, 0.0f, 0.0f);
            CHECK(on.enter_frames == (std::vector<int>{30, 46}) && on.leave_frames == std::vector<int>{45},
                  "enter=0 release=0: enter=%s leave=%s", frames(on.enter_frames).c_str(),
                  frames(on.leave_frames).c_str());
        }
    }

    void testI() {
        std::printf("[I] real person inside a falsely accepted tv (seen 2.5 s, kept by the overlap) falls after 60 s\n");
        const auto off = run(scenI(), false), on = run(scenI(), true);
        printEvents("off", off);
        printEvents("on", on);
        // 끔: 서 있던 episode → Fall → (누운 자리) 새 episode
        CHECK(count(off.evs, "STARTED") == 2 && count(off.evs, "FALL") == 1, "off sanity: STARTED x2, FALL");
        CHECK(count(on.evs, "STARTED") == 0 && on.sc.loiter_held == 2, "on: both STARTED held (held=%lld)",
              on.sc.loiter_held);
        CHECK(on.sc.entered == 1 && on.sc.left == 0, "on: the person stays on the (cached) tv: entered=%lld left=%lld",
              on.sc.entered, on.sc.left);
        checkFallSame("I", off, on);
        CHECK(on.subject_tracks.size() == 1, "one person track (%zu)", on.subject_tracks.size());
    }

    void testJ() {
        std::printf("[J] mixed screen / not-screen judgments at the tv edge (one track)\n");
        {   // 1 화면 / 4 아님: 연속 화면 프레임이 1 개뿐 → 들어가지 않음 (예전 규칙은 0.5 s 뒤 들어갔다)
            const auto on = run(scenJ1(), true);
            printEvents("J1 on", on);
            CHECK(on.sc.entered == 0, "J1: entered=%lld", on.sc.entered);
            CHECK(on.subject_tracks.size() == 1, "J1: one track (%zu)", on.subject_tracks.size());
            const auto off = run(scenJ1(), false);
            CHECK(count(on.evs, "STARTED") == 1 && count(off.evs, "STARTED") == 1, "J1: STARTED as with off");
        }
        {   // 들어감 35 → 60 부터 1 화면 / 2 아님. 화면 아님 관측이 2.0 s(20 프레임: 61,62,64,…,89)가 되는 89 에 풀림
            //  (예전 규칙: 화면 판정 한 프레임마다 처음부터 → 끝내 풀리지 않았다)
            const auto on = run(scenJ2(), true);
            printEvents("J2 on", on);
            CHECK(on.enter_frames == std::vector<int>{35} && on.leave_frames == std::vector<int>{89},
                  "J2: enter=%s leave=%s (want [35] [89])", frames(on.enter_frames).c_str(),
                  frames(on.leave_frames).c_str());
            CHECK(on.subject_tracks.size() == 1, "J2: one track (%zu)", on.subject_tracks.size());
            // 풀린 뒤에는 미룬 STARTED 가 같은 구간으로 나간다 (풀린 프레임 89)
            const Event* s = first(on.evs, "STARTED");
            CHECK(s && frameOf(s->judgedNs()) == 89, "J2: held STARTED at %d (want 89)", s ? frameOf(s->judgedNs()) : -1);
        }
        {   // 3 화면 / 1 아님(화면 아님 25 %): 창 4 s 의 화면 아님 1 s < 2 s → 계속 화면 속
            const auto on = run(scenJ3(), true);
            printEvents("J3 on", on);
            CHECK(on.sc.entered == 1 && on.sc.left == 0 && on.evs.empty(), "J3: entered=%lld left=%lld events=%zu",
                  on.sc.entered, on.sc.left, on.evs.size());
            CHECK(on.subject_tracks.size() == 1, "J3: one track (%zu)", on.subject_tracks.size());
        }
    }

    void testK() {
        std::printf("[K] screen judgments separated by an unobserved gap\n");
        {   // 관측 두 번(0.5 s 간격, 사이 미관측) → 들어가지 않음
            const auto on = run(scenK1(), true);
            CHECK(on.sc.entered == 0 && on.subject_tracks.size() == 1, "K1: entered=%lld tracks=%zu", on.sc.entered,
                  on.subject_tracks.size());
        }
        {   // 30·31 → 1 s 미관측 → 42 부터. 관측 시간: 31(0.1) 42(0.2) 43(0.3) 44(0.4) 45(0.5) → 45 에 들어감
            //  (벽시계로는 42 에 이미 1.2 s — 예전 규칙은 42 에 들어갔다)
            const auto on = run(scenK2(), true);
            CHECK(on.enter_frames == std::vector<int>{45} && on.subject_tracks.size() == 1, "K2: enter=%s tracks=%zu",
                  frames(on.enter_frames).c_str(), on.subject_tracks.size());
        }
    }

    void testL() {
        std::printf("[L] a pet (dog) inside the tv is a screen subject too\n");
        const auto off = run(scenL(), false), on = run(scenL(), true);
        printEvents("off", off);
        printEvents("on", on);
        CHECK(count(off.evs, "STARTED") == 1 && first(off.evs, "STARTED")->class_id == kDog, "off sanity: dog STARTED");
        CHECK(on.evs.empty() && on.sc.entered == 1 && on.sc.loiter_held == 1, "on: events=%zu entered=%lld held=%lld",
              on.evs.size(), on.sc.entered, on.sc.loiter_held);
        CHECK(countLines(on.log, "class=16 on a screen") == 1, "info line names the class");
    }

    void testM() {
        std::printf("[M] a screen track does not take over an occluded episode (occlusion carry-over)\n");
        const auto off = run(scenM(), false), on = run(scenM(), true);
        printEvents("off", off);
        printEvents("on", on);
        CHECK(off.settle.occlusion_held == 1 && off.settle.occlusion_carried == 1,
              "off sanity: held=%lld carried=%lld", off.settle.occlusion_held, off.settle.occlusion_carried);
        CHECK(on.settle.occlusion_held == 1 && on.settle.occlusion_carried == 0 && on.settle.occlusion_expired == 1,
              "on: held=%lld carried=%lld expired=%lld", on.settle.occlusion_held, on.settle.occlusion_carried,
              on.settle.occlusion_expired);
        // P 의 episode: 켬이면 보류 시간 초과로 ENDED(관측 단절 아님, 시각 = P 의 마지막 반경 내 관측 79)
        const Event* p_start = first(on.evs, "STARTED");
        CHECK(p_start && p_start->box == kP, "on: P's STARTED");
        bool closed = false;
        if (p_start) {
            const auto seq = std::get<graph::LoiteringData>(p_start->payload).episode_seq;
            for (const auto& e : on.evs)
                if (std::strcmp(typeName(e), "ENDED") == 0 && std::get<graph::LoiteringData>(e.payload).episode_seq == seq)
                    closed = !std::get<graph::LoiteringData>(e.payload).observation_cut && frameOf(e.timestamp_ns) == 79;
        }
        CHECK(closed, "on: P's episode ends at its last in-radius observation (hold expired)");
        CHECK(on.sc.entered == 1, "on: only N is a screen subject (entered=%lld)", on.sc.entered);
        CHECK(on.subject_tracks.size() == 3, "P, B, N = 3 tracks (%zu)", on.subject_tracks.size());
    }

    bool sameEvents(const RunResult& a, const RunResult& b) {
        if (a.evs.size() != b.evs.size()) return false;
        for (std::size_t i = 0; i < a.evs.size(); ++i)
            if (line(a.evs[i]) != line(b.evs[i])) return false;
        return true;
    }
    bool samePlace(const graph::SpatioTemporalGraph::PlaceStats& a, const graph::SpatioTemporalGraph::PlaceStats& b) {
        return placeLine(a) == placeLine(b);
    }

    void testN() {
        std::printf("[N] close-up on the tv (50-95 %% of the tv, briefly 0.83 inside after entering)\n");
        const auto off = run(scenN(), false), on = run(scenN(), true), old = run(scenN(), true, -1.0f, -1.0f, 0.5f);
        printEvents("off", off);
        printEvents("on (default: no area limit)", on);
        printEvents("on, area ratio 0.5", old);
        CHECK(count(off.evs, "STARTED") == 1 && count(off.evs, "UNKNOWN") == 1, "off sanity: STARTED + UNKNOWN");
        CHECK(on.evs.empty(), "default: close-up suppressed (%zu events)", on.evs.size());
        CHECK(on.enter_frames == std::vector<int>{35} && on.sc.left == 0,
              "default: enter=%s left=%lld (the 0.83 frames 40-42 do not release)", frames(on.enter_frames).c_str(),
              on.sc.left);
        CHECK(on.subject_tracks.size() == 1, "one track (%zu)", on.subject_tracks.size());
        // 넓이 0.5 = 예전 판정: 50.2 % 이상이라 한 번도 화면 속이 아님 → 끔과 같은 이벤트
        CHECK(old.sc.entered == 0 && sameEvents(old, off), "ratio 0.5: as before (entered=%lld, same events=%d)",
              old.sc.entered, sameEvents(old, off));
        // place 의 screen 관계는 넓이 0.5 그대로 — 클로즈업은 place 로는 screen 이 아니다(라이브 trk 236 과 같음)
        CHECK(off.place.screen == 0 && samePlace(on.place, off.place) && samePlace(old.place, off.place),
              "place relations unchanged by the switch: off {%s} on {%s}", placeLine(off.place).c_str(),
              placeLine(on.place).c_str());
    }

    void testO() {
        std::printf("[O] real person in front of a tv, taller than it (not 90 %% inside) -> never suppressed\n");
        const auto off = run(scenO(), false), on = run(scenO(), true);
        printEvents("on", on);
        CHECK(count(off.evs, "STARTED") == 1 && count(off.evs, "UNKNOWN") == 1, "off sanity: STARTED + UNKNOWN");
        CHECK(on.sc.entered == 0 && sameEvents(on, off), "on: entered=%lld, same events as off=%d", on.sc.entered,
              sameEvents(on, off));
        CHECK(on.subject_tracks.size() == 1, "one track (%zu)", on.subject_tracks.size());
    }

    void testP() {
        std::printf("[P] real person 90 %%+ inside a large tv, bigger than half of it -> suppressed (accepted cost), "
                    "Fall still sent\n");
        const auto off = run(scenP(), false), on = run(scenP(), true), old = run(scenP(), true, -1.0f, -1.0f, 0.5f);
        printEvents("off", off);
        printEvents("on", on);
        CHECK(count(off.evs, "STARTED") >= 1 && count(off.evs, "FALL") == 1, "off sanity: STARTED, FALL");
        CHECK(on.enter_frames == std::vector<int>{35}, "on: suppressed from frame %s (want 35)",
              frames(on.enter_frames).c_str());
        const Event* s_on = first(on.evs, "STARTED");
        const Event* f_on = first(on.evs, "FALL");
        CHECK(f_on && (!s_on || s_on->judgedNs() > f_on->judgedNs()),
              "on: the standing episode's STARTED is held (first STARTED at %d)", s_on ? frameOf(s_on->judgedNs()) : -1);
        checkFallSame("P", off, on);
        CHECK(old.sc.entered == 0 && sameEvents(old, off), "ratio 0.5: not suppressed (entered=%lld, same events=%d)",
              old.sc.entered, sameEvents(old, off));
        CHECK(on.subject_tracks.size() == 1, "one track (%zu)", on.subject_tracks.size());
    }

    void testDefault() {
        std::printf("[Q] default Params = switch on; explicit off; place results never depend on the switch\n");
        const Params d{};
        CHECK(d.screen_suppress && d.screen_area_ratio == 0.0f && d.screen_enter_sec == 0.5f &&
                  d.screen_release_sec == 2.0f,
              "defaults: suppress=%d area=%.2f enter=%.2f release=%.2f", d.screen_suppress, d.screen_area_ratio,
              d.screen_enter_sec, d.screen_release_sec);
        int same_default = 0, differ_off = 0, same_place = 0, n = 0;
        for (const auto& s : allScenarios()) {
            ++n;
            const auto def = run(s, false, -1.0f, -1.0f, -1.0f, /*set_switch=*/false);   // Params 기본값 그대로
            const auto on = run(s, true), off = run(s, false);
            const bool same = sameEvents(def, on) && def.log == on.log;
            if (same) ++same_default;
            else std::printf("  default != explicit on: %s\n", s.name);
            if (!sameEvents(on, off)) ++differ_off;
            if (samePlace(def.place, off.place) && samePlace(on.place, off.place)) ++same_place;
            else std::printf("  place stats differ: %s off {%s} on {%s}\n", s.name, placeLine(off.place).c_str(),
                             placeLine(on.place).c_str());
            CHECK(countLines(off.log, "graph screen") == 0 && countLines(off.log, "screen suppress") == 0,
                  "%s: explicit off has no screen lines", s.name);
            CHECK(countLines(def.log, "graph: screen suppress ON (default;") == 1, "%s: default logs the ON line", s.name);
        }
        CHECK(same_default == n, "default == explicit on in %d / %d scenarios (events and log)", same_default, n);
        CHECK(same_place == n, "place stats equal for off / on / default in %d / %d scenarios", same_place, n);
        // 끔과 다른 시나리오가 실제로 있어야 위 비교가 의미 있다 (화면 속 주체가 있는 것들)
        CHECK(differ_off >= 12, "on differs from off in %d scenarios", differ_off);
    }
#endif

}

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--dump") == 0) return dump();
#ifdef SCREEN_BASELINE
    std::printf("SCREEN_BASELINE build: only --dump\n");
    return 2;
#else
    testA();
    testB();
    testC();
    testC2();
    testD();
    testE();
    testF();
    testG();
    testH();
    testI();
    testJ();
    testK();
    testL();
    testM();
    testN();
    testO();
    testP();
    testDefault();
    std::printf("\nscreen_check: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
#endif
}
