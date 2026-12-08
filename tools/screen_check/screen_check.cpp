// 화면 속 주체 억제(GRAPH_SCREEN_SUPPRESS, Params::screen_suppress) 자가 검증.
//
// 합성 Detection(tv + 사람)을 SpatioTemporalGraph 에 직접 넣는다 — 카메라·모델·CUDA·서버 불필요.
// Re-ID 는 가짜 추출기(박스 x / 100 → one-hot)·가짜 갤러리(scene_check 와 같은 방식). 10 fps.
//
//   ./screen_check          # 모든 검사 통과해야 exit 0
//   ./screen_check --dump   # 스위치 끔으로 시나리오를 돌려 이벤트·debug 로그를 찍는다(동결본 빌드와 diff 용)
//
// 동결본 비교: 같은 파일을 -DSCREEN_BASELINE 으로 동결본(626fccb) 소스에 대고 빌드해 --dump 출력을 diff 한다
// (끔 = 이벤트·순서·시각·로그가 동결본과 같아야 한다). BASELINE 빌드는 새 필드를 건드리지 않는다.
//
// 검사 항목 (스위치 켬, 기본 enter 0.5 s / release 2 s):
//   A) tv 안의 작은 사람이 8 s 서 있다 사라짐 → 이벤트 0 (끔: STARTED · UnknownDetected · ENDED)
//   B) tv 와 겹치지만 안에 들지 않는 실제 사람 → STARTED · UnknownDetected 그대로, 화면 속 사람은 동반에서 빠짐
//   C) 화면 속에서 걸어 나와 다른 자리에 앉음 → 옛 자리 STARTED 없음, Transit · 새 자리 STARTED 는 끔과 같은 프레임,
//      UnknownDetected 는 풀린 뒤
//   C2) 같은 자리에서 박스가 커져 화면 판정이 끝남(클로즈업) → 미룬 STARTED 가 풀리는 프레임에 같은 구간으로 나감
//   D) STARTED 뒤에 tv 가 나타나 화면 속이 됨 → episode 는 그대로 닫힌다(소멸 ENDED / 관측 단절 ENDED), 끔과 같음
//   E) tv 안에서 넘어짐 → Fall 없음 (끔: Fall)
//   F) tv(오른쪽 변에 닿음) 안에서 오른쪽 끝으로 걸어가 사라짐 → ExitedFrame 없음 (끔: ExitedFrame)
//   G) 시작 직후 tv 와 화면 속 사람이 함께 나타남(기본 Re-ID 정책) → UnknownDetected 없음
//   H) 평활: 화면 판정이 한 프레임 끊겨도 화면 속 유지, 들어가기 전의 짧은 끊김도 이어짐 / enter·release 0 = 판정 그대로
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
    constexpr int kPerson = 0, kTv = 62;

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

    // 운영 기본값에 가깝게 (loiter 3 s, settle 1 s, min_seen 1.5 s, merge 10 s, tracker 유지 2 s).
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
        std::string log;   // debug 로그 ("%l %v")
#ifndef SCREEN_BASELINE
        graph::SpatioTemporalGraph::ScreenStats sc;
#endif
    };

    RunResult run(const Scenario& s, bool screen_on, float enter = -1.0f, float release = -1.0f) {
        Params p = baseParams();
        if (s.default_reid) p.reid = graph::SpatioTemporalGraph::ReIdPolicy{};
#ifndef SCREEN_BASELINE
        p.screen_suppress = screen_on;
        if (enter >= 0.0f) p.screen_enter_sec = enter;
        if (release >= 0.0f) p.screen_release_sec = release;
#else
        (void)screen_on;
        (void)enter;
        (void)release;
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
            }
            if (s.end_observation)
                for (auto& e : g.endObservation()) r.evs.push_back(std::move(e));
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

    std::string line(const Event& e) {
        char buf[512];
        std::string extra;
        if (e.type == EventType::Loitering) {
            const auto& d = std::get<graph::LoiteringData>(e.payload);
            std::snprintf(buf, sizeof buf, " seq=%llu dwell=%.2f cut=%d start=%llu", (unsigned long long)d.episode_seq,
                          d.dwell_sec, d.observation_cut, (unsigned long long)d.episode_start_ns);
            extra = buf;
        }
        std::string present;
        for (const auto& o : e.present) present += std::to_string(o.track_id) + "/" + o.profile_id + " ";
        std::snprintf(buf, sizeof buf, "%s trk=%d cls=%d ts=%llu judged=%llu box=%d,%d,%dx%d profile=%s known=%d present=[%s]",
                      typeName(e), e.track_id, e.class_id, (unsigned long long)e.timestamp_ns,
                      (unsigned long long)e.judgedNs(), e.box.x, e.box.y, e.box.width, e.box.height, e.profile_id.c_str(),
                      e.profile_known, present.c_str());
        return std::string(buf) + extra + " tag=\"" + graph::describe(e) + "\"";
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
    const cv::Rect kTv2(700, 50, 500, 400);       // E: 넘어짐용 큰 tv (가장자리에 안 닿음)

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
    // E: 큰 tv 안에서 서 있다 넘어짐 (직립 → 사이 2 프레임 → 누움)
    Scenario scenE() {
        return {"E falls inside the tv", 90, [](int i) {
                    static const cv::Rect seq[] = {{900, 80, 80, 200},  {895, 110, 90, 180}, {885, 150, 110, 150},
                                                   {875, 200, 130, 120}, {865, 250, 160, 100}, {860, 280, 180, 90}};
                    if (i < 30) return withTv({}, kTv2);
                    const int k = i < 60 ? 0 : std::min(5, i - 59);
                    return withTv({det(seq[k])}, kTv2);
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

    std::vector<Scenario> allScenarios() {
        return {scenA(), scenB(), scenC(), scenC2(), scenD(), scenD2(), scenE(), scenF(), scenG(), scenH(33), scenH(45)};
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
            std::printf("--- log\n%s", normalizeLog(r.log).c_str());
        }
        return 0;
    }

#ifndef SCREEN_BASELINE
    void printEvents(const char* tag, const RunResult& r) {
        std::printf("  %s:\n", tag);
        for (const auto& e : r.evs) std::printf("    %s\n", line(e).c_str());
        std::printf("    screen entered=%lld left=%lld held(loiter=%lld transit=%lld) dropped(exited=%lld fall=%lld) "
                    "reid_skipped=%lld\n", r.sc.entered, r.sc.left, r.sc.loiter_held, r.sc.transit_held,
                    r.sc.exited_dropped, r.sc.fall_dropped, r.sc.reid_skipped);
    }

    // 로그에서 "screen trk=N ON/OFF" 프레임 — 해당 줄이 나온 update 의 프레임을 알 수 없으므로 상태 계측으로 본다
    void testA() {
        std::printf("[A] contained small person on the tv -> no events\n");
        const auto off = run(scenA(), false), on = run(scenA(), true);
        printEvents("off", off);
        printEvents("on", on);
        CHECK(count(off.evs, "STARTED") == 1 && count(off.evs, "ENDED") == 1 && count(off.evs, "UNKNOWN") == 1,
              "off must have STARTED/ENDED/UNKNOWN (scenario sanity), got %zu events", off.evs.size());
        CHECK(on.evs.empty(), "on: %zu events", on.evs.size());
        CHECK(on.sc.entered == 1 && on.sc.left == 0, "entered=%lld left=%lld", on.sc.entered, on.sc.left);
        CHECK(on.sc.loiter_held == 1, "loiter_held=%lld (once per segment)", on.sc.loiter_held);
        CHECK(on.sc.reid_skipped >= 1, "reid_skipped=%lld", on.sc.reid_skipped);
        CHECK(off.sc.entered == 0 && off.sc.reid_skipped == 0, "off must not touch screen state");
        CHECK(on.log.find("graph: screen trk=") != std::string::npos, "debug line on entering");
        CHECK(off.log.find("graph: screen trk=") == std::string::npos, "off: no screen state lines");
    }

    void testB() {
        std::printf("[B] real person overlapping the tv (not contained) -> events as before\n");
        const auto off = run(scenB(), false), on = run(scenB(), true);
        printEvents("on", on);
        // 실제 사람 = box.x 820 의 트랙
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
        CHECK(on.sc.left == 1, "released once (left=%lld)", on.sc.left);
        // 새 자리 STARTED · Transit Settled 는 끔과 같은 프레임·시각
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
        // ENDED: 끔은 옛 자리(보류 → 다른 자리) + 새 자리(관측 단절) 2개, 켬은 새 자리 1개(관측 단절)
        CHECK(count(on.evs, "ENDED") == 1 && first(on.evs, "ENDED") &&
                  std::get<graph::LoiteringData>(first(on.evs, "ENDED")->payload).observation_cut,
              "on: one ENDED (observation cut of the new episode)");
        // UnknownDetected 는 풀린 뒤 (화면 속에 있던 동안은 Re-ID 를 건너뜀)
        const Event* u_on = first(on.evs, "UNKNOWN");
        const Event* u_off = first(off.evs, "UNKNOWN");
        CHECK(u_on && u_off && u_on->judgedNs() > u_off->judgedNs(), "UNKNOWN on=%d off=%d",
              u_on ? frameOf(u_on->judgedNs()) : -1, u_off ? frameOf(u_off->judgedNs()) : -1);
        // 화면 아님 첫 프레임 75(박스가 tv 밖으로 10 % 넘게) + release 2 s = 95 에 풀리고, Re-ID 재시도 간격(0.5 s) 안에 해석
        CHECK(u_on && frameOf(u_on->judgedNs()) >= 95 && frameOf(u_on->judgedNs()) <= 95 + 6,
              "UNKNOWN frame %d (release 95 + sample interval)", u_on ? frameOf(u_on->judgedNs()) : -1);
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
            // 화면 아님 첫 프레임 77 (k=8: tv 안 0.89) + release 2 s = 97
            CHECK(frameOf(s_on->judgedNs()) == 97, "held STARTED at frame %d (want 97 = release)",
                  frameOf(s_on->judgedNs()));
            CHECK(frameOf(s_off->judgedNs()) == 60, "off STARTED at frame %d (want 60)", frameOf(s_off->judgedNs()));
            CHECK(std::fabs(d_on.dwell_sec - 6.7f) < 0.05f, "dwell %.2f", d_on.dwell_sec);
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
            // 끔과 같은 이벤트·순서·시각 (이 시나리오는 화면 속이 된 뒤 낼 것이 없다)
            bool same = off.evs.size() == on.evs.size();
            for (std::size_t i = 0; same && i < off.evs.size(); ++i) same = line(off.evs[i]) == line(on.evs[i]);
            CHECK(same, "%s: on == off", sc.name);
        }
    }

    void testE() {
        std::printf("[E] falls inside the tv -> no Fall\n");
        const auto off = run(scenE(), false), on = run(scenE(), true);
        printEvents("off", off);
        printEvents("on", on);
        CHECK(count(off.evs, "FALL") == 1, "off sanity: Fall (got %d)", count(off.evs, "FALL"));
        CHECK(count(on.evs, "FALL") == 0 && on.sc.fall_dropped == 1, "on: Fall dropped (%d, dropped=%lld)",
              count(on.evs, "FALL"), on.sc.fall_dropped);
        CHECK(on.evs.empty(), "on: no events at all (%zu)", on.evs.size());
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
        std::printf("[H] smoothing: one odd frame neither releases nor restarts entering; 0/0 follows each frame\n");
        {   // 화면 속(on) 이 된 뒤(45) 한 프레임 튐 → 그대로
            const auto on = run(scenH(45), true);
            CHECK(on.sc.entered == 1 && on.sc.left == 0 && on.evs.empty(), "after enter: entered=%lld left=%lld events=%zu",
                  on.sc.entered, on.sc.left, on.evs.size());
        }
        {   // 화면 속이 되기 전(33 — 30 에 나타남, 들어감은 35) 한 프레임 튐: 끊김이 enter 보다 짧아 구간이 이어진다
            const auto on = run(scenH(33), true);
            CHECK(on.sc.entered == 1 && on.evs.empty(), "before enter: entered=%lld events=%zu", on.sc.entered,
                  on.evs.size());
        }
        {   // enter 0 · release 0: 판정 그대로 (튀는 프레임에 풀리고 다음 프레임에 다시)
            const auto on = run(scenH(45), true, 0.0f, 0.0f);
            CHECK(on.sc.entered == 2 && on.sc.left == 1, "enter=0 release=0: entered=%lld left=%lld", on.sc.entered,
                  on.sc.left);
        }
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
    std::printf("\nscreen_check: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
#endif
}
