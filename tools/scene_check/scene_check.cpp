// 장면 동반 대상(Event.present / EventDTO.present) 자가 검증.
//
// 합성 Detection 을 SpatioTemporalGraph 에 직접 넣는다 — 카메라·모델·CUDA·서버 불필요.
// Re-ID 는 가짜 추출기(박스 x 위치 → one-hot)와 가짜 갤러리로 정체성을 결정적으로 만든다.
//
// 검증 항목:
//   1) 동반 대상 포함 + 정렬(등록 → unknown-N → 미해석, 같은 묶음은 track_id 오름차순) + 주체 제외
//   2) ghost(이번 프레임 미매칭) 제외, 3) 클래스 필터(가구 제외, 반려동물 포함), 4) 최소 hits
//   5) 상한(scene_max_objects), 0 = 끔
//   6) 트랙 소멸 후 판정(Loitering Ended / Transit ExitedFrame / 관측 단절 Ended)은 마지막 관측 시점 장면
//   7) UnknownDetected 는 present 비움, describe()(semantic_tag) 는 present 와 무관
//   8) (USE_GRPC) toDto/encode → EventDTO 파싱 round-trip
//   9) YOLO 클래스 흔들림(person → dog): Re-ID 비대상 클래스면 profile 빈 값 (proto 계약)
//
// 실행: ./scene_check   (실패 시 exit 1)

#include "graph/spatio_temporal_graph.hpp"

#ifdef USE_GRPC
#include "transmit/event_mapper.hpp"
#include "transmit/event_stamp.hpp"
#include "edge_event.pb.h"
#endif

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstdio>
#include <map>
#include <optional>
#include <string>
#include <vector>

using namespace edge;
using graph::Event;
using graph::EventType;
using graph::SceneObject;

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

    // COCO
    constexpr int kPerson = 0, kDog = 16, kCouch = 57;

    inference::Detection det(int x, int y, int w, int h, int cls = kPerson) {
        inference::Detection d{};
        d.box = cv::Rect(x, y, w, h);
        d.confidence = 0.9f;
        d.class_id = cls;
        return d;
    }

    // ---- 가짜 Re-ID: 박스 x / 100 → 16-d one-hot ----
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

    // 등록 프로필(known) 과 addUnknown 으로 생긴 unknown-N 을 bucket 으로 구분.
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

    graph::SpatioTemporalGraph::Params baseParams() {
        graph::SpatioTemporalGraph::Params p;
        p.tracker.max_missed = 3;
        p.loiter_dwell_sec = 1000.0f;   // 기본은 Loitering 끔 (시나리오별로 켬)
        p.settle_sec = 0.2f;
        p.reid.min_hits = 1;
        p.reid.samples = 1;
        p.reid.sample_interval_sec = 0.0f;
        p.reid.max_per_frame = 16;
        p.reid.skip_border = false;
        return p;
    }

    std::vector<int> ids(const std::vector<SceneObject>& v) {
        std::vector<int> out;
        for (const auto& o : v) out.push_back(o.track_id);
        return out;
    }

    std::string str(const std::vector<int>& v) {
        std::string s = "[";
        for (std::size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + std::to_string(v[i]);
        return s + "]";
    }

    const Event* find(const std::vector<Event>& evs, EventType t, int track_id) {
        for (const auto& e : evs) if (e.type == t && e.track_id == track_id) return &e;
        return nullptr;
    }

    // ================= 1~5, 7: 판정 프레임 스냅샷 (Fall) =================
    //
    // A  = 주체(person, 서 있다 넘어짐)            → unknown-1 (UnknownDetected)
    // K  = person, 등록 프로필 bucket             → profile-dad (known)
    // U  = person                                → unknown-2
    // P  = person, 박스가 Re-ID 최소 크기 미달      → 미해석 (profile 빈 값)
    // D  = dog (Re-ID 비대상)                      → 미해석
    // C  = couch (event_classes 밖)               → 제외
    // G  = person, 낙하 프레임에만 미검출           → ghost 제외
    // N  = person, 낙하 직전 프레임에 등장 (hits 2) → 최소 hits 미달 제외
    struct FallScenario {
        std::vector<Event> all;          // 전체 이벤트
        std::map<char, int> tid;         // 이름 → track_id
    };

    FallScenario runFall(int scene_max) {
        auto p = baseParams();
        p.scene_max_objects = scene_max;
        FakeExtractor ex;
        FakeGallery gal;
        gal.by_bucket[4] = graph::ProfileMatch{"profile-dad", 0.99f, true};   // K 의 x=400..499
        graph::SpatioTemporalGraph g(kW, kH, p, &ex, &gal);
        const cv::Mat frame(kH, kW, CV_8UC3, cv::Scalar(0, 0, 0));

        FallScenario s;
        std::uint64_t ts = kStep;
        auto step = [&](const cv::Rect& a, bool with_g, bool with_n) {
            std::vector<inference::Detection> d;
            d.push_back(det(a.x, a.y, a.width, a.height));        // A
            d.push_back(det(400, 100, 100, 250));                 // K
            d.push_back(det(700, 100, 100, 250));                 // U
            d.push_back(det(1100, 500, 20, 40));                  // P (너무 작음)
            d.push_back(det(900, 500, 120, 80, kDog));            // D
            d.push_back(det(200, 450, 300, 150, kCouch));         // C
            if (with_g) d.push_back(det(1150, 100, 100, 250));    // G
            if (with_n) d.push_back(det(550, 400, 60, 150));      // N
            auto evs = g.update(d, ts, frame);
            const char names[] = {'A', 'K', 'U', 'P', 'D', 'C'};
            for (int i = 0; i < 6; ++i) s.tid[names[i]] = d[i].track_id;
            std::size_t k = 6;
            if (with_g) s.tid['G'] = d[k++].track_id;
            if (with_n) s.tid['N'] = d[k++].track_id;
            for (auto& e : evs) s.all.push_back(std::move(e));
            ts += kStep;
        };

        for (int i = 0; i < 6; ++i) step(cv::Rect(100, 100, 100, 250), true, false);  // 서 있음
        step(cv::Rect(75, 180, 150, 180), true, true);    // 무너지는 중 (N 등장, hits 1)
        step(cv::Rect(40, 260, 220, 110), false, true);   // 넘어짐: G 미검출(ghost), N hits 2
        return s;
    }

    void testSnapshot() {
        std::printf("[1-5,7] decision-frame snapshot (Fall)\n");
        const FallScenario s = runFall(16);
        const auto& t = s.tid;

        const Event* fall = find(s.all, EventType::Fall, t.at('A'));
        CHECK(fall != nullptr, "no Fall event for A");
        if (!fall) return;

        // 기대: 등록(K) → unknown(U) → 미해석(P, D: track_id 오름차순). A·C·G·N 제외.
        std::vector<int> want{t.at('K'), t.at('U')};
        std::vector<int> unresolved{t.at('P'), t.at('D')};
        std::sort(unresolved.begin(), unresolved.end());
        want.insert(want.end(), unresolved.begin(), unresolved.end());
        CHECK(ids(fall->present) == want, "present=%s want=%s",
              str(ids(fall->present)).c_str(), str(want).c_str());

        std::map<int, const SceneObject*> by_id;
        for (const auto& o : fall->present) by_id[o.track_id] = &o;
        CHECK(!by_id.count(t.at('A')), "subject must not be in present");
        CHECK(!by_id.count(t.at('G')), "ghost (missed this frame) must be excluded");
        CHECK(!by_id.count(t.at('C')), "couch (non event class) must be excluded");
        CHECK(!by_id.count(t.at('N')), "new track with hits<3 must be excluded");
        CHECK(by_id.count(t.at('D')), "dog (event class) must be included");

        if (by_id.count(t.at('K'))) {
            const auto& k = *by_id[t.at('K')];
            CHECK(k.profile_id == "profile-dad" && k.profile_known, "K profile=%s known=%d",
                  k.profile_id.c_str(), k.profile_known);
            CHECK(k.box == cv::Rect(400, 100, 100, 250) && k.class_id == kPerson, "K box/class");
        }
        if (by_id.count(t.at('U'))) {
            const auto& u = *by_id[t.at('U')];
            CHECK(!u.profile_id.empty() && u.profile_id.rfind("unknown-", 0) == 0 && !u.profile_known,
                  "U profile=%s known=%d", u.profile_id.c_str(), u.profile_known);
        }
        if (by_id.count(t.at('P'))) {
            const auto& pp = *by_id[t.at('P')];
            CHECK(pp.profile_id.empty() && !pp.profile_known, "P must be unresolved (profile=%s)",
                  pp.profile_id.c_str());
        }
        if (by_id.count(t.at('D'))) {
            const auto& d = *by_id[t.at('D')];
            CHECK(d.profile_id.empty() && d.class_id == kDog, "D profile=%s class=%d",
                  d.profile_id.c_str(), d.class_id);
        }
        // 주체 정체성은 기존 경로 그대로
        CHECK(fall->profile_id.rfind("unknown-", 0) == 0, "A profile=%s", fall->profile_id.c_str());

        // 7) UnknownDetected 는 present 비움
        int unknowns = 0;
        for (const auto& e : s.all) {
            if (e.type != EventType::UnknownDetected) continue;
            ++unknowns;
            CHECK(e.present.empty(), "UnknownDetected trk=%d present=%zu", e.track_id, e.present.size());
        }
        // A, U, G (frame 0) + N (등장 프레임, reid min_hits=1). K 는 등록 프로필 매칭, P/D 는 Re-ID 안 됨
        CHECK(unknowns == 4, "UnknownDetected count=%d want 4 (A, U, G, N)", unknowns);

        // 7) semantic_tag 불변: present 유무와 무관
        Event bare = *fall;
        bare.present.clear();
        CHECK(graph::describe(*fall) == graph::describe(bare), "describe() changed by present");
        std::printf("  fall present=%s tag=\"%s\"\n", str(ids(fall->present)).c_str(),
                    graph::describe(*fall).c_str());

        // 5) 상한: 2 → 앞에서부터(등록, unknown)
        {
            const FallScenario c = runFall(2);
            const Event* f2 = find(c.all, EventType::Fall, c.tid.at('A'));
            CHECK(f2 && ids(f2->present) == (std::vector<int>{c.tid.at('K'), c.tid.at('U')}),
                  "cap=2 present=%s", f2 ? str(ids(f2->present)).c_str() : "-");
        }
        // 5) 0 = 끔
        {
            const FallScenario c = runFall(0);
            const Event* f0 = find(c.all, EventType::Fall, c.tid.at('A'));
            CHECK(f0 && f0->present.empty(), "cap=0 present=%zu", f0 ? f0->present.size() : 99);
        }
    }

    // ================= 6a: Loitering Ended (트랙 소멸) — 마지막 관측 시점 장면 =================
    //
    // A, B 정지 → 둘 다 Loitering Started. 프레임 L 이 A·B 의 마지막 관측. 그 뒤 C 등장.
    // A 는 max_missed(3) 초과 후 소멸 → Ended. 그 시점 화면엔 C(hits≥3)만 있지만 present 는 {B} 여야 한다.
    void testLoiterEnded() {
        std::printf("[6a] Loitering Ended after track loss uses last-observation scene\n");
        auto p = baseParams();
        p.loiter_dwell_sec = 0.5f;
        graph::SpatioTemporalGraph g(kW, kH, p);   // Re-ID 없음 → 전부 미해석

        std::vector<Event> all;
        std::uint64_t ts = kStep, last_ts = 0;
        int a = -1, b = -1, c = -1;
        for (int i = 0; i < 10; ++i) {
            std::vector<inference::Detection> d{det(100, 100, 100, 250), det(600, 100, 100, 250)};
            for (auto& e : g.update(d, ts)) all.push_back(std::move(e));
            a = d[0].track_id; b = d[1].track_id; last_ts = ts;
            ts += kStep;
        }
        for (int i = 0; i < 6; ++i) {   // A·B 사라짐, C 등장
            std::vector<inference::Detection> d{det(900, 100, 100, 250)};
            for (auto& e : g.update(d, ts)) all.push_back(std::move(e));
            c = d[0].track_id;
            ts += kStep;
        }

        const Event* started = nullptr;
        const Event* ended = nullptr;
        for (const auto& e : all) {
            if (e.type != EventType::Loitering || e.track_id != a) continue;
            const auto& ld = std::get<graph::LoiteringData>(e.payload);
            (ld.phase == graph::LoiterPhase::Started ? started : ended) = &e;
        }
        CHECK(started && ids(started->present) == std::vector<int>{b}, "A Started present=%s want=[%d]",
              started ? str(ids(started->present)).c_str() : "-", b);
        CHECK(ended != nullptr, "no Loitering Ended for A");
        if (ended) {
            CHECK(ended->timestamp_ns == last_ts, "Ended ts=%llu want last obs %llu",
                  (unsigned long long)ended->timestamp_ns, (unsigned long long)last_ts);
            CHECK(ids(ended->present) == std::vector<int>{b}, "A Ended present=%s want=[%d] (C=%d must not appear)",
                  str(ids(ended->present)).c_str(), b, c);
            if (!ended->present.empty())
                CHECK(ended->present[0].box == cv::Rect(600, 100, 100, 250), "B box at last observation");
        }
    }

    // ================= 6b: Transit ExitedFrame — 마지막 관측 시점 장면 =================
    // A: x=640 에 정착(입장 구간) → 왼쪽으로 걸어 경계(x≈0)에서 사라짐. B 는 A 의 마지막 관측까지 정지,
    // 이후 B 사라지고 C 등장. ExitedFrame present = {B}.
    void testExitedFrame() {
        std::printf("[6b] Transit ExitedFrame uses last-observation scene\n");
        auto p = baseParams();
        graph::SpatioTemporalGraph g(kW, kH, p);

        std::vector<Event> all;
        std::uint64_t ts = kStep, last_ts = 0;
        int a = -1, b = -1;
        int ax = 640;
        auto frameAB = [&]() {
            std::vector<inference::Detection> d{det(ax, 300, 100, 250), det(1000, 100, 100, 250)};
            for (auto& e : g.update(d, ts)) all.push_back(std::move(e));
            a = d[0].track_id; b = d[1].track_id; last_ts = ts;
            ts += kStep;
        };
        for (int i = 0; i < 6; ++i) frameAB();          // 정착
        while (ax > 0) { ax = std::max(0, ax - 40); frameAB(); }   // 경계까지 이동
        for (int i = 0; i < 6; ++i) {
            std::vector<inference::Detection> d{det(500, 100, 100, 250)};   // C
            for (auto& e : g.update(d, ts)) all.push_back(std::move(e));
            ts += kStep;
        }

        const Event* ex = nullptr;
        for (const auto& e : all)
            if (e.type == EventType::Transit && e.track_id == a &&
                std::get<graph::TransitData>(e.payload).end == graph::TransitEnd::ExitedFrame) ex = &e;
        CHECK(ex != nullptr, "no Transit ExitedFrame for A");
        if (ex) {
            CHECK(ex->timestamp_ns == last_ts, "ExitedFrame ts != last observation");
            CHECK(ids(ex->present) == std::vector<int>{b}, "ExitedFrame present=%s want=[%d]",
                  str(ids(ex->present)).c_str(), b);
        }
    }

    // ================= 6c: endObservation (관측 단절 Ended) =================
    void testEndObservation() {
        std::printf("[6c] endObservation Ended uses last-observation scene\n");
        auto p = baseParams();
        p.loiter_dwell_sec = 0.5f;
        graph::SpatioTemporalGraph g(kW, kH, p);
        std::uint64_t ts = kStep;
        int a = -1, b = -1;
        for (int i = 0; i < 10; ++i) {
            std::vector<inference::Detection> d{det(100, 100, 100, 250), det(600, 100, 100, 250)};
            g.update(d, ts);
            a = d[0].track_id; b = d[1].track_id;
            ts += kStep;
        }
        const auto ended = g.endObservation();
        const Event* ea = find(ended, EventType::Loitering, a);
        CHECK(ea != nullptr, "no observation-cut Ended for A");
        if (ea) {
            CHECK(std::get<graph::LoiteringData>(ea->payload).observation_cut, "observation_cut flag");
            CHECK(ids(ea->present) == std::vector<int>{b}, "cut Ended present=%s want=[%d]",
                  str(ids(ea->present)).c_str(), b);
        }
    }

    // ================= 9: 클래스 흔들림 — Re-ID 비대상 클래스면 profile 빈 값 =================
    // X: person 으로 등장해 unknown-N 으로 해석된 뒤 YOLO 클래스가 dog 로 바뀜(같은 박스).
    // Y: person 정지 → Loitering Started. Y 의 present 에 X 는 class 16, profile 빈 값이어야 한다.
    void testClassFlip() {
        std::printf("[9] class flip: non Re-ID class carries no profile\n");
        auto p = baseParams();
        p.loiter_dwell_sec = 0.5f;
        FakeExtractor ex;
        FakeGallery gal;
        graph::SpatioTemporalGraph g(kW, kH, p, &ex, &gal);
        const cv::Mat frame(kH, kW, CV_8UC3, cv::Scalar(0, 0, 0));
        std::vector<Event> all;
        std::uint64_t ts = kStep;
        int x = -1, y = -1;
        for (int i = 0; i < 10; ++i) {
            std::vector<inference::Detection> d{det(100, 100, 100, 250, i < 2 ? kPerson : kDog),
                                                det(600, 100, 100, 250)};
            for (auto& e : g.update(d, ts, frame)) all.push_back(std::move(e));
            x = d[0].track_id; y = d[1].track_id;
            ts += kStep;
        }
        const Event* ys = find(all, EventType::Loitering, y);
        CHECK(ys && ys->present.size() == 1, "Y present size=%zu", ys ? ys->present.size() : 99);
        if (ys && ys->present.size() == 1) {
            const auto& o = ys->present[0];
            CHECK(o.track_id == x && o.class_id == kDog && o.profile_id.empty() && !o.profile_known,
                  "X trk=%d class=%d profile=%s", o.track_id, o.class_id, o.profile_id.c_str());
        }
    }

#ifdef USE_GRPC
    // ================= 8: toDto / encode round-trip =================
    void testMapper() {
        std::printf("[8] toDto/encode round-trip\n");
        const FallScenario s = runFall(16);
        const Event* fall = find(s.all, EventType::Fall, s.tid.at('A'));
        CHECK(fall != nullptr, "no Fall event");
        if (!fall) return;
        Event ev = *fall;
        ev.frame_width = kW;
        ev.frame_height = kH;

        transmit::EventStamp st{"cam-1-1700000000000-7", 1700000000123LL, "cam-1-1700000000000"};
        const std::string bytes = transmit::encode(ev, "cam-1", st);
        edge::event::v1::EventDTO dto;
        CHECK(dto.ParseFromString(bytes), "parse failed");
        CHECK(dto.present_size() == static_cast<int>(ev.present.size()), "present_size=%d want=%zu",
              dto.present_size(), ev.present.size());
        for (int i = 0; i < dto.present_size() && i < static_cast<int>(ev.present.size()); ++i) {
            const auto& w = dto.present(i);
            const auto& o = ev.present[i];
            CHECK(w.track_id() == o.track_id && w.class_id() == o.class_id &&
                  w.box().x() == o.box.x && w.box().y() == o.box.y &&
                  w.box().width() == o.box.width && w.box().height() == o.box.height &&
                  w.profile_id() == o.profile_id && w.profile_known() == o.profile_known,
                  "present[%d] mismatch (trk %d vs %d)", i, w.track_id(), o.track_id);
        }
        // 주체 필드·태그는 기존과 같음
        CHECK(dto.track_id() == ev.track_id && dto.profile_id() == ev.profile_id, "subject fields");
        CHECK(dto.semantic_tag() == graph::describe(ev), "semantic_tag");
        // 재인코딩이 바이트 단위로 같다 (재전송 동일성)
        CHECK(transmit::encode(ev, "cam-1", st) == bytes, "encode not deterministic");

        // 빈 present → 필드 없음 (구 엣지와 같은 wire 크기)
        Event bare = ev;
        bare.present.clear();
        const std::string bare_bytes = transmit::encode(bare, "cam-1", st);
        edge::event::v1::EventDTO dto2;
        CHECK(dto2.ParseFromString(bare_bytes) && dto2.present_size() == 0, "empty present");
        std::printf("  EventDTO bytes: with present(%zu)=%zu, without=%zu -> +%zu B\n",
                    ev.present.size(), bytes.size(), bare_bytes.size(), bytes.size() - bare_bytes.size());
    }
#endif

}  // namespace

int main() {
    spdlog::set_level(spdlog::level::warn);   // graph info 로그 숨김
    testSnapshot();
    testLoiterEnded();
    testExitedFrame();
    testEndObservation();
    testClassFlip();
#ifdef USE_GRPC
    testMapper();
#else
    std::printf("[8] skipped (USE_GRPC=OFF)\n");
#endif
    std::printf("\nscene_check: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
