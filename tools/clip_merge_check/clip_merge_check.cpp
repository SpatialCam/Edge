// 클립 병합 자가 검증 (post-freeze D): 합성 패킷(30 fps, GOP 1 s) → ClipRecorder → 완성 클립과 extra_event_ids.
// 카메라·GStreamer·서버 불필요.
//   a) 꺼짐(기본): 같은 순간 이벤트 2건 → 클립 2개 (지금 동작 그대로)
//   b) 켬: 판정 차 ≤ tol → 클립 1개 + extra 1, 끝은 늦은 쪽
//   c) 켬(tol 1 s): 판정 차 > tol → 따로
//   d) 켬: 상한(merge_max_extra) 넘으면 새 세션
//   e) 켬: 끝 + tol 도 이미 지난 늦은 요청(already_past)은 바로 혼자 마감
//   f) 켬: 합쳐진 요청은 requested 에 세고 completed 에는 세지 않음, merged 카운터
//   g) 켬(tol 1 s): 연쇄 요청은 세션에 든 요청 중 가장 가까운 판정과 비교 → 폭 상한(merge_max_span_ns) 안에서 이어 붙음
//   h) 켬, tol 0: 같은 창만 합침, flush 마감에서도 extra 유지
//   i) 요청별 PRE(ClipRequest.pre_ns, post-freeze V5 — Loitering STARTED 3 s, 병합 끔): 그 요청만 시작이 늦고, 없으면 Params.pre_ns
//   j) post-freeze V5 D(판정 시각 기준·합집합 창·끝 + tol 대기, tol 2.5 s, C 켬): 같은 도착의 SETTLED+STARTED → 1 클립(시작 = SETTLED
//      PRE 8 s, 끝 = STARTED, 대표 = STARTED), STARTED+Fall 같은 순간 → 1 클립(시작 = Fall PRE 8 s, 대표 = Fall), 두 사람이 1.7 s 차로
//      나감(EXITED, 소멸 2 s 뒤 요청) → 1 클립, 판정 차 2.6 s → 따로, 혼자인 클립의 마감은 끝 + tol(내용은 끝까지), 기본 tol 2.5 s
//   k) S1: 병합 대기 중 flush·입력 재시작·stall(tick) 마감 — 패킷이 끝까지 있으면 truncated 아님(끝 뒤는 잘라냄),
//      끝 전에 닫히면 truncated, 병합 끔에서 끝 전 flush 도 truncated(그대로)
//   l) S3(ClipRequest.track_id): 다른 트랙 + 둘 다 keyframe → 따로(각자 자기 keyframe), 다른 트랙 + 한쪽만 keyframe → 1 클립
//      (있는 쪽이 대표, 누가 먼저 왔든), 같은 트랙·트랙 모름 → 예전 규칙 그대로, 막힌 세션을 건너뛰고 같은 트랙 세션에 합침,
//      keyframe 없는 요청은 같은 트랙 세션 우선(없거나 tol 밖·상한이면 조건을 채우는 첫 세션)
//   m) 리뷰 후속(N3–N6·N8): 대표가 바뀐 뒤 wall 환산이 새 대표 기준으로 일관, 연장된 세션은 첫 끝 + 2 × tol 안에 마감,
//      대기 중 flush·tick·재시작 마감은 끝 뒤 패킷을 잘라냄, 링이 짧아 앞을 못 덧붙이면 truncated, 같은 id 재요청은
//      extra·merged 로 세지 않음(상한이 찬 세션이어도 새 세션을 열지 않음), 대표가 바뀐 뒤의 요청들(비교 기준 = 가장 가까운 판정)
//   o) 병합 규칙(사용자 결정 12-04): 가장 가까운 판정과 tol 안 + 세션 판정 폭 ≤ merge_max_span_ns(기본 5 s).
//      12/3 1번 01:24:46 재현(같은 트랙 SETTLED 48.0 → SETTLED 50.3 → STARTED 52.3: 1 클립, 끝 = STARTED 판정 + POST 4),
//      폭 상한에서 끊김(가장 가까운 것과 0.4 s 여도), 더 이른 판정이 늦게 와도 가장 가까운 것 기준, 폭 < tol 이면 폭이 허용 차
//   n) 요청별 POST(ClipRequest.post_ns — Fall 5 s, CLIP_POST_FALL_SEC): 그 요청만 끝이 늦고 없으면 Params.post_ns, 병합되면
//      세션 끝 = 가장 늦은 (판정 + 자기 POST), 병합 대기는 그 끝 + tol 까지(그 사이 늦게 온 요청이 붙음), 이미 지난 요청은
//      자기 끝에서 잘라 바로 마감. 종류별 창(clipWindowFor)과 링 window(clipRingWindowSec: 가장 긴 PRE·POST 기준)
#include "clip/clip_recorder.hpp"
#include "clip/clip_window.hpp"

#include <spdlog/spdlog.h>

#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

using namespace edge;

namespace {
    int g_pass = 0, g_fail = 0;
#define CHECK(cond, ...)                                       \
    do {                                                       \
        if (cond) { ++g_pass; std::printf("  [ ok ] "); }      \
        else { ++g_fail; std::printf("  [FAIL] "); }           \
        std::printf(__VA_ARGS__);                              \
        std::printf("\n");                                     \
    } while (0)

    constexpr std::uint64_t kSec = 1'000'000'000ULL;
    constexpr std::uint64_t kFrame = kSec / 30;

    struct Rig {
        std::vector<clip::RawClip> done;
        clip::ClipRecorder rec;
        std::uint64_t t = 0;   // 다음 패킷 PTS
        explicit Rig(clip::ClipRecorder::Params p)
            : rec(p, [this](clip::RawClip&& c) { done.push_back(std::move(c)); }) {}
        void feedUntil(std::uint64_t until) {
            for (; t <= until; t += kFrame) {
                capture::EncodedPacket pk;
                pk.data.assign(100, 0x11);
                pk.pts_steady_ns = t;
                pk.duration_ns = kFrame;
                pk.keyframe = (t % kSec) < kFrame;   // GOP 1 s
                rec.onPacket(std::move(pk));
            }
        }
    };

    clip::ClipRecorder::Params params(bool merge) {
        clip::ClipRecorder::Params p;
        p.pre_ns = 8 * kSec;
        p.post_ns = 2 * kSec;
        p.ring.window_ns = 30 * kSec;
        p.merge = merge;
        return p;
    }
    clip::ClipRequest req(const std::string& id, double ev_s, double judged_s) {
        clip::ClipRequest r;
        r.event_id = id;
        r.event_ts_ns = static_cast<std::uint64_t>(ev_s * kSec);
        r.judged_ts_ns = static_cast<std::uint64_t>(judged_s * kSec);
        r.event_wall_ms = 1'700'000'000'000LL + static_cast<std::int64_t>(ev_s * 1000);
        return r;
    }
    double endSec(const clip::RawClip& c) { return c.end_ns() / 1e9; }
}

int main() {
    spdlog::set_level(spdlog::level::warn);
    std::printf("[a] merge off (default): two same-moment events -> two clips\n");
    {
        Rig r(params(false));
        CHECK(!clip::ClipRecorder::Params{}.merge, "a: default Params.merge is off");
        r.feedUntil(20 * kSec);
        r.rec.request(req("started", 16.5, 20.0));   // STARTED: 판정 − 3.5 s
        r.rec.request(req("settled", 16.5, 18.0));   // 같은 구간 Transit Settled: 판정 − 1.5 s
        r.feedUntil(25 * kSec);
        CHECK(r.done.size() == 2 && r.done[0].extra_event_ids.empty() && r.done[1].extra_event_ids.empty(),
              "a: %zu clips, no extra ids", r.done.size());
    }
    std::printf("[b] merge on: windows within tol -> one clip, extra id, end = later\n");
    {
        Rig r(params(true));
        r.feedUntil(20 * kSec);
        // 창: started [8.5, 22.0], settled [8.5, 20.0] → 끝 차 2.0 s > tol 1 s → 합치지 않음 (아래 c 에서 확인)
        // 같은 순간 Fall + Loitering 등: [9.0, 21.0] vs [9.3, 21.6] → 합침
        r.rec.request(req("fall", 17.0, 19.0));
        r.rec.request(req("other", 17.3, 19.6));
        r.feedUntil(26 * kSec);
        const bool one = r.done.size() == 1;
        CHECK(one && r.done[0].req.event_id == "fall" && r.done[0].extra_event_ids == std::vector<std::string>{"other"},
              "b: %zu clip(s), primary '%s', extra %zu", r.done.size(), one ? r.done[0].req.event_id.c_str() : "-",
              one ? r.done[0].extra_event_ids.size() : 0);
        CHECK(one && endSec(r.done[0]) >= 21.6 - 0.04 && endSec(r.done[0]) <= 21.6 + 0.07,
              "b: merged clip ends at the later window end (%.2f s, want 21.6)", one ? endSec(r.done[0]) : -1.0);
        const auto st = r.rec.stats();
        CHECK(st.requested == 2 && st.completed == 1 && st.merged == 1,
              "b/f: requested %llu completed %llu merged %llu", (unsigned long long)st.requested,
              (unsigned long long)st.completed, (unsigned long long)st.merged);
    }
    std::printf("[c] merge on (tol 1 s): judged difference > tol -> separate clips\n");
    {
        auto p = params(true);
        p.merge_tol_ns = kSec;
        Rig r(p);
        r.feedUntil(20 * kSec);
        r.rec.request(req("started", 16.5, 20.0));   // 판정 20.0
        r.rec.request(req("settled", 16.5, 18.0));   // 판정 18.0 (차 2.0 s)
        r.rec.request(req("later", 21.2, 21.2));     // 판정 21.2 (started 와 1.2 s, settled 와 3.2 s)
        r.feedUntil(27 * kSec);
        CHECK(r.done.size() == 3, "c: %zu clips (want 3)", r.done.size());
    }
    std::printf("[d] merge on: more than merge_max_extra -> a new session\n");
    {
        auto p = params(true);
        p.merge_max_extra = 2;
        Rig r(p);
        r.feedUntil(20 * kSec);
        for (int i = 0; i < 4; ++i) r.rec.request(req("e" + std::to_string(i), 17.0, 19.0));
        r.feedUntil(25 * kSec);
        CHECK(r.done.size() == 2 && r.done[0].extra_event_ids.size() == 2 && r.done[1].extra_event_ids.empty(),
              "d: %zu clips, extras %zu / %zu (want 2 clips, 2 / 0)", r.done.size(),
              r.done.empty() ? 0 : r.done[0].extra_event_ids.size(),
              r.done.size() < 2 ? 0 : r.done[1].extra_event_ids.size());
    }
    std::printf("[e] merge on: a late request already past its end + tol closes alone\n");
    {
        Rig r(params(true));
        r.feedUntil(20 * kSec);
        r.rec.request(req("open", 17.0, 19.0));      // 열린 세션 [9, 21], 병합 대기 23.5 까지
        r.feedUntil(20.5 * kSec);
        r.rec.request(req("late", 12.0, 13.0));      // 끝 15.0 + tol 2.5 < 링 최신 20.5 → 바로 마감(판정 차 6 s 라 합칠 일도 없음)
        r.feedUntil(27 * kSec);
        bool late_alone = false;
        for (const auto& c : r.done) if (c.req.event_id == "late" && c.extra_event_ids.empty()) late_alone = true;
        CHECK(r.done.size() == 2 && late_alone && r.rec.stats().merged == 0,
              "e: %zu clips, late one on its own %d, merged %llu", r.done.size(), late_alone,
              (unsigned long long)r.rec.stats().merged);
    }
    std::printf("[g] merge on: chained requests compare with the nearest judged time, bounded by the span cap\n");
    for (const double span : {5.0, 2.0}) {
        auto p = params(true);
        p.merge_tol_ns = kSec;
        p.merge_max_span_ns = static_cast<std::uint64_t>(span * kSec);
        Rig r(p);
        r.feedUntil(20 * kSec);
        // 판정 19.0, 19.8, 20.6, 21.4 (각각 앞 것과 0.8 s 차, tol 1 s) → 끝 21.0 … 23.4.
        // 가장 가까운 요청 기준: 폭 상한 5 s 면 4건이 한 클립(끝 23.4). 상한 2 s 면 c3 은 폭 2.4 s 가 되어 새 세션
        // → c0+c1+c2(끝 22.6) / c3. (45f0a05 까지는 첫 요청 기준이라 c0+c1 / c2+c3 이었다)
        for (int i = 0; i < 4; ++i) r.rec.request(req("c" + std::to_string(i), 17.0, 19.0 + 0.8 * i));
        r.feedUntil(27 * kSec);
        double max_end = 0;
        std::size_t c0_extra = 99;
        for (const auto& c : r.done)
            if (c.req.event_id == "c0") { max_end = endSec(c); c0_extra = c.extra_event_ids.size(); }
        if (span > 2.0)
            CHECK(r.done.size() == 1 && c0_extra == 3 && max_end >= 23.4 - 0.04 && max_end <= 23.4 + 0.07,
                  "g: span cap 5 s -> %zu clip (want 1: c0..c3), c0 extras %zu, ends %.2f s (23.4)", r.done.size(), c0_extra,
                  max_end);
        else
            CHECK(r.done.size() == 2 && c0_extra == 2 && max_end <= 22.6 + 0.07,
                  "g: span cap 2 s -> %zu clips (want 2: c0+c1+c2, c3), c0 extras %zu, c0 clip ends %.2f s (<= 22.6 + 1 frame)",
                  r.done.size(), c0_extra, max_end);
    }
    std::printf("[h] merge on, tol 0: only identical windows merge; flush keeps extra ids\n");
    {
        auto p = params(true);
        p.merge_tol_ns = 0;
        Rig r(p);
        r.feedUntil(20 * kSec);
        r.rec.request(req("x", 17.0, 19.0));
        r.rec.request(req("y", 17.0, 19.0));   // 같은 창 → 합침
        r.rec.request(req("z", 17.0, 19.1));   // 0.1 s 차 → 따로
        r.rec.flush();                          // 종료 중 마감에서도 extra 유지
        bool kept = false;
        for (const auto& c : r.done)
            if (c.req.event_id == "x" && c.extra_event_ids == std::vector<std::string>{"y"} && c.truncated) kept = true;
        CHECK(r.done.size() == 2 && kept, "h: %zu clips (want 2), flushed merged clip keeps extra 'y' %d",
              r.done.size(), kept);
    }
    std::printf("[j] D: judged-time merge, union window, hold until end + tol (tol 2.5 s, C on)\n");
    {
        CHECK(clip::ClipRecorder::Params{}.merge_tol_ns == 2500 * kSec / 1000, "j: default merge tol 2.5 s");
        // trk: 주체 트랙(S3). 기본 -1(모름) = 트랙을 보지 않는 예전 규칙
        auto mk = [](const std::string& id, double ev, double judged, double pre, int prio, bool kf, int trk = -1) {
            auto r = req(id, ev, judged);
            if (pre > 0) r.pre_ns = static_cast<std::uint64_t>(pre * kSec);
            r.priority = prio;
            if (kf) r.keyframe_jpeg = "jpeg";
            r.track_id = trk;
            return r;
        };
        auto find = [](const std::vector<clip::RawClip>& v, const std::string& id) -> const clip::RawClip* {
            for (const auto& c : v) if (c.req.event_id == id) return &c;
            return nullptr;
        };
        {   // 같은 도착: 구간 시작 17.0 → SETTLED 판정 18.0(발생 16.5, PRE 8), STARTED 판정 20.0(발생 16.5, PRE 3)
            Rig r(params(true));
            r.feedUntil(18 * kSec);
            r.rec.request(mk("settled", 16.5, 18.0, 0, 1, true, 5));   // 같은 사람(트랙 5): 둘 다 keyframe 이어도 합침
            r.feedUntil(20 * kSec);   // SETTLED 의 끝(20.0) — 예전 규칙이면 여기서 마감
            r.rec.request(mk("started", 16.5, 20.0, 3.0, 2, true, 5));
            r.feedUntil(30 * kSec);
            const auto* c = find(r.done, "started");
            CHECK(r.done.size() == 1 && c && c->extra_event_ids == std::vector<std::string>{"settled"},
                  "j1 SETTLED+STARTED same arrival: %zu clip(s), primary STARTED (priority) with extra SETTLED %d",
                  r.done.size(), c != nullptr);
            CHECK(c && c->start_ns() / 1e9 <= 8.5 + 1e-6 && endSec(*c) >= 22.0 - 0.04 && endSec(*c) <= 22.0 + 0.07,
                  "j1: union window starts %.2f s (<= 8.5, SETTLED PRE 8) ends %.2f s (22.0, STARTED)",
                  c ? c->start_ns() / 1e9 : -1.0, c ? endSec(*c) : -1.0);
        }
        {   // 같은 순간: STARTED(PRE 3) 가 먼저, Fall(PRE 8) 이 0.5 s 뒤 → 시작은 Fall 쪽으로 앞당김, 대표 = Fall
            Rig r(params(true));
            r.feedUntil(20 * kSec);
            r.rec.request(mk("started", 16.5, 20.0, 3.0, 2, true));
            r.feedUntil(20.5 * kSec);
            r.rec.request(mk("fall", 18.5, 20.5, 0, 3, true));
            r.feedUntil(30 * kSec);
            const auto* c = find(r.done, "fall");
            CHECK(r.done.size() == 1 && c && c->extra_event_ids == std::vector<std::string>{"started"} &&
                      c->start_ns() / 1e9 <= 10.5 + 1e-6 && c->start_ns() / 1e9 >= 9.5 - 1e-6 &&
                      endSec(*c) >= 22.5 - 0.04 && endSec(*c) <= 22.5 + 0.07,
                  "j2 STARTED+Fall same moment: %zu clip(s), primary Fall %d, start %.2f s (Fall 10.5 -> keyframe), end %.2f s",
                  r.done.size(), c != nullptr, c ? c->start_ns() / 1e9 : -1.0, c ? endSec(*c) : -1.0);
        }
        {   // 두 사람이 잇달아 나감(12/3 4번 50 s): 마지막 관측 51.1 / 52.8 s, EXITED 는 발생 = 관측 − 1.5, 소멸(관측 + 2 s)에 요청
            // 트랙은 다르지만(4, 7) 트랙 소멸로 닫힌 EXITED 는 keyframe 이 없다(판정 프레임이 지금 프레임이 아님,
            // attachEventFrames) → S3 에서도 한 클립. keyframe 에 기대지 않는 시험이라 트랙만 명시했다.
            Rig r(params(true));
            r.feedUntil(53.1 * kSec);
            r.rec.request(mk("exitA", 49.6, 51.1, 0, 1, false, 4));   // 끝 53.1 = 지금 → 예전엔 바로 마감
            r.feedUntil(54.8 * kSec);
            r.rec.request(mk("exitB", 51.3, 52.8, 0, 1, false, 7));   // 판정 차 1.7 s
            r.feedUntil(62 * kSec);
            const auto* c = find(r.done, "exitA");
            CHECK(r.done.size() == 1 && c && c->extra_event_ids == std::vector<std::string>{"exitB"} &&
                      endSec(*c) >= 54.8 - 0.04 && endSec(*c) <= 54.8 + 0.07,
                  "j3 two people leave 1.7 s apart: %zu clip(s), extra exitB, end %.2f s (54.8)", r.done.size(),
                  c ? endSec(*c) : -1.0);
        }
        {   // 판정 차 2.6 s → 따로 (다른 사건을 묶는 범위의 경계)
            Rig r(params(true));
            r.feedUntil(20 * kSec);
            r.rec.request(mk("x", 17.0, 19.0, 0, 0, true));
            r.feedUntil(21.6 * kSec);
            r.rec.request(mk("y", 19.6, 21.6, 0, 0, true));
            r.feedUntil(30 * kSec);
            CHECK(r.done.size() == 2, "j4 judged 2.6 s apart: %zu clips (want 2)", r.done.size());
        }
        {   // 혼자인 클립: 끝 21.0 → 마감은 끝 + tol(23.5) 지난 첫 패킷, 내용은 21.0 까지
            Rig r(params(true));
            r.feedUntil(20 * kSec);
            r.rec.request(mk("solo", 17.0, 19.0, 0, 0, true));
            r.feedUntil(23.4 * kSec);
            const bool open_at_234 = r.done.empty();
            r.feedUntil(23.6 * kSec);
            CHECK(open_at_234 && r.done.size() == 1 && endSec(r.done[0]) <= 21.0 + 0.07,
                  "j5 lone clip held until end + tol: open at 23.4 s %d, closed by 23.6 s, content ends %.2f s (21.0)",
                  open_at_234, r.done.empty() ? -1.0 : endSec(r.done[0]));
        }
        {   // 대표: keyframe 없는 EXITED 가 먼저 열어도 keyframe 있는 쪽이 대표
            Rig r(params(true));
            r.feedUntil(20 * kSec);
            r.rec.request(mk("exit", 17.5, 19.0, 0, 1, false, 4));     // 다른 트랙이어도 사진은 한쪽뿐 → 합침
            r.rec.request(mk("settled", 17.5, 19.5, 0, 1, true, 7));
            r.feedUntil(30 * kSec);
            CHECK(r.done.size() == 1 && r.done[0].req.event_id == "settled" &&
                      r.done[0].extra_event_ids == std::vector<std::string>{"exit"} && r.done[0].req.keyframe_jpeg == "jpeg",
                  "j6 primary = the request with a keyframe: '%s'", r.done.empty() ? "-" : r.done[0].req.event_id.c_str());
        }
    }
    std::printf("[l] S3: different tracks merge only when one side has no keyframe\n");
    {
        auto mk = [](const std::string& id, double judged, int prio, const char* kf, int trk) {
            auto r = req(id, judged - 1.5, judged);
            r.priority = prio;
            r.keyframe_jpeg = kf;
            r.track_id = trk;
            return r;
        };
        auto find = [](const std::vector<clip::RawClip>& v, const std::string& id) -> const clip::RawClip* {
            for (const auto& c : v) if (c.req.event_id == id) return &c;
            return nullptr;
        };
        {   // 다른 트랙, 둘 다 keyframe → 따로, 각자 자기 keyframe
            Rig r(params(true));
            r.feedUntil(20 * kSec);
            r.rec.request(mk("a", 19.0, 1, "jpegA", 1));
            r.rec.request(mk("b", 19.5, 1, "jpegB", 2));
            r.feedUntil(30 * kSec);
            const auto* a = find(r.done, "a");
            const auto* b = find(r.done, "b");
            CHECK(r.done.size() == 2 && a && b && a->extra_event_ids.empty() && b->extra_event_ids.empty() &&
                      a->req.keyframe_jpeg == "jpegA" && b->req.keyframe_jpeg == "jpegB" && r.rec.stats().merged == 0,
                  "l1 different tracks, both keyframes: %zu clips (want 2), each keeps its own keyframe, merged %llu",
                  r.done.size(), (unsigned long long)r.rec.stats().merged);
        }
        {   // 다른 트랙, 붙는 쪽(새 요청)에 keyframe 없음 → 1 클립
            Rig r(params(true));
            r.feedUntil(20 * kSec);
            r.rec.request(mk("a", 19.0, 1, "jpegA", 1));
            r.rec.request(mk("b", 19.5, 3, "", 2));       // priority 가 높아도 keyframe 이 없으면 대표가 못 됨
            r.feedUntil(30 * kSec);
            CHECK(r.done.size() == 1 && r.done[0].req.event_id == "a" && r.done[0].req.keyframe_jpeg == "jpegA" &&
                      r.done[0].extra_event_ids == std::vector<std::string>{"b"},
                  "l2 different tracks, joiner without a keyframe: %zu clip (want 1), primary '%s'", r.done.size(),
                  r.done.empty() ? "-" : r.done[0].req.event_id.c_str());
        }
        {   // 다른 트랙, 세션 쪽에 keyframe 없음 → 1 클립, 새 요청이 대표가 되고 세션의 옛 대표가 붙는 쪽
            Rig r(params(true));
            r.feedUntil(20 * kSec);
            r.rec.request(mk("a", 19.0, 1, "", 1));
            r.rec.request(mk("b", 19.5, 1, "jpegB", 2));
            r.feedUntil(30 * kSec);
            CHECK(r.done.size() == 1 && r.done[0].req.event_id == "b" && r.done[0].req.track_id == 2 &&
                      r.done[0].req.keyframe_jpeg == "jpegB" && r.done[0].extra_event_ids == std::vector<std::string>{"a"},
                  "l3 different tracks, session without a keyframe: %zu clip (want 1), primary '%s' (want b)",
                  r.done.size(), r.done.empty() ? "-" : r.done[0].req.event_id.c_str());
        }
        {   // 다른 트랙, 둘 다 keyframe 없음 → 1 클립
            Rig r(params(true));
            r.feedUntil(20 * kSec);
            r.rec.request(mk("a", 19.0, 1, "", 1));
            r.rec.request(mk("b", 19.5, 1, "", 2));
            r.feedUntil(30 * kSec);
            CHECK(r.done.size() == 1 && r.done[0].extra_event_ids.size() == 1,
                  "l4 different tracks, no keyframes: %zu clip (want 1)", r.done.size());
        }
        {   // 같은 트랙, 둘 다 keyframe → 예전 그대로 1 클립(대표 = priority)
            Rig r(params(true));
            r.feedUntil(20 * kSec);
            r.rec.request(mk("a", 19.0, 1, "jpegA", 3));
            r.rec.request(mk("b", 19.5, 2, "jpegB", 3));
            r.feedUntil(30 * kSec);
            CHECK(r.done.size() == 1 && r.done[0].req.event_id == "b" && r.done[0].extra_event_ids == std::vector<std::string>{"a"},
                  "l5 same track, both keyframes: %zu clip (want 1), primary '%s' (want b, priority)", r.done.size(),
                  r.done.empty() ? "-" : r.done[0].req.event_id.c_str());
        }
        {   // 트랙 모름(한쪽·양쪽) → 예전 규칙 그대로 합침
            Rig r(params(true));
            r.feedUntil(20 * kSec);
            r.rec.request(mk("a", 19.0, 1, "jpegA", 1));
            r.rec.request(mk("b", 19.5, 1, "jpegB", -1));
            Rig q(params(true));
            q.feedUntil(20 * kSec);
            q.rec.request(mk("a", 19.0, 1, "jpegA", -1));
            q.rec.request(mk("b", 19.5, 1, "jpegB", -1));
            r.feedUntil(30 * kSec);
            q.feedUntil(30 * kSec);
            CHECK(r.done.size() == 1 && q.done.size() == 1 && clip::ClipRequest{}.track_id < 0,
                  "l6 unknown track (one side / both): %zu / %zu clip (want 1 / 1), default track_id unknown",
                  r.done.size(), q.done.size());
        }
        {   // 같은 트랙 세션 우선: 세션 둘(트랙 1 이 먼저, 트랙 2), keyframe 없는 트랙 2 요청 → 트랙 2 세션에 붙는다.
            // 같은 트랙 세션이 없거나(트랙 3) 트랙을 모르면(-1) 지금처럼 첫 세션. 같은 트랙 세션이 상한에 차 있으면 첫 세션.
            auto p = params(true);
            p.merge_max_extra = 2;
            Rig r(p);
            r.feedUntil(20 * kSec);
            r.rec.request(mk("a1", 19.0, 1, "jpegA", 1));
            r.rec.request(mk("b1", 19.2, 1, "jpegB", 2));   // 다른 트랙·둘 다 keyframe → 따로
            r.rec.request(mk("b-exit", 19.4, 1, "", 2));    // 트랙 2, keyframe 없음 → b1 세션
            r.rec.request(mk("c-exit", 19.5, 1, "", 3));    // 같은 트랙 세션 없음 → 첫 세션(a1)
            r.rec.request(mk("x", 19.6, 1, "", -1));        // 트랙 모름 → 첫 세션(a1)
            r.rec.request(mk("b-ended", 19.7, 0, "", 2));   // 트랙 2 → b1 세션(extra 2 = 상한)
            r.rec.request(mk("b-late", 19.8, 0, "", 2));    // b1 세션은 상한 → 조건을 채우는 첫 세션… a1 도 상한 → 새 세션
            r.feedUntil(30 * kSec);
            const auto* a = find(r.done, "a1");
            const auto* b = find(r.done, "b1");
            const auto* late = find(r.done, "b-late");
            CHECK(a && b && b->extra_event_ids == (std::vector<std::string>{"b-exit", "b-ended"}),
                  "l8 same-track session first: track 2 requests without a keyframe join track 2's clip (%zu extras)",
                  b ? b->extra_event_ids.size() : 0);
            CHECK(a && a->extra_event_ids == (std::vector<std::string>{"c-exit", "x"}),
                  "l8 no same-track session / unknown track: joins the first qualifying session (%zu extras)",
                  a ? a->extra_event_ids.size() : 0);
            CHECK(r.done.size() == 3 && late && late->extra_event_ids.empty(),
                  "l8 same-track session at its cap, first one too: opens its own (%zu clips)", r.done.size());
        }
        {   // 같은 트랙 세션이 tol 밖이면 조건을 채우는 첫 세션에 붙는다
            Rig r(params(true));
            r.feedUntil(20 * kSec);
            r.rec.request(mk("b1", 17.0, 1, "jpegB", 2));   // 트랙 2, 판정 17.0
            r.feedUntil(20.5 * kSec);
            r.rec.request(mk("a1", 20.5, 1, "jpegA", 1));   // 트랙 1, 판정 20.5 (b1 과 3.5 s → 따로)
            r.rec.request(mk("b-exit", 20.7, 1, "", 2));    // 트랙 2 지만 b1 과 3.7 s > tol → a1 세션
            r.feedUntil(32 * kSec);
            const auto* a = find(r.done, "a1");
            const auto* b = find(r.done, "b1");
            CHECK(r.done.size() == 2 && a && b && a->extra_event_ids == std::vector<std::string>{"b-exit"} &&
                      b->extra_event_ids.empty(),
                  "l9 same-track session outside tol: joins the first qualifying session instead (%zu clips)", r.done.size());
        }
        {   // 막힌 세션은 건너뛰고 같은 트랙 세션에 합친다; keyframe 없는 다른 트랙 요청은 먼저 연 세션에 붙는다
            Rig r(params(true));
            r.feedUntil(20 * kSec);
            r.rec.request(mk("a1", 19.0, 1, "jpegA", 1));
            r.rec.request(mk("b1", 19.2, 1, "jpegB", 2));   // 따로
            r.rec.request(mk("b2", 19.4, 2, "jpegB2", 2));  // a1 세션은 막힘 → b1 세션에 합침, 대표 b2(priority)
            r.rec.request(mk("c", 19.6, 1, "", 3));         // keyframe 없음 → 첫 세션(a1)
            r.feedUntil(30 * kSec);
            const auto* a = find(r.done, "a1");
            const auto* b = find(r.done, "b2");
            CHECK(r.done.size() == 2 && a && b && a->extra_event_ids == std::vector<std::string>{"c"} &&
                      b->extra_event_ids == std::vector<std::string>{"b1"} && b->req.keyframe_jpeg == "jpegB2",
                  "l7 skip the blocked session: %zu clips (want 2: a1+c, b2+b1)", r.done.size());
        }
    }
    std::printf("[m] review follow-ups: primary swap, close bound, trim, short ring, duplicate id\n");
    {
        auto mk = [](const std::string& id, double ev, double judged, int prio, const char* kf, int trk = -1) {
            auto r = req(id, ev, judged);
            r.priority = prio;
            r.keyframe_jpeg = kf;
            r.track_id = trk;
            return r;
        };
        {   // 대표가 바뀌면 wall 환산 기준(event_ts_ns ↔ event_wall_ms)도 새 대표 것으로 통째로 바뀐다
            Rig r(params(true));
            r.feedUntil(20 * kSec);
            auto a = mk("a", 17.5, 19.0, 1, "");
            auto b = mk("b", 18.0, 19.5, 1, "jpegB");
            b.event_wall_ms += 7;   // 두 스탬프의 steady→wall 대응이 7 ms 어긋난 경우(스탬프마다 시계를 따로 읽음)
            const auto b_ev = b.event_ts_ns;
            const auto b_wall = b.event_wall_ms;
            r.rec.request(a);
            r.rec.request(b);
            r.feedUntil(30 * kSec);
            const bool one = r.done.size() == 1;
            const auto* c = one ? &r.done[0] : nullptr;
            const std::int64_t back_ms = c ? static_cast<std::int64_t>((b_ev - c->start_ns() + 500'000) / 1'000'000) : 0;
            CHECK(c && c->req.event_id == "b" && c->req.event_ts_ns == b_ev && c->req.event_wall_ms == b_wall &&
                      c->toWallMs(b_ev) == b_wall && c->toWallMs(c->start_ns()) == b_wall - back_ms,
                  "m1 primary swap: header times come from the new primary (event wall %lld, start wall = event - %lld ms)",
                  c ? (long long)c->req.event_wall_ms : -1LL, (long long)back_ms);
        }
        {   // 연장: 첫 끝 21.0, 두 번째 끝 23.4 → 마감은 23.4 + tol = 25.9 직후 ≤ 첫 끝 + 2 × tol(26.0)
            Rig r(params(true));
            r.feedUntil(20 * kSec);
            r.rec.request(mk("a", 17.5, 19.0, 1, ""));
            r.feedUntil(21.4 * kSec);
            r.rec.request(mk("b", 19.9, 21.4, 1, ""));
            r.feedUntil(25.85 * kSec);
            const bool open_before = r.done.empty();
            r.feedUntil(26.0 * kSec);
            CHECK(open_before && r.done.size() == 1 && r.done[0].extra_event_ids.size() == 1 &&
                      endSec(r.done[0]) >= 23.4 - 0.04 && endSec(r.done[0]) <= 23.4 + 0.07,
                  "m2 extended session: open at 25.85 s %d, closed by first end + 2 x tol (26.0 s) %zu, content ends %.2f s (23.4)",
                  open_before, r.done.size(), r.done.empty() ? -1.0 : endSec(r.done[0]));
        }
        {   // 대기 중(22.5 s) 마감 3종: 끝(21.0) 뒤 패킷은 잘라낸다
            bool ok = true;
            double ends[3] = {-1, -1, -1};
            for (int how = 0; how < 3; ++how) {
                Rig r(params(true));
                r.feedUntil(20 * kSec);
                r.rec.request(mk("a", 17.5, 19.0, 1, ""));
                r.feedUntil(22.5 * kSec);
                if (how == 0) r.rec.flush();
                else if (how == 1) r.rec.tick(40 * kSec);
                else r.rec.onInputRestart();
                if (r.done.size() != 1) { ok = false; continue; }
                ends[how] = endSec(r.done[0]);
                ok = ok && r.done[0].packets.back()->pts_steady_ns <= 21 * kSec && ends[how] >= 21.0 - 0.04 &&
                     !r.done[0].truncated && r.rec.stats().open == 0;
            }
            CHECK(ok, "m3 closing during the hold trims packets past the end: flush %.2f s, tick %.2f s, restart %.2f s (21.0)",
                  ends[0], ends[1], ends[2]);
        }
        {   // 링 8 s: STARTED(PRE 3, 시작 13.5 → 키프레임 13.0)가 연 세션에 Fall(PRE 8, 시작 10.5)이 붙는다. 20.5 s 의 링은
            // 12.5 s 부터라 10.5 이전 키프레임이 없다 → 앞을 못 덧붙임 → truncated. 링 30 s 면 덧붙이고 truncated 아님(j2).
            bool trunc[2] = {false, false};
            double start[2] = {-1, -1};
            for (int k = 0; k < 2; ++k) {
                auto p = params(true);
                p.ring.window_ns = (k == 0 ? 8 : 30) * kSec;
                Rig r(p);
                r.feedUntil(20 * kSec);
                auto st = mk("started", 16.5, 20.0, 2, "jpeg");
                st.pre_ns = 3 * kSec;
                r.rec.request(st);
                r.feedUntil(20.5 * kSec);
                r.rec.request(mk("fall", 18.5, 20.5, 3, "jpeg"));
                r.feedUntil(30 * kSec);
                if (r.done.size() == 1 && r.done[0].req.event_id == "fall") {
                    trunc[k] = r.done[0].truncated;
                    start[k] = r.done[0].start_ns() / 1e9;
                }
            }
            CHECK(trunc[0] && start[0] > 10.5 && !trunc[1] && start[1] > 0 && start[1] <= 10.5 + 1e-6,
                  "m4 prepend: short ring -> starts %.2f s (> 10.5) truncated %d (want 1); long ring -> starts %.2f s truncated %d (want 0)",
                  start[0], trunc[0], start[1], trunc[1]);
        }
        {   // 같은 id 재요청: 대표·extra 어느 쪽이든 무시(extra 안 늘고 merged 로 안 셈). 상한이 찬 세션이어도 새 세션을 열지 않는다
            auto p = params(true);
            p.merge_max_extra = 1;
            Rig r(p);
            r.feedUntil(20 * kSec);
            r.rec.request(mk("x", 17.5, 19.0, 1, ""));
            r.rec.request(mk("y", 17.6, 19.1, 1, ""));   // extra 1 = 상한
            const bool again_x = r.rec.request(mk("x", 17.5, 19.0, 1, ""));
            const bool again_y = r.rec.request(mk("y", 17.6, 19.1, 1, ""));
            const auto mid = r.rec.stats();
            r.feedUntil(30 * kSec);
            const auto st = r.rec.stats();
            CHECK(again_x && again_y && mid.open == 1 && r.done.size() == 1 &&
                      r.done[0].extra_event_ids == std::vector<std::string>{"y"},
                  "m5 same id requested again (session at the extra cap): %zu clip (want 1), extras %zu (want 1)",
                  r.done.size(), r.done.empty() ? 0 : r.done[0].extra_event_ids.size());
            CHECK(st.requested == 4 && st.merged == 1 && st.duplicate == 2 && st.completed == 1,
                  "m5 stats: requested %llu merged %llu duplicate %llu completed %llu (want 4/1/2/1)",
                  (unsigned long long)st.requested, (unsigned long long)st.merged, (unsigned long long)st.duplicate,
                  (unsigned long long)st.completed);
        }
        {   // 대표가 바뀐 뒤의 요청들: 대표는 다시 바뀔 수 있고, extra 순서는 붙은 순서, 판정 비교는 세션에 든 요청 중 가장 가까운 것
            Rig r(params(true));
            r.feedUntil(20 * kSec);
            r.rec.request(mk("a", 17.5, 19.0, 1, "", 1));        // 연 쪽, keyframe 없음
            r.rec.request(mk("b", 18.0, 19.5, 1, "jpegB", 2));   // keyframe → 대표
            r.rec.request(mk("c", 18.2, 19.7, 3, "jpegC", 2));   // 같은 트랙(대표 b)·priority 높음 → 다시 대표
            r.rec.request(mk("d", 18.3, 19.8, 3, "jpegD", 1));   // 대표(트랙 2)와 다른 트랙 + 둘 다 keyframe → 따로
            r.feedUntil(21.4 * kSec);
            r.rec.request(mk("e", 19.9, 21.4, 0, "", 9));        // a 와 2.4 s → 합침
            r.feedUntil(21.6 * kSec);
            r.rec.request(mk("f", 20.1, 21.6, 0, "", 9));        // a 와 2.6 s 지만 e 와 0.2 s, 폭 2.6 s → 첫 세션에 붙음
            r.feedUntil(35 * kSec);
            const clip::RawClip* c = nullptr;
            const clip::RawClip* d = nullptr;
            for (const auto& x : r.done) {
                if (x.req.event_id == "c") c = &x;
                if (x.req.event_id == "d") d = &x;
            }
            CHECK(r.done.size() == 2 && c && d && c->req.keyframe_jpeg == "jpegC" &&
                      c->extra_event_ids == (std::vector<std::string>{"a", "b", "e", "f"}) && d->extra_event_ids.empty(),
                  "m6 requests after a swap: %zu clips (want 2), primary c with extras a,b,e,f %d, d alone %d",
                  r.done.size(), c ? (int)c->extra_event_ids.size() : -1, d ? (int)d->extra_event_ids.size() : -1);
        }
    }
    std::printf("[k] S1: closing during the merge hold -> truncated only if the packets stop before the end\n");
    {
        // 끝 = 19.0 + POST 2 = 21.0, 병합 대기는 23.5 까지
        {   // 대기 중(22.0) flush: 내용은 끝까지 있다 → truncated 아님, 끝 뒤 패킷은 잘라냄
            Rig r(params(true));
            r.feedUntil(20 * kSec);
            r.rec.request(req("done", 17.0, 19.0));
            r.feedUntil(22 * kSec);
            const bool open = r.done.empty();
            r.rec.flush();
            const bool one = r.done.size() == 1;
            CHECK(open && one && !r.done[0].truncated && endSec(r.done[0]) >= 21.0 - 0.04 && endSec(r.done[0]) <= 21.0 + 0.07,
                  "k1 flush during the hold, clip complete: open before %d, truncated %d (want 0), ends %.2f s (21.0)",
                  open, one ? r.done[0].truncated : -1, one ? endSec(r.done[0]) : -1.0);
            CHECK(r.rec.stats().truncated == 0 && r.rec.stats().completed == 1, "k1: stats truncated %llu completed %llu",
                  (unsigned long long)r.rec.stats().truncated, (unsigned long long)r.rec.stats().completed);
        }
        {   // 끝 전(20.5) flush → truncated
            Rig r(params(true));
            r.feedUntil(20 * kSec);
            r.rec.request(req("cut", 17.0, 19.0));
            r.feedUntil(20.5 * kSec);
            r.rec.flush();
            const bool one = r.done.size() == 1;
            CHECK(one && r.done[0].truncated && endSec(r.done[0]) < 21.0 - 0.3 && r.rec.stats().truncated == 1,
                  "k2 flush before the end: truncated %d (want 1), ends %.2f s (< 21.0)", one ? r.done[0].truncated : -1,
                  one ? endSec(r.done[0]) : -1.0);
        }
        {   // 경계: 마지막 패킷의 표시 구간이 끝에 닿으면(PTS + duration == 끝) 완성, 한 프레임 모자라면 truncated.
            // 끝을 패킷 격자(kFrame 배수)에 정확히 맞춘다: 끝 = 630 프레임(약 21.0 s)
            const std::uint64_t until = 630 * kFrame;
            auto edge = [&](const std::string& id) {
                auto q = req(id, 17.0, 19.0);
                q.judged_ts_ns = until - 2 * kSec;   // 끝 = 판정 + POST 2 s
                return q;
            };
            Rig r(params(true));
            r.feedUntil(20 * kSec);
            r.rec.request(edge("edge"));
            r.feedUntil(until - kFrame);                 // 마지막 PTS + duration == 끝
            r.rec.flush();
            Rig q(params(true));
            q.feedUntil(20 * kSec);
            q.rec.request(edge("edge2"));
            q.feedUntil(until - 2 * kFrame);             // 한 프레임 모자람
            q.rec.flush();
            CHECK(r.done.size() == 1 && q.done.size() == 1 && r.done[0].end_ns() == until && !r.done[0].truncated &&
                      q.done[0].end_ns() == until - kFrame && q.done[0].truncated,
                  "k3 boundary: last packet ends exactly at the end -> truncated %d (want 0), one frame short -> truncated %d (want 1)",
                  r.done.empty() ? -1 : r.done[0].truncated, q.done.empty() ? -1 : q.done[0].truncated);
        }
        {   // 대기 중 입력 재시작·stall(tick): 완성된 클립은 truncated 아님
            Rig r(params(true));
            r.feedUntil(20 * kSec);
            r.rec.request(req("restart", 17.0, 19.0));
            r.feedUntil(22 * kSec);
            r.rec.onInputRestart();
            Rig q(params(true));
            q.feedUntil(20 * kSec);
            q.rec.request(req("stall", 17.0, 19.0));
            q.feedUntil(21.5 * kSec);                    // 끝은 지났고 그 뒤 패킷이 끊김(EOS)
            q.rec.tick(30 * kSec);                       // 끝 + tol + stall 3 s 지남
            Rig z(params(true));
            z.feedUntil(20 * kSec);
            z.rec.request(req("stall-cut", 17.0, 19.0));
            z.feedUntil(20.3 * kSec);                    // 끝 전에 끊김
            z.rec.tick(30 * kSec);
            CHECK(r.done.size() == 1 && !r.done[0].truncated && endSec(r.done[0]) <= 21.0 + 0.07,
                  "k4 input restart during the hold, clip complete: truncated %d (want 0)",
                  r.done.empty() ? -1 : r.done[0].truncated);
            CHECK(q.done.size() == 1 && !q.done[0].truncated && z.done.size() == 1 && z.done[0].truncated,
                  "k4 stall close: complete clip truncated %d (want 0), cut clip truncated %d (want 1)",
                  q.done.empty() ? -1 : q.done[0].truncated, z.done.empty() ? -1 : z.done[0].truncated);
        }
        {   // 병합 끔: 끝 전 flush 는 그대로 truncated
            Rig r(params(false));
            r.feedUntil(20 * kSec);
            r.rec.request(req("off", 17.0, 19.0));
            r.feedUntil(20.5 * kSec);
            r.rec.flush();
            CHECK(r.done.size() == 1 && r.done[0].truncated, "k5 merge off, flush before the end: truncated %d (want 1)",
                  r.done.empty() ? -1 : r.done[0].truncated);
        }
    }
    std::printf("[i] per-request PRE (Loitering STARTED 3 s) vs Params.pre_ns 8 s (merge off)\n");
    {
        Rig r(params(false));
        r.feedUntil(20 * kSec);
        auto st = req("started", 16.5, 20.0);   // STARTED: 판정 − 3.5 s, PRE 3 s → 요청 시작 13.5 s
        st.pre_ns = 3 * kSec;
        r.rec.request(st);
        r.rec.request(req("fall", 17.0, 19.0)); // PRE 8 s → 요청 시작 9.0 s
        r.feedUntil(26 * kSec);
        double s_start = -1, f_start = -1;
        for (const auto& c : r.done) {
            if (c.req.event_id == "started") s_start = c.start_ns() / 1e9;
            if (c.req.event_id == "fall") f_start = c.start_ns() / 1e9;
        }
        // 시작은 요청 시작 이전의 키프레임(GOP 1 s): STARTED 13.0 s, Fall 9.0 s
        CHECK(s_start >= 12.5 - 1e-6 && s_start <= 13.5 + 1e-6, "i: STARTED clip starts %.2f s (want keyframe in [12.5, 13.5])",
              s_start);
        CHECK(f_start >= 8.0 - 1e-6 && f_start <= 9.0 + 1e-6, "i: Fall clip keeps PRE 8 s, starts %.2f s (want [8.0, 9.0])",
              f_start);
        CHECK(r.done.size() == 2, "i: %zu clips (want 2, merge off)", r.done.size());
        CHECK(!clip::ClipRequest{}.pre_ns, "i: ClipRequest.pre_ns defaults to none (= Params.pre_ns)");
    }
    std::printf("[o] merge rule: nearest judged time within tol + session span cap\n");
    {
        auto find = [](const std::vector<clip::RawClip>& v, const std::string& id) -> const clip::RawClip* {
            for (const auto& c : v) if (c.req.event_id == id) return &c;
            return nullptr;
        };
        auto mk = [](const std::string& id, double back, double judged, int prio, bool kf, int trk) {
            auto r = req(id, judged - back, judged);
            r.priority = prio;
            if (kf) r.keyframe_jpeg = "jpeg-" + id;
            r.track_id = trk;
            return r;
        };
        CHECK(clip::ClipRecorder::Params{}.merge_max_span_ns == 5 * kSec, "o: default span cap 5 s");
        {   // o1 12/3 1번: 같은 트랙(19) SETTLED 48.0, SETTLED 50.3, STARTED 52.3(PRE 3, POST 4). 첫 요청 기준이면 STARTED 는
            //    4.3 s 차라 따로였다. 가장 가까운 것(50.3)과 2.0 s, 폭 4.3 s → 1 클립, 대표 STARTED, 끝 56.3
            Rig r(params(true));
            r.feedUntil(48 * kSec);
            r.rec.request(mk("settled1", 1.5, 48.0, 1, true, 19));
            r.feedUntil(50.3 * kSec);
            r.rec.request(mk("settled2", 1.5, 50.3, 1, true, 19));
            r.feedUntil(52.3 * kSec);
            auto st = mk("started", 3.5, 52.3, 2, true, 19);
            st.pre_ns = 3 * kSec;
            st.post_ns = 4 * kSec;
            r.rec.request(st);
            r.feedUntil(65 * kSec);
            const auto* c = find(r.done, "started");
            CHECK(r.done.size() == 1 && c && c->extra_event_ids == (std::vector<std::string>{"settled2", "settled1"}) &&   // 붙은 순서, 밀려난 대표는 뒤
                      c->req.keyframe_jpeg == "jpeg-started",
                  "o1 SETTLED 48.0 + SETTLED 50.3 + STARTED 52.3 (same track): %zu clip (want 1), primary STARTED %d",
                  r.done.size(), c != nullptr);
            CHECK(c && c->start_ns() / 1e9 <= 38.5 + 1e-6 && endSec(*c) >= 56.3 - 0.04 && endSec(*c) <= 56.3 + 0.07 &&
                      !c->truncated,
                  "o1: union window starts %.2f s (<= 38.5 = first SETTLED - 1.5 - PRE 8) ends %.2f s (56.3 = STARTED + 4)",
                  c ? c->start_ns() / 1e9 : -1.0, c ? endSec(*c) : -1.0);
        }
        {   // o2 폭 상한: 판정 19.0, 21.4, 23.8 (2.4 s 씩) → 한 세션(폭 4.8). 24.2 는 23.8 과 0.4 s 지만 폭 5.2 s → 새 세션
            Rig r(params(true));
            const double js[] = {19.0, 21.4, 23.8, 24.2};
            const char* names[] = {"a", "b", "c", "d"};
            for (int i = 0; i < 4; ++i) {
                r.feedUntil(static_cast<std::uint64_t>(js[i] * kSec));
                r.rec.request(mk(names[i], 1.5, js[i], 1, false, 3));
            }
            r.feedUntil(40 * kSec);
            const auto* a = find(r.done, "a");
            const auto* d = find(r.done, "d");
            CHECK(r.done.size() == 2 && a && d && a->extra_event_ids == (std::vector<std::string>{"b", "c"}) &&
                      d->extra_event_ids.empty() && endSec(*a) >= 25.8 - 0.04 && endSec(*a) <= 25.8 + 0.07,
                  "o2 span cap: %zu clips (want 2: a+b+c, d), first clip ends %.2f s (25.8)", r.done.size(),
                  a ? endSec(*a) : -1.0);
        }
        {   // o3 더 이른 판정이 늦게 옴(트랙 소멸 이벤트): 세션 판정 {20.0, 22.0}, 새 요청 판정 17.6 을 22.0 에 요청
            //    → 가장 가까운 것(20.0)과 2.4 s, 폭 4.4 s → 붙음. 시작은 그 요청 쪽으로 앞당겨진다
            Rig r(params(true));
            r.feedUntil(20 * kSec);
            r.rec.request(mk("x", 1.5, 20.0, 1, true, 3));
            r.feedUntil(22 * kSec);
            r.rec.request(mk("y", 1.5, 22.0, 1, false, 3));
            r.rec.request(mk("early", 1.5, 17.6, 0, false, 3));
            r.feedUntil(35 * kSec);
            const auto* c = find(r.done, "x");
            CHECK(r.done.size() == 1 && c && c->extra_event_ids == (std::vector<std::string>{"y", "early"}) &&
                      c->start_ns() / 1e9 <= 8.1 + 1e-6,
                  "o3 earlier judged time arriving late: %zu clip (want 1), start %.2f s (<= 8.1 = 17.6 - 1.5 - 8)",
                  r.done.size(), c ? c->start_ns() / 1e9 : -1.0);
        }
        {   // o4 폭 상한이 tol 보다 작으면(1 s < 2.5 s) 폭이 허용 차: 1.5 s 차 → 따로, 0.8 s 차 → 합침
            auto p = params(true);
            p.merge_max_span_ns = kSec;
            Rig r(p), q(p);
            r.feedUntil(20 * kSec);
            r.rec.request(mk("a", 1.5, 19.0, 1, false, 3));
            r.rec.request(mk("b", 1.5, 20.5, 1, false, 3));
            r.feedUntil(30 * kSec);
            q.feedUntil(20 * kSec);
            q.rec.request(mk("a", 1.5, 19.0, 1, false, 3));
            q.rec.request(mk("b", 1.5, 19.8, 1, false, 3));
            q.feedUntil(30 * kSec);
            CHECK(r.done.size() == 2 && q.done.size() == 1,
                  "o4 span below tol acts as the tolerance: 1.5 s apart %zu clips (want 2), 0.8 s apart %zu (want 1)",
                  r.done.size(), q.done.size());
        }
        {   // o5 S3 는 그대로: 다른 트랙 + 둘 다 keyframe 이면 가장 가까운 판정이 0.6 s 여도 따로 (12/3 4번 01:28:30 — 사람별 클립)
            Rig r(params(true));
            r.feedUntil(10.6 * kSec);
            r.rec.request(mk("settledA", 1.5, 10.6, 1, true, 4));
            r.feedUntil(11.9 * kSec);
            r.rec.request(mk("startedB", 3.5, 11.9, 2, true, 9));
            r.feedUntil(12.5 * kSec);
            r.rec.request(mk("startedA", 3.5, 12.5, 2, true, 4));
            r.feedUntil(25 * kSec);
            const auto* a = find(r.done, "startedA");
            const auto* b = find(r.done, "startedB");
            CHECK(r.done.size() == 2 && a && b && a->extra_event_ids == std::vector<std::string>{"settledA"} &&
                      b->extra_event_ids.empty(),
                  "o5 two people (both with keyframes): %zu clips (want 2: A's SETTLED+STARTED, B's STARTED)", r.done.size());
        }
    }
    std::printf("[n] per-request POST (Fall 5 s) vs Params.post_ns 2 s\n");
    {
        auto find = [](const std::vector<clip::RawClip>& v, const std::string& id) -> const clip::RawClip* {
            for (const auto& c : v) if (c.req.event_id == id) return &c;
            return nullptr;
        };
        auto fallReq = [](const std::string& id, double ev_s, double judged_s, int trk) {
            clip::ClipRequest r = req(id, ev_s, judged_s);
            r.post_ns = 5 * kSec;
            r.priority = 3;
            r.keyframe_jpeg = "jpegFall";
            r.track_id = trk;
            return r;
        };
        CHECK(!clip::ClipRequest{}.post_ns, "n: ClipRequest.post_ns defaults to none (= Params.post_ns)");
        {   // n1 병합 끔: Fall(판정 19.0, POST 5) 끝 24.0, 다른 요청(판정 19.0) 끝 21.0
            Rig r(params(false));
            r.feedUntil(19 * kSec);
            r.rec.request(fallReq("fall", 17.0, 19.0, 1));
            r.rec.request(req("other", 17.5, 19.0));
            r.feedUntil(30 * kSec);
            const auto* f = find(r.done, "fall");
            const auto* o = find(r.done, "other");
            CHECK(r.done.size() == 2 && f && o && endSec(*f) >= 24.0 - 0.04 && endSec(*f) <= 24.0 + 0.07 &&
                      endSec(*o) >= 21.0 - 0.04 && endSec(*o) <= 21.0 + 0.07 && !f->truncated,
                  "n1 merge off: Fall ends %.2f s (24.0 = judged + 5), other ends %.2f s (21.0 = judged + 2)",
                  f ? endSec(*f) : -1.0, o ? endSec(*o) : -1.0);
            CHECK(f && f->start_ns() / 1e9 <= 9.0 + 1e-6 && f->start_ns() / 1e9 >= 8.0 - 1e-6,
                  "n1: Fall keeps PRE 8 s, starts %.2f s (want [8.0, 9.0])", f ? f->start_ns() / 1e9 : -1.0);
        }
        {   // n2 병합 켬: Fall(판정 19.0 → 끝 24.0) + 같은 트랙 SETTLED(판정 21.0 → 끝 23.0) → 1 클립, 끝 = 24.0(Fall 쪽이 늦다),
            //    세션은 24.0 + tol 2.5 = 26.5 까지 열려 있다
            Rig r(params(true));
            r.feedUntil(19 * kSec);
            r.rec.request(fallReq("fall", 17.0, 19.0, 1));
            r.feedUntil(21 * kSec);
            auto st = req("settled", 19.5, 21.0);
            st.priority = 1;
            st.keyframe_jpeg = "jpegSettled";
            st.track_id = 1;
            r.rec.request(st);
            r.feedUntil(26.4 * kSec);
            const bool open_at_264 = r.done.empty() && r.rec.stats().open == 1;
            r.feedUntil(32 * kSec);
            const auto* c = find(r.done, "fall");
            CHECK(open_at_264 && r.done.size() == 1 && c && c->extra_event_ids == std::vector<std::string>{"settled"} &&
                      endSec(*c) >= 24.0 - 0.04 && endSec(*c) <= 24.0 + 0.07 && !c->truncated,
                  "n2 merge on: Fall + SETTLED -> %zu clip, held until end + tol (open at 26.4 s: %d), ends %.2f s (24.0)",
                  r.done.size(), open_at_264, c ? endSec(*c) : -1.0);
        }
        {   // n3 병합 켬: SETTLED 가 먼저(판정 19.0 → 끝 21.0), Fall(판정 20.0, POST 5 → 끝 25.0)이 붙음 → 끝이 25.0 으로 늘고 대표 = Fall.
            //    그 뒤 트랙 소멸 EXITED(판정 21.0, 요청 23.0 = 2 s 늦음)도 같은 세션에 붙는다(끝은 그대로 25.0)
            Rig r(params(true));
            r.feedUntil(19 * kSec);
            auto st = req("settled", 17.5, 19.0);
            st.priority = 1;
            st.track_id = 1;
            r.rec.request(st);
            r.feedUntil(20 * kSec);
            r.rec.request(fallReq("fall", 18.0, 20.0, 1));
            r.feedUntil(23 * kSec);
            auto ex = req("exited", 19.5, 21.0);
            ex.priority = 1;
            ex.track_id = 1;
            r.rec.request(ex);
            r.feedUntil(34 * kSec);
            const auto* c = find(r.done, "fall");
            CHECK(r.done.size() == 1 && c && c->extra_event_ids == (std::vector<std::string>{"settled", "exited"}) &&
                      endSec(*c) >= 25.0 - 0.04 && endSec(*c) <= 25.0 + 0.07,
                  "n3 merge on: a later Fall extends the session to its own end: %zu clip, primary Fall %d, ends %.2f s (25.0)",
                  r.done.size(), c != nullptr, c ? endSec(*c) : -1.0);
        }
        {   // n4 이미 지난 Fall 요청(판정 10.0 → 끝 15.0, 끝 + tol 17.5 < 지금 20.0): 끝에서 잘라 바로 마감
            Rig r(params(true));
            r.feedUntil(20 * kSec);
            r.rec.request(fallReq("fall", 8.0, 10.0, 1));
            const bool at_once = r.done.size() == 1;
            CHECK(at_once && endSec(r.done[0]) >= 15.0 - 0.04 && endSec(r.done[0]) <= 15.0 + 0.07 && !r.done[0].truncated,
                  "n4 already past: closed at once (%d) at its own end %.2f s (15.0 = judged + 5)", at_once,
                  at_once ? endSec(r.done[0]) : -1.0);
        }
        {   // n5 종류별 창과 링 window
            clip::ClipWindowConfig c;
            const auto wf = clip::clipWindowFor(c, clip::ClipKind::Fall);
            const auto ws = clip::clipWindowFor(c, clip::ClipKind::LoiterStarted);
            const auto wo = clip::clipWindowFor(c, clip::ClipKind::Other);
            CHECK(c.post_fall_sec == 5.0 && wf.post_ns && *wf.post_ns == 5 * kSec && !wf.pre_ns,
                  "n5: Fall -> POST 5 s (default), PRE = common");
            CHECK(ws.pre_ns && *ws.pre_ns == 3 * kSec && c.post_loiter_started_sec == 4.0 && ws.post_ns &&
                      *ws.post_ns == 4 * kSec && !wo.pre_ns && !wo.post_ns,
                  "n5: Loitering STARTED -> PRE 3 s, POST 4 s (default); other kinds -> common PRE/POST");
            const clip::ClipRingInputs in;   // 기본 설정: max_missed 2, merge 10, leave 1 → 늦은 여유 14 s
            const double def = clip::clipRingWindowSec(c, in);
            clip::ClipWindowConfig old = c;
            old.post_fall_sec = 2.0;
            old.post_loiter_started_sec = 2.0;
            const double before = clip::clipRingWindowSec(old, in);
            CHECK(std::fabs(def - 28.0) < 1e-9 && std::fabs(before - 25.0) < 1e-9,
                  "n5: ring window uses the longest POST: %.1f s (want 28 = 8 + 5 + 1 + 14), with every POST 2 s %.1f s (25, as before)",
                  def, before);
            // Transit 시각 = 출발: 판정보다 최대 5 s(EVENT_TRANSIT_BACK_MAX_SEC) 이르다. 기본 설정에서는 F2 보류(14 s)가 더 커서
            // 링은 그대로 28 s. F2 를 끄면 ExitedFrame(소멸 판정 2 s + 5 s + 1 s = 8 s)이 정한다: 8 + 5 + 1 + 8 = 22 s
            // (판정 − 1.5 s 이던 때는 6 s 하한이 정해 20 s)
            clip::ClipRingInputs no_f2;
            no_f2.loiter_merge_sec = 0.0;
            clip::ClipRingInputs no_f2_old = no_f2;
            no_f2_old.transit_back_sec = 1.5;
            CHECK(in.transit_back_sec == 5.0 && std::fabs(clip::clipRingWindowSec(c, no_f2) - 22.0) < 1e-9 &&
                      std::fabs(clip::clipRingWindowSec(c, no_f2_old) - 20.0) < 1e-9,
                  "n5: ring covers a Transit stamped up to 5 s before judged: F2 off %.1f s (want 22), with 1.5 s %.1f s (20)",
                  clip::clipRingWindowSec(c, no_f2), clip::clipRingWindowSec(c, no_f2_old));
            clip::ClipWindowConfig longer = c;
            longer.pre_loiter_started_sec = 12.0;
            longer.post_sec = 7.0;
            CHECK(std::fabs(clip::clipRingWindowSec(longer, in) - 34.0) < 1e-9,
                  "n5: longest PRE and POST over all kinds: %.1f s (want 34 = 12 + 7 + 1 + 14)",
                  clip::clipRingWindowSec(longer, in));
        }
    }
    std::printf("\nclip_merge_check: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
