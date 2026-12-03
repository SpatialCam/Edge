// 클립 병합 자가 검증 (post-freeze D): 합성 패킷(30 fps, GOP 1 s) → ClipRecorder → 완성 클립과 extra_event_ids.
// 카메라·GStreamer·서버 불필요.
//   a) 꺼짐(기본): 같은 순간 이벤트 2건 → 클립 2개 (지금 동작 그대로)
//   b) 켬: 창 차이 ≤ tol → 클립 1개 + extra 1, 끝은 늦은 쪽(차 ≤ tol)
//   c) 켬: 창 차이 > tol → 클립 2개
//   d) 켬: 상한(merge_max_extra) 넘으면 새 세션
//   e) 켬: 늦게 와서 이미 지난 요청(already_past)은 합치지 않음
//   f) 켬: 합쳐진 요청은 requested 에 세고 completed 에는 세지 않음, merged 카운터
//   g) 켬: 연쇄 요청도 대표 창 기준 비교 → 끝은 최대 tol 만큼만 늘어남
//   h) 켬, tol 0: 같은 창만 합침, flush 마감에서도 extra 유지
//   i) 요청별 PRE(ClipRequest.pre_ns, post-freeze V5 — Loitering STARTED 3 s): 그 요청만 시작이 늦고, 없으면 Params.pre_ns.
//      같은 PRE 의 같은 순간 요청끼리는 그대로 합쳐짐
#include "clip/clip_recorder.hpp"

#include <spdlog/spdlog.h>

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
    std::printf("[c] merge on: window difference > tol -> separate clips\n");
    {
        Rig r(params(true));
        r.feedUntil(20 * kSec);
        r.rec.request(req("started", 16.5, 20.0));
        r.rec.request(req("settled", 16.5, 18.0));   // 끝 차 2.0 s
        r.rec.request(req("later", 18.0, 18.5));     // 시작 차 1.5 s
        r.feedUntil(25 * kSec);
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
    std::printf("[e] merge on: a late request already past its window is not merged\n");
    {
        Rig r(params(true));
        r.feedUntil(20 * kSec);
        r.rec.request(req("open", 17.0, 19.0));      // 열린 세션 [9, 21]
        r.feedUntil(20.5 * kSec);
        r.rec.request(req("late", 17.2, 17.5));      // 창 끝 19.5 < 링 최신 20.5 → 바로 마감, 합치지 않음
        r.feedUntil(25 * kSec);
        bool late_alone = false;
        for (const auto& c : r.done) if (c.req.event_id == "late" && c.extra_event_ids.empty()) late_alone = true;
        CHECK(r.done.size() == 2 && late_alone && r.rec.stats().merged == 0,
              "e: %zu clips, late one on its own %d, merged %llu", r.done.size(), late_alone,
              (unsigned long long)r.rec.stats().merged);
    }
    std::printf("[g] merge on: chained requests compare with the primary window -> end grows at most tol\n");
    {
        Rig r(params(true));
        r.feedUntil(20 * kSec);
        // 끝 21.0, 21.8, 22.6, 23.4 (각각 앞 것과 0.8 s 차). 늘어난 끝과 비교하면 4건이 한 클립(23.4 까지)이 된다.
        // 대표 창 기준: c0(21.0)+c1(21.8) / c2(22.6)+c3(23.4) → 2 클립, 첫 클립 끝은 21.8 (+ 마지막 패킷 길이)
        for (int i = 0; i < 4; ++i) r.rec.request(req("c" + std::to_string(i), 17.0, 19.0 + 0.8 * i));
        r.feedUntil(27 * kSec);
        double max_end = 0;
        std::size_t c0_extra = 99;
        for (const auto& c : r.done)
            if (c.req.event_id == "c0") { max_end = endSec(c); c0_extra = c.extra_event_ids.size(); }
        CHECK(r.done.size() == 2 && c0_extra == 1 && max_end <= 21.8 + 0.07,
              "g: %zu clips (want 2: c0+c1, c2+c3), c0 extras %zu, c0 clip ends %.2f s (<= 21.8 + 1 frame)",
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
    std::printf("[i] per-request PRE (Loitering STARTED 3 s) vs Params.pre_ns 8 s\n");
    {
        Rig r(params(true));
        r.feedUntil(20 * kSec);
        auto st = req("started", 16.5, 20.0);   // STARTED: 판정 − 3.5 s, PRE 3 s → 요청 시작 13.5 s
        st.pre_ns = 3 * kSec;
        r.rec.request(st);
        r.rec.request(req("fall", 17.0, 19.0)); // PRE 8 s → 요청 시작 9.0 s (시작 차 4.5 s → 합치지 않음)
        auto st2 = req("started2", 16.6, 20.1); // 같은 순간 다른 사람의 STARTED(같은 PRE) → 합침
        st2.pre_ns = 3 * kSec;
        r.rec.request(st2);
        r.feedUntil(26 * kSec);
        double s_start = -1, f_start = -1;
        std::size_t s_extra = 99;
        for (const auto& c : r.done) {
            if (c.req.event_id == "started") { s_start = c.start_ns() / 1e9; s_extra = c.extra_event_ids.size(); }
            if (c.req.event_id == "fall") f_start = c.start_ns() / 1e9;
        }
        // 시작은 요청 시작 이전의 키프레임(GOP 1 s): STARTED 13.0 s, Fall 9.0 s
        CHECK(s_start >= 12.5 - 1e-6 && s_start <= 13.5 + 1e-6, "i: STARTED clip starts %.2f s (want keyframe in [12.5, 13.5])",
              s_start);
        CHECK(f_start >= 8.0 - 1e-6 && f_start <= 9.0 + 1e-6, "i: Fall clip keeps PRE 8 s, starts %.2f s (want [8.0, 9.0])",
              f_start);
        CHECK(r.done.size() == 2 && s_extra == 1, "i: %zu clips (want 2), same-PRE STARTED pair merged (extra %zu)",
              r.done.size(), s_extra);
        CHECK(!clip::ClipRequest{}.pre_ns, "i: ClipRequest.pre_ns defaults to none (= Params.pre_ns)");
    }
    std::printf("\nclip_merge_check: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
