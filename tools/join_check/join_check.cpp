// depth–YOLO join 판정 자가 검증 — 카메라·모델·CUDA·GStreamer·서버 없이 돈다.
//
//   ./join_check        # 모든 검사 통과해야 exit 0
//
// common::joinDepth (include/common/frame_join.hpp) 를 가짜 YOLO 큐 + 가짜 시계로 돌린다:
//   1) 같은 프레임이 이미 있음 / 늦게 도착 / 끝내 안 옴(timeout → 가장 가까운 것) / 큐가 계속 빔(miss)
//   2) wait = 0 은 기다리지 않는다(이전 동작)
//   3) depth 가 YOLO 보다 느린 구성: 기다림 없이 가장 가까운 미래 프레임
//   4) 과거·미래 후보 사이 선택, 동률은 과거, 남긴 것은 큐에 그대로
//   5) staleness, 큐 drop(앞을 본 뒤 꺼내는 사이 앞이 밀림)
//   6) 30 fps 흐름 모사: Jetson 형(depth 가 5 ms 먼저) / 노트북 형(depth 233 ms)
//   7) 실제 BoundedQueue: front_apply·wait_nonempty_for·다른 스레드의 늦은 push
#include "common/bounded_queue.hpp"
#include "common/frame_join.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace edge::common;

namespace {

    int g_fail = 0;
    void check(bool ok, const std::string& what) {
        std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
        if (!ok) ++g_fail;
    }

    constexpr std::uint64_t kMs = 1'000'000ULL;

    struct Y {
        std::uint64_t ts = 0;
    };

    // 가짜 YOLO 큐: 시각이 되면 도착하는 예약(arrivals), 용량 초과 시 DropOldest.
    struct FakeSrc {
        explicit FakeSrc(std::uint64_t* c) : clock(c) {}
        std::uint64_t* clock = nullptr;
        std::deque<Y> q;
        std::vector<std::pair<std::uint64_t, Y>> arrivals;   // (도착 시각, 결과) — 도착 시각 오름차순
        std::size_t cap = 4;
        int waits = 0;
        int dropped = 0;
        // evict_at_peek 번째로 앞을 본 직후 한 번, 이 결과를 밀어 넣어 앞을 밀어낸다(peek 과 pop 사이의 DropOldest 모사)
        std::optional<Y> evict_after_peek;
        int evict_at_peek = 1;
        int peeks = 0;
        bool closed = false;   // true = 큐가 닫혔다(종료 중): 기다리지 않고 false 를 돌려준다

        void pushOne(Y y) {
            if (q.size() >= cap) {
                q.pop_front();
                ++dropped;
            }
            q.push_back(y);
        }
        void deliver() {
            while (!arrivals.empty() && arrivals.front().first <= *clock) {
                pushOne(arrivals.front().second);
                arrivals.erase(arrivals.begin());
            }
        }
        std::optional<std::uint64_t> frontTs() {
            deliver();
            if (q.empty()) return std::nullopt;
            const std::uint64_t t = q.front().ts;
            if (evict_after_peek && ++peeks == evict_at_peek) {
                q.pop_front();
                q.push_back(*evict_after_peek);
                evict_after_peek.reset();
            }
            return t;
        }
        std::optional<Y> pop() {
            deliver();
            if (q.empty()) return std::nullopt;
            Y y = q.front();
            q.pop_front();
            return y;
        }
        bool waitNonEmpty(std::chrono::nanoseconds d) {
            ++waits;
            if (closed) return false;
            const std::uint64_t limit = *clock + static_cast<std::uint64_t>(d.count());
            if (!arrivals.empty() && arrivals.front().first <= limit)
                *clock = std::max(*clock, arrivals.front().first);
            else
                *clock = limit;
            deliver();
            return true;
        }
    };

    JoinResult<Y> run(std::uint64_t depth_ts, FakeSrc& s, std::uint64_t wait_ms, std::uint64_t* clock) {
        JoinParams p;
        p.wait = std::chrono::milliseconds(wait_ms);
        return joinDepth<Y>(depth_ts, s, p, [](const Y& y) { return y.ts; }, [clock] { return *clock; });
    }

    void basicCases() {
        std::printf("1) same frame: present / late / never\n");
        {
            std::uint64_t clk = 1000 * kMs;
            FakeSrc s(&clk);
            s.q = {{100 * kMs}};
            const auto r = run(100 * kMs, s, 50, &clk);
            check(r.kind == JoinKind::Exact && r.diff_ns == 0 && !r.waited && !r.stale && r.discarded == 0,
                  "same frame already queued -> exact, no wait");
            check(s.q.empty() && s.waits == 0, "  the result was taken, nothing waited");
        }
        {
            std::uint64_t clk = 1000 * kMs;
            FakeSrc s(&clk);
            s.q = {{67 * kMs}};
            s.arrivals = {{1010 * kMs, {100 * kMs}}};
            const auto r = run(100 * kMs, s, 50, &clk);
            check(r.kind == JoinKind::Exact && r.diff_ns == 0, "same frame arrives 10 ms later -> exact");
            check(r.waited && !r.timed_out && r.waited_ns == 10 * kMs, "  waited 10 ms, no timeout");
            check(r.discarded == 1 && r.yolo && r.yolo->ts == 100 * kMs, "  the older frame was discarded");
        }
        {
            std::uint64_t clk = 1000 * kMs;
            FakeSrc s(&clk);
            s.q = {{67 * kMs}};
            const auto r = run(100 * kMs, s, 50, &clk);
            check(r.kind == JoinKind::Nearest && r.diff_ns == -33 * static_cast<std::int64_t>(kMs),
                  "same frame never arrives -> nearest (one frame older, -33 ms)");
            check(r.waited && r.timed_out && r.waited_ns == 50 * kMs && !r.stale, "  after exactly the wait limit (50 ms)");
        }
        {
            std::uint64_t clk = 1000 * kMs;
            FakeSrc s(&clk);
            const auto r = run(100 * kMs, s, 50, &clk);
            check(r.kind == JoinKind::Miss && !r.yolo && r.timed_out && r.waited_ns == 50 * kMs,
                  "queue stays empty -> miss after the wait limit");
        }
        {
            std::uint64_t clk = 1000 * kMs;
            FakeSrc s(&clk);
            s.arrivals = {{1049 * kMs, {100 * kMs}}};
            const auto r = run(100 * kMs, s, 50, &clk);
            check(r.kind == JoinKind::Exact && r.waited_ns == 49 * kMs && !r.timed_out,
                  "empty queue, same frame arrives 1 ms before the limit -> exact");
        }
    }

    void noWait() {
        std::printf("2) wait = 0 keeps the previous behaviour\n");
        {
            std::uint64_t clk = 1000 * kMs;
            FakeSrc s(&clk);
            s.q = {{67 * kMs}};
            s.arrivals = {{1001 * kMs, {100 * kMs}}};
            const auto r = run(100 * kMs, s, 0, &clk);
            check(r.kind == JoinKind::Nearest && r.diff_ns == -33 * static_cast<std::int64_t>(kMs) && !r.waited &&
                      s.waits == 0 && clk == 1000 * kMs,
                  "older frame queued, same frame 1 ms away -> nearest at once, no wait");
        }
        {
            std::uint64_t clk = 1000 * kMs;
            FakeSrc s(&clk);
            const auto r = run(100 * kMs, s, 0, &clk);
            check(r.kind == JoinKind::Miss && !r.waited && !r.timed_out && s.waits == 0, "empty queue -> miss at once");
        }
    }

    void slowDepth() {
        std::printf("3) depth slower than YOLO: no wait\n");
        std::uint64_t clk = 1000 * kMs;
        FakeSrc s(&clk);
        s.q = {{133 * kMs}, {167 * kMs}, {200 * kMs}, {233 * kMs}};   // 100 은 이미 밀려났다
        const auto r = run(100 * kMs, s, 50, &clk);
        check(r.kind == JoinKind::Nearest && r.diff_ns == 33 * static_cast<std::int64_t>(kMs) && !r.waited && s.waits == 0,
              "queue holds only newer frames -> nearest newer (+33 ms), no wait");
        check(s.q.size() == 3 && s.q.front().ts == 167 * kMs && r.discarded == 0, "  the rest stays for the next depth");
    }

    void olderAndNewer() {
        std::printf("4) choosing between an older and a newer frame\n");
        {
            std::uint64_t clk = 0;
            FakeSrc s(&clk);
            s.q = {{90 * kMs}, {140 * kMs}};
            const auto r = run(100 * kMs, s, 50, &clk);
            check(r.kind == JoinKind::Nearest && r.yolo->ts == 90 * kMs && s.q.size() == 1 && s.q.front().ts == 140 * kMs &&
                      r.discarded == 0 && !r.waited,
                  "older is nearer -> older, the newer one stays queued");
        }
        {
            std::uint64_t clk = 0;
            FakeSrc s(&clk);
            s.q = {{60 * kMs}, {110 * kMs}};
            const auto r = run(100 * kMs, s, 50, &clk);
            check(r.kind == JoinKind::Nearest && r.yolo->ts == 110 * kMs && s.q.empty() && r.discarded == 1,
                  "newer is nearer -> newer, the older one is discarded");
        }
        {
            std::uint64_t clk = 0;
            FakeSrc s(&clk);
            s.q = {{90 * kMs}, {110 * kMs}};
            const auto r = run(100 * kMs, s, 50, &clk);
            check(r.yolo->ts == 90 * kMs && s.q.size() == 1, "same distance -> the older one");
        }
        {
            std::uint64_t clk = 0;
            FakeSrc s(&clk);
            s.q = {{34 * kMs}, {67 * kMs}, {100 * kMs}, {133 * kMs}};
            const auto r = run(100 * kMs, s, 50, &clk);
            check(r.kind == JoinKind::Exact && r.discarded == 2 && s.q.size() == 1 && s.q.front().ts == 133 * kMs,
                  "older frames ahead of the same frame are discarded, newer stays");
        }
        {
            // 기다리는 중에 미래 프레임이 왔다 = 같은 프레임은 오지 않는다 → 한도까지 기다리지 않는다
            std::uint64_t clk = 1000 * kMs;
            FakeSrc s(&clk);
            s.q = {{67 * kMs}};
            s.arrivals = {{1005 * kMs, {133 * kMs}}};
            const auto r = run(100 * kMs, s, 50, &clk);
            check(r.kind == JoinKind::Nearest && r.yolo->ts == 67 * kMs && r.waited && !r.timed_out &&
                      r.waited_ns == 5 * kMs && s.q.size() == 1,
                  "a newer frame arrives while waiting -> stop waiting, nearest (older on a tie), newer stays");
        }
        {
            // 들고 있는 것 없이 기다리던 중 미래 프레임이 왔다: 꺼내지 않는다(그 YOLO 는 자기 depth 와 짝이 된다)
            std::uint64_t clk = 1000 * kMs;
            FakeSrc s(&clk);
            s.arrivals = {{1038 * kMs, {133 * kMs}}};
            const auto r = run(100 * kMs, s, 50, &clk);
            check(r.kind == JoinKind::Miss && !r.yolo && r.waited && !r.timed_out && r.waited_ns == 38 * kMs,
                  "empty queue, a newer frame arrives while waiting -> miss, not the newer frame");
            check(s.q.size() == 1 && s.q.front().ts == 133 * kMs, "  the newer frame stays for its own depth");
        }
        {
            // 기다리던 중 온 미래 프레임이 들고 있는 것보다 가까워도 꺼내지 않는다
            std::uint64_t clk = 1000 * kMs;
            FakeSrc s(&clk);
            s.q = {{30 * kMs}};
            s.arrivals = {{1005 * kMs, {110 * kMs}}};
            const auto r = run(100 * kMs, s, 50, &clk);
            check(r.kind == JoinKind::Nearest && r.yolo->ts == 30 * kMs && r.waited && s.q.size() == 1 &&
                      s.q.front().ts == 110 * kMs,
                  "a nearer newer frame arrives while waiting -> still the held older one, newer stays");
        }
        {
            // 큐가 닫혔다(종료 중): 한도까지 돌지 않는다
            std::uint64_t clk = 1000 * kMs;
            FakeSrc s(&clk);
            s.q = {{67 * kMs}};
            s.closed = true;
            const auto r = run(100 * kMs, s, 50, &clk);
            check(r.kind == JoinKind::Nearest && r.yolo->ts == 67 * kMs && !r.timed_out && s.waits == 1 &&
                      clk == 1000 * kMs,
                  "queue closed while waiting -> nearest at once, one wait call, no spin to the limit");
        }
    }

    void staleAndDrop() {
        std::printf("5) staleness and queue drops\n");
        {
            std::uint64_t clk = 0;
            FakeSrc s(&clk);
            s.q = {{100 * kMs}};
            const auto r = run(500 * kMs, s, 0, &clk);
            check(r.kind == JoinKind::Nearest && r.stale && r.yolo, "400 ms apart -> stale (YOLO alone, no depth)");
        }
        {
            std::uint64_t clk = 0;
            FakeSrc s(&clk);
            s.q = {{200 * kMs}};
            const auto r = run(500 * kMs, s, 0, &clk);
            check(r.kind == JoinKind::Nearest && !r.stale, "exactly 300 ms apart -> not stale");
        }
        {
            // 앞(67, 과거)을 본 직후 큐가 밀려 133 이 앞이 됐다
            std::uint64_t clk = 0;
            FakeSrc s(&clk);
            s.cap = 1;
            s.q = {{67 * kMs}};
            s.evict_after_peek = Y{133 * kMs};
            const auto r = run(100 * kMs, s, 50, &clk);
            check(r.kind == JoinKind::Nearest && r.yolo->ts == 133 * kMs && !r.waited,
                  "front evicted between look and take (older seen, newer taken) -> classified by what was taken");
        }
        {
            // 앞(100, 같은 프레임)을 본 직후 밀려났다 → exact 로 잘못 세지 않는다
            std::uint64_t clk = 0;
            FakeSrc s(&clk);
            s.cap = 1;
            s.q = {{100 * kMs}};
            s.evict_after_peek = Y{133 * kMs};
            const auto r = run(100 * kMs, s, 50, &clk);
            check(r.kind == JoinKind::Nearest && r.diff_ns == 33 * static_cast<std::int64_t>(kMs),
                  "same frame evicted between look and take -> nearest, not exact");
        }
        {
            // 알려진 한계: 미래 쪽이 더 가까워 꺼냈는데 그 사이 큐가 밀려 더 먼 것이 나왔다 → 들고 있던 것을 쓰고
            // 꺼낸 것은 버린다(큐가 가득 찬 순간에만 생긴다)
            std::uint64_t clk = 0;
            FakeSrc s(&clk);
            s.cap = 2;
            s.q = {{95 * kMs}, {104 * kMs}};
            s.evict_after_peek = Y{150 * kMs};
            s.evict_at_peek = 2;
            const auto r = run(100 * kMs, s, 50, &clk);
            check(r.kind == JoinKind::Nearest && r.yolo->ts == 95 * kMs && r.discarded == 1 && s.q.empty(),
                  "newer front evicted between look and take, the taken one is farther -> held one used, taken one lost");
        }
    }

    // 30 fps 흐름을 orchestrator 처럼 돌린다.
    //   depth 결과는 캡처 + depth_lat 에 depth_q(2 칸, DropOldest)로, YOLO 결과는 캡처 + yolo_lat 에 yolo 큐(4 칸)로 온다.
    //   orchestrator 는 depth_q 에서 하나씩 꺼내 join 하고(기다리면 그만큼 시계가 간다) handler_ms 동안 처리한다.
    //   depth_every: depth 가 처리하는 프레임 간격(느린 depth 는 사이 프레임을 건너뛴다). skip: YOLO 가 내지 않는 프레임.
    struct StreamOut {
        JoinStats st;
        int depth_results = 0;
        int depth_dropped = 0;   // depth_q 에서 밀려난 depth 결과
        int exact_after_skip = 0, pairs_after_skip = 0;   // skip 프레임 뒤의 depth 들
    };
    StreamOut stream(std::uint64_t wait_ms, std::uint64_t depth_lat_ms, std::uint64_t yolo_lat_ms, int depth_every,
                     int frames, std::uint64_t handler_ms = 0, int skip = -1) {
        std::uint64_t clk = 0;
        FakeSrc s(&clk);
        const std::uint64_t period = 33 * kMs;
        for (int k = 0; k < frames + 16; ++k)
            if (k != skip) s.arrivals.push_back({k * period + yolo_lat_ms * kMs, {k * period}});
        std::vector<std::pair<std::uint64_t, std::uint64_t>> depth;   // (도착 시각, 캡처 시각)
        for (int k = 0; k < frames; k += depth_every) depth.push_back({k * period + depth_lat_ms * kMs, k * period});
        StreamOut o;
        o.depth_results = static_cast<int>(depth.size());
        std::deque<std::uint64_t> dq;
        std::size_t next = 0;
        for (;;) {
            while (next < depth.size() && depth[next].first <= clk) {
                if (dq.size() >= 2) {
                    dq.pop_front();
                    ++o.depth_dropped;
                }
                dq.push_back(depth[next++].second);
            }
            if (dq.empty()) {
                if (next >= depth.size()) break;
                clk = depth[next].first;   // 다음 depth 결과가 올 때까지 쉰다
                continue;
            }
            const std::uint64_t d = dq.front();
            dq.pop_front();
            const auto r = run(d, s, wait_ms, &clk);
            o.st.add(r);
            if (skip >= 0 && d > static_cast<std::uint64_t>(skip) * period) {
                ++o.pairs_after_skip;
                if (r.kind == JoinKind::Exact) ++o.exact_after_skip;
            }
            clk += handler_ms * kMs;
        }
        return o;
    }

    void streams() {
        std::printf("6) 30 fps streams (depth_q of 2, YOLO queue of 4)\n");
        {
            // Jetson 형: depth 결과가 같은 프레임의 YOLO 결과보다 5 ms 먼저
            const auto a = stream(0, 20, 25, 1, 100, 5).st;
            check(a.exact == 0 && a.older == 99 && a.miss == 1 && a.waited == 0,
                  "depth 5 ms ahead, wait 0 -> never the same frame (99 older, first one a miss)");
            const auto o = stream(50, 20, 25, 1, 100, 5);
            const auto& b = o.st;
            check(b.exact == 100 && b.older == 0 && b.newer == 0 && b.miss == 0 && b.timeouts == 0 && o.depth_dropped == 0,
                  "depth 5 ms ahead, wait 50 -> every pair is the same frame, no depth result dropped");
            check(b.waited == 100 && b.wait_max_ns == 5 * kMs, "  each waits 5 ms, never the limit");
        }
        {
            // YOLO 가 프레임 하나(40)를 내지 않는다: 그 depth 하나만 잃고 다음부터 같은 프레임으로 돌아온다.
            // (기다리던 중 온 미래 프레임을 가져가면 이후 모든 depth 가 한 프레임 미래와 짝이 된다 — newer 가 59.)
            const auto o = stream(50, 20, 25, 1, 100, 5, 40);
            const auto& b = o.st;
            check(b.newer == 0 && b.older == 0, "YOLO skips one frame, wait 50 -> no pair with a later frame afterwards");
            check(b.miss == 1 && b.exact == 99 && o.pairs_after_skip == 59 && o.exact_after_skip == 59,
                  "  one miss (the skipped frame), all 59 depth results after it are exact again");
            check(b.timeouts == 0 && b.wait_max_ns == 38 * kMs && o.depth_dropped == 0,
                  "  the skipped frame waits 38 ms (until the next YOLO result), no depth result dropped");
        }
        {
            // 같은 건너뜀, wait 0: 수정 전 동작 그대로(한 프레임 과거와 짝, 건너뛴 곳에서 한 번 더 miss)
            const auto b = stream(0, 20, 25, 1, 100, 5, 40).st;
            check(b.exact == 0 && b.newer == 0 && b.older == 98 && b.miss == 2, "YOLO skips one frame, wait 0 -> 98 older, 2 misses");
        }
        {
            // YOLO 가 depth 보다 먼저: 기다릴 일이 없다
            const auto a = stream(50, 25, 10, 1, 100, 5).st;
            check(a.exact == 100 && a.waited == 0, "YOLO ahead of depth -> exact without waiting");
        }
        {
            // 노트북 형: depth 233 ms(7 프레임마다 하나), YOLO 10 ms. 큐(4)에는 미래 프레임만 남는다
            const auto a = stream(0, 233, 10, 7, 210, 5).st;
            const auto b = stream(50, 233, 10, 7, 210, 5).st;
            check(b.waited == 0 && b.timeouts == 0, "slow depth (233 ms): the wait limit is never used");
            check(a.exact == b.exact && a.older == b.older && a.newer == b.newer && a.miss == b.miss && a.stale == b.stale,
                  "  same pairs with wait 0 and wait 50");
            check(b.newer == 30 && b.stale == 0, "  30 depth results, each with the nearest newer frame, none stale");
        }
        {
            // YOLO 가 depth 보다 80 ms 늦다(한도 50 ms 보다 큼): orchestrator 가 밀리는 만큼 depth_q(2 칸 = 약 66 ms)가
            // 받아 주므로, 처음 몇 개만 한도에 걸리고 그 뒤로는 같은 프레임과 짝이 된다. depth 결과를 버리지 않는다.
            const auto o = stream(50, 20, 100, 1, 300, 5);
            check(o.st.wait_max_ns <= 50 * kMs && o.depth_dropped == 0 && o.st.exact >= 290 && o.st.timeouts <= 5,
                  "YOLO 80 ms behind depth: absorbed by depth_q, pairs settle on the same frame, no depth result dropped");
        }
        {
            // YOLO 가 depth 보다 180 ms 늦다(depth_q 가 받아 주는 약 66 ms + 한도 50 ms 를 넘음): 매 depth 가 한도까지
            // 기다리고 depth 결과가 밀려 버려진다 — 이 구성에서 wait 의 비용. 수치는 이 모형의 것이다(실측 아님).
            const auto o = stream(50, 20, 200, 1, 300, 5);
            const auto& a = o.st;
            const std::uint64_t answered = a.exact + a.older + a.newer + a.miss;
            std::printf("      YOLO 180 ms behind, wait 50: answered=%llu (exact=%llu older=%llu newer=%llu miss=%llu), "
                        "depth dropped=%d of %d, timeouts=%llu, wait mean=%.1f ms\n",
                        static_cast<unsigned long long>(answered), static_cast<unsigned long long>(a.exact),
                        static_cast<unsigned long long>(a.older), static_cast<unsigned long long>(a.newer),
                        static_cast<unsigned long long>(a.miss), o.depth_dropped, o.depth_results,
                        static_cast<unsigned long long>(a.timeouts), a.waitMeanMs());
            check(a.wait_max_ns <= 50 * kMs && answered + o.depth_dropped == static_cast<std::uint64_t>(o.depth_results),
                  "YOLO 180 ms behind depth: no wait exceeds the limit, every depth result is answered or dropped by depth_q");
            check(o.depth_dropped > 0 && a.timeouts > 100,
                  "  most waits hit the limit and depth results are dropped (the cost of waiting when YOLO lags this far)");
            const auto z = stream(0, 20, 200, 1, 300, 5);
            check(z.depth_dropped == 0 && z.st.waited == 0, "  with wait 0 the same stream drops no depth result");
        }
    }

    void realQueue() {
        std::printf("7) real BoundedQueue\n");
        using Q = BoundedQueue<Y>;
        struct Src {
            Q& q;
            std::optional<std::uint64_t> frontTs() {
                return q.front_apply([](const Y& y) { return y.ts; });
            }
            std::optional<Y> pop() { return q.try_pop(); }
            bool waitNonEmpty(std::chrono::nanoseconds d) {
                q.wait_nonempty_for(d);
                return !q.is_shutdown();
            }
        };
        const auto now = [] {
            return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count());
        };
        {
            Q q(4, Q::DropPolicy::DropOldest);
            check(!q.front_apply([](const Y& y) { return y.ts; }).has_value(), "front_apply on an empty queue -> nothing");
            q.push({7});
            const auto f = q.front_apply([](const Y& y) { return y.ts; });
            check(f && *f == 7 && q.size() == 1, "front_apply reads the front and leaves it queued");
            check(q.wait_nonempty_for(std::chrono::milliseconds(1)), "wait_nonempty_for returns at once when not empty");
        }
        {
            Q q(4, Q::DropPolicy::DropOldest);
            const auto t0 = std::chrono::steady_clock::now();
            const bool got = q.wait_nonempty_for(std::chrono::milliseconds(30));
            const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            check(!got && ms >= 25.0, "wait_nonempty_for times out on an empty queue");
        }
        {
            Q q(4, Q::DropPolicy::DropOldest);
            std::thread t([&] {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                q.shutdown();
            });
            const auto t0 = std::chrono::steady_clock::now();
            const bool got = q.wait_nonempty_for(std::chrono::seconds(5));
            const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            t.join();
            check(!got && ms < 2000.0, "shutdown wakes wait_nonempty_for");
        }
        {
            Q q(4, Q::DropPolicy::DropOldest);
            Src s{q};
            q.push({67 * kMs});
            std::thread t([&] {
                std::this_thread::sleep_for(std::chrono::milliseconds(15));
                q.push({100 * kMs});
            });
            JoinParams p;
            p.wait = std::chrono::milliseconds(500);   // 느린 시험 기기에서도 넉넉하게
            const auto r = joinDepth<Y>(100 * kMs, s, p, [](const Y& y) { return y.ts; }, now);
            t.join();
            // r.waited 는 단언하지 않는다: 이 스레드가 15 ms 넘게 밀리면 기다리기 전에 이미 도착해 있다
            check(r.kind == JoinKind::Exact && !r.timed_out && r.discarded == 1,
                  "another thread pushes the same frame 15 ms later -> exact");
            check(r.waited_ns < 500 * kMs, "  did not wait until the limit");
        }
        {
            Q q(4, Q::DropPolicy::DropOldest);
            Src s{q};
            q.push({67 * kMs});
            JoinParams p;
            p.wait = std::chrono::milliseconds(20);
            const auto r = joinDepth<Y>(100 * kMs, s, p, [](const Y& y) { return y.ts; }, now);
            check(r.kind == JoinKind::Nearest && r.timed_out && r.waited_ns >= 20 * kMs && r.yolo->ts == 67 * kMs,
                  "nothing arrives -> nearest after the limit");
        }
        {
            // 기다리는 중 큐가 닫힌다(종료): 한도(2 s)까지 가지 않는다
            Q q(4, Q::DropPolicy::DropOldest);
            Src s{q};
            std::thread t([&] {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                q.shutdown();
            });
            JoinParams p;
            p.wait = std::chrono::milliseconds(2000);
            const auto t0 = std::chrono::steady_clock::now();
            const auto r = joinDepth<Y>(100 * kMs, s, p, [](const Y& y) { return y.ts; }, now);
            const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            t.join();
            check(r.kind == JoinKind::Miss && !r.timed_out && ms < 1000.0, "shutdown while waiting -> returns at once, miss");
        }
        {
            // 다른 스레드가 가득 찬 큐(4)에 계속 밀어 넣는 중의 join: 조회와 꺼냄 사이에 앞이 바뀌어도
            // 같은 결과를 두 번 주지 않고, exact 는 시각이 같을 때만이다.
            Q q(4, Q::DropPolicy::DropOldest);
            Src s{q};
            constexpr std::uint64_t kN = 200000;
            std::thread t([&] {
                for (std::uint64_t i = 1; i <= kN; ++i) q.push({i * kMs});
            });
            JoinParams p;
            p.wait = std::chrono::milliseconds(1);
            std::uint64_t last = 0, joins = 0, exact = 0;
            bool order_ok = true, kind_ok = true, diff_ok = true;
            while (last < kN * kMs) {
                const std::uint64_t d = last + kMs;   // 방금 받은 것의 다음 프레임을 depth 로
                const auto r = joinDepth<Y>(d, s, p, [](const Y& y) { return y.ts; }, now);
                if (!r.yolo) continue;
                ++joins;
                if (r.yolo->ts <= last) order_ok = false;
                if ((r.kind == JoinKind::Exact) != (r.yolo->ts == d)) kind_ok = false;
                if (r.diff_ns != static_cast<std::int64_t>(r.yolo->ts) - static_cast<std::int64_t>(d)) diff_ok = false;
                if (r.kind == JoinKind::Exact) ++exact;
                last = r.yolo->ts;
            }
            t.join();
            std::printf("      %llu joins against a pushing thread (%llu exact, queue dropped %zu)\n",
                        static_cast<unsigned long long>(joins), static_cast<unsigned long long>(exact), q.dropped());
            check(order_ok, "joins against a pushing thread: results come out once, in order");
            check(kind_ok && diff_ok, "  exact only when the timestamps are equal, diff matches the result taken");
        }
    }

    void statsCase() {
        std::printf("8) JoinStats\n");
        JoinStats st;
        JoinResult<Y> a;
        a.kind = JoinKind::Exact;
        a.yolo = Y{1};
        a.waited = true;
        a.waited_ns = 4 * kMs;
        JoinResult<Y> b;
        b.kind = JoinKind::Nearest;
        b.yolo = Y{1};
        b.diff_ns = -33;
        b.waited = true;
        b.timed_out = true;
        b.waited_ns = 50 * kMs;
        b.discarded = 2;
        JoinResult<Y> c;
        c.kind = JoinKind::Nearest;
        c.yolo = Y{1};
        c.diff_ns = 400;
        c.stale = true;
        JoinResult<Y> d;   // miss
        st.add(a);
        st.add(b);
        st.add(c);
        st.add(d);
        check(st.exact == 1 && st.older == 1 && st.newer == 1 && st.miss == 1 && st.stale == 1, "kinds are counted once each");
        check(st.waited == 2 && st.timeouts == 1 && st.wait_max_ns == 50 * kMs && st.waitMeanMs() == 27.0 &&
                  st.discarded == 2,
              "waits: count, timeouts, mean 27 ms, max 50 ms, discarded 2");
    }

}

int main() {
    basicCases();
    noWait();
    slowDepth();
    olderAndNewer();
    staleAndDrop();
    streams();
    realQueue();
    statsCase();
    std::printf("\n%s (%d failure(s))\n", g_fail == 0 ? "ALL PASS" : "FAILED", g_fail);
    return g_fail == 0 ? 0 : 1;
}
