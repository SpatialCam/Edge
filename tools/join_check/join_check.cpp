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
        // 앞을 본 직후 한 번, 이 결과를 밀어 넣어 앞을 밀어낸다(peek 과 pop 사이의 DropOldest 모사)
        std::optional<Y> evict_after_peek;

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
            if (evict_after_peek) {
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
        void waitNonEmpty(std::chrono::nanoseconds d) {
            ++waits;
            const std::uint64_t limit = *clock + static_cast<std::uint64_t>(d.count());
            if (!arrivals.empty() && arrivals.front().first <= limit)
                *clock = std::max(*clock, arrivals.front().first);
            else
                *clock = limit;
            deliver();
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
    }

    // 30 fps 흐름. depth 결과는 캡처 + depth_lat 에, YOLO 결과는 캡처 + yolo_lat 에 나온다.
    // depth_every: depth 가 처리하는 프레임 간격(느린 depth 는 사이 프레임을 건너뛴다).
    JoinStats stream(std::uint64_t wait_ms, std::uint64_t depth_lat_ms, std::uint64_t yolo_lat_ms, int depth_every,
                     int frames) {
        std::uint64_t clk = 0;
        FakeSrc s(&clk);
        const std::uint64_t period = 33 * kMs;
        for (int k = 0; k < frames + 16; ++k)
            s.arrivals.push_back({k * period + yolo_lat_ms * kMs, {k * period}});
        JoinStats st;
        for (int k = 0; k < frames; k += depth_every) {
            const std::uint64_t ready = k * period + depth_lat_ms * kMs;
            if (clk < ready) clk = ready;   // orchestrator 가 앞 depth 를 처리하느라 늦으면 그 시각부터
            const auto r = run(k * period, s, wait_ms, &clk);
            st.add(r);
        }
        return st;
    }

    void streams() {
        std::printf("6) 30 fps streams\n");
        {
            // Jetson 형: depth 결과가 같은 프레임의 YOLO 결과보다 5 ms 먼저
            const auto a = stream(0, 20, 25, 1, 100);
            check(a.exact == 0 && a.older == 99 && a.miss == 1 && a.waited == 0,
                  "depth 5 ms ahead, wait 0 -> never the same frame (99 older, first one a miss)");
            const auto b = stream(50, 20, 25, 1, 100);
            check(b.exact == 100 && b.older == 0 && b.newer == 0 && b.miss == 0 && b.timeouts == 0,
                  "depth 5 ms ahead, wait 50 -> every pair is the same frame");
            check(b.waited == 100 && b.wait_max_ns == 5 * kMs, "  each waits 5 ms, never the limit");
        }
        {
            // YOLO 가 depth 보다 먼저: 기다릴 일이 없다
            const auto a = stream(50, 25, 10, 1, 100);
            check(a.exact == 100 && a.waited == 0, "YOLO ahead of depth -> exact without waiting");
        }
        {
            // 노트북 형: depth 233 ms(7 프레임마다 하나), YOLO 10 ms. 큐(4)에는 미래 프레임만 남는다
            const auto a = stream(0, 233, 10, 7, 210);
            const auto b = stream(50, 233, 10, 7, 210);
            check(b.waited == 0 && b.timeouts == 0, "slow depth (233 ms): the wait limit is never used");
            check(a.exact == b.exact && a.older == b.older && a.newer == b.newer && a.miss == b.miss && a.stale == b.stale,
                  "  same pairs with wait 0 and wait 50");
            check(b.newer == 30 && b.stale == 0, "  30 depth results, each with the nearest newer frame, none stale");
        }
        {
            // YOLO 가 한도보다 늦다(80 ms 뒤): 어떤 기다림도 한도를 넘지 않고, depth 마다 답이 나온다.
            // (orchestrator 가 밀리면서 뒤쪽 depth 는 같은 프레임을 만나기도 한다 → exact 수는 단언하지 않는다.)
            const auto a = stream(50, 20, 100, 1, 60);
            check(a.timeouts > 0 && a.wait_max_ns == 50 * kMs && a.exact + a.older + a.newer + a.miss == 60,
                  "YOLO 80 ms behind depth: no wait exceeds the limit, every depth is answered");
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
            void waitNonEmpty(std::chrono::nanoseconds d) { q.wait_nonempty_for(d); }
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
