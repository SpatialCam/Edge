#pragma once
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>

namespace edge::common {

    /**
     * depth 결과 하나에 YOLO 결과 하나를 짝짓는 판정 (orchestrator 의 join).
     *
     * 같은 프레임 = 캡처 시각(timestamp_ns)이 같은 것. 한 FrameHandle 이 YOLO·depth 두 큐로 복사되므로 두 결과의
     * timestamp_ns 는 같은 프레임이면 정확히 같다. frame_id 대신 시각을 키로 쓴다: 입력 재시작 뒤에도 단조이고
     * staleness 게이트와 같은 단위다.
     *
     * 규칙 (depth 가 페이스 메이커, YOLO 큐는 시각 오름차순):
     *   1) 앞의 YOLO 가 depth 보다 과거: 꺼내 들고 있는다(같은 프레임이 끝내 안 오면 이것이 가장 가까운 후보).
     *   2) 같은 시각: 그것과 짝(Exact). 들고 있던 과거 것은 버린다.
     *   3) depth 보다 미래: 같은 프레임의 YOLO 는 오지 않는다(drop 됐거나 YOLO 가 건너뜀). 더 기다리지 않는다.
     *      a) 기다린 적 없이 만났다(들어올 때 이미 큐에 있었다): 들고 있는 것과 비교해 더 가까운 쪽(Nearest).
     *         미래 쪽이 더 멀면 큐에 남겨 다음 depth 가 쓴다.
     *      b) 기다리던 중에 왔다: 꺼내지 않는다(그 YOLO 는 자기 depth 와 짝이 될 것). 들고 있는 과거 것으로(Nearest),
     *         없으면 Miss — depth 결과 하나를 잃는 대신 다음 depth 부터 같은 프레임 짝으로 돌아온다.
     *   4) 큐가 비었다: 같은 프레임의 YOLO 가 아직 추론 중일 수 있다 → wait 한도까지 기다린다. 한도를 넘기면
     *      들고 있는 과거 것으로(Nearest), 그것도 없으면 Miss. 큐가 닫혔으면(종료 중) 기다리지 않는다.
     *   거리가 같으면 과거 쪽(먼저 든 쪽)을 쓴다.
     *
     * wait = 0 이면 4) 에서 기다리지 않는다 = 이 판정이 들어오기 전의 "가장 가까운 것" 동작과 같다.
     * depth 가 YOLO 보다 느린 구성(큐에 이미 미래 YOLO 가 있음)에서는 3a) 로 끝나 기다림이 생기지 않는다.
     *
     * 기다리는 동안 orchestrator 는 depth_q 를 비우지 못한다. depth_q 는 2 칸이라, YOLO 가 depth 보다 대략
     * "두 프레임 + wait" 넘게 늦는 상태가 이어지면 매 depth 가 한도까지 기다리고 depth 결과가 밀려 버려진다
     * (로그의 wait_timeout·drops: depth_q). 그때는 wait 를 0 으로.
     *
     * 큐는 DropOldest 라 앞을 본 뒤 꺼내는 사이에 앞 원소가 밀려날 수 있다 → 꺼낸 원소의 실제 시각으로 다시 분류한다.
     */
    struct JoinParams {
        std::chrono::nanoseconds wait{std::chrono::milliseconds(50)};
        std::uint64_t max_staleness_ns = 300ULL * 1000ULL * 1000ULL;
    };

    enum class JoinKind { Miss, Exact, Nearest };

    template <class Y>
    struct JoinResult {
        std::optional<Y> yolo;           // Miss 면 없음
        JoinKind kind = JoinKind::Miss;
        std::int64_t diff_ns = 0;        // yolo − depth (음수 = YOLO 가 과거 프레임)
        bool stale = false;              // |diff| > max_staleness → depth 를 붙이지 않는다(YOLO 단독)
        bool waited = false;             // 빈 큐를 기다렸다
        bool timed_out = false;          // 기다렸지만 같은 프레임이 오지 않았다
        std::uint64_t waited_ns = 0;
        std::size_t discarded = 0;       // 짝 없이 버린 YOLO 결과 수
    };

    /**
     * @param depth_ts  depth 결과의 캡처 시각
     * @param src       YOLO 큐. 필요한 멤버:
     *                    std::optional<std::uint64_t> frontTs()   앞 원소의 시각(비파괴), 비면 nullopt
     *                    std::optional<Y> pop()                   앞 원소를 꺼냄(non-blocking)
     *                    bool waitNonEmpty(std::chrono::nanoseconds)  원소가 오거나 시간이 지날 때까지 대기.
     *                                                             false = 더 오지 않는다(종료 중) → 기다림을 끝낸다
     * @param ts_of     Y → timestamp_ns
     * @param now_ns    단조 시계(ns). 시험에서 가짜 시계를 넣는다.
     */
    template <class Y, class Source, class TsOf, class NowNs>
    JoinResult<Y> joinDepth(std::uint64_t depth_ts, Source& src, const JoinParams& p, TsOf ts_of, NowNs now_ns) {
        JoinResult<Y> r;
        std::optional<Y> held;
        std::uint64_t held_ts = 0;
        const auto dist = [depth_ts](std::uint64_t t) { return t > depth_ts ? t - depth_ts : depth_ts - t; };
        // 후보 하나를 받아 더 가까운 쪽을 남긴다(같으면 먼저 든 쪽). 버린 쪽은 센다.
        const auto offer = [&](Y&& y) {
            const std::uint64_t t = ts_of(y);
            if (!held || dist(t) < dist(held_ts)) {
                if (held) ++r.discarded;
                held = std::move(y);
                held_ts = t;
            } else {
                ++r.discarded;
            }
        };

        const std::uint64_t wait_ns = p.wait.count() > 0 ? static_cast<std::uint64_t>(p.wait.count()) : 0;
        std::uint64_t wait_start = 0;
        bool exact = false;
        bool closed = false;
        for (;;) {
            const std::optional<std::uint64_t> front = src.frontTs();
            if (!front) {
                if (wait_ns == 0 || closed) break;
                const std::uint64_t t = now_ns();
                if (!r.waited) {
                    r.waited = true;
                    wait_start = t;
                }
                r.waited_ns = t - wait_start;
                if (r.waited_ns >= wait_ns) {
                    r.timed_out = true;
                    break;
                }
                // false = 더 오지 않는다(종료 중) → 남은 것이 없으면 한도까지 돌지 않고 끝낸다
                if (!src.waitNonEmpty(std::chrono::nanoseconds(wait_ns - r.waited_ns))) closed = true;
                continue;
            }
            if (*front > depth_ts) {
                // 미래 프레임. 어느 쪽이든 여기서 끝.
                // 기다리던 중에 온 것이면 꺼내지 않는다: 그 YOLO 는 곧 올 자기 depth 와 같은 프레임으로 짝이 된다.
                // 꺼내 쓰면 다음 depth 가 짝을 잃고 다시 빈 큐를 기다려 그다음 프레임을 가져가고… 매 depth 가 한 프레임
                // 미래와 짝이 되는 상태로 굳는다(YOLO 가 프레임 하나를 건너뛴 뒤). 들고 있는 과거 것이 있으면 그것으로,
                // 없으면 이 depth 는 Miss.
                if (r.waited) break;
                // 들어올 때 이미 미래가 있었다(depth 가 YOLO 보다 느림): 더 가까울 때만 꺼낸다.
                // 한계: 앞을 본 뒤 큐가 밀려 더 먼 것이 나오면 offer 가 그것을 버린다(큐가 가득 찬 순간에만).
                if (!held || dist(*front) < dist(held_ts)) {
                    if (auto y = src.pop()) offer(std::move(*y));
                }
                break;
            }
            auto y = src.pop();
            if (!y) continue;   // 단일 소비자라 일어나지 않지만, 비었으면 위에서 다시 판단
            const std::uint64_t t = ts_of(*y);
            if (t == depth_ts) {
                if (held) ++r.discarded;
                held = std::move(*y);
                held_ts = t;
                exact = true;
                break;
            }
            offer(std::move(*y));
            if (t > depth_ts) break;   // 꺼내는 사이 앞이 밀려 미래 것이 나왔다 → 같은 프레임은 이미 지나갔다
        }
        if (r.waited) r.waited_ns = now_ns() - wait_start;

        if (!held) return r;
        r.kind = exact ? JoinKind::Exact : JoinKind::Nearest;
        r.diff_ns = held_ts >= depth_ts ? static_cast<std::int64_t>(held_ts - depth_ts)
                                        : -static_cast<std::int64_t>(depth_ts - held_ts);
        r.stale = dist(held_ts) > p.max_staleness_ns;
        r.yolo = std::move(held);
        return r;
    }

    // 주기 로그·종료 요약용 누계. orchestrator 스레드 전용.
    struct JoinStats {
        std::uint64_t exact = 0;      // 같은 프레임
        std::uint64_t older = 0;      // YOLO 가 과거 프레임 (diff < 0)
        std::uint64_t newer = 0;      // YOLO 가 미래 프레임 (diff > 0)
        std::uint64_t miss = 0;
        std::uint64_t stale = 0;
        std::uint64_t waited = 0;     // 빈 큐를 기다린 횟수
        std::uint64_t timeouts = 0;   // 그중 한도를 넘긴 횟수
        std::uint64_t discarded = 0;
        std::uint64_t wait_total_ns = 0;
        std::uint64_t wait_max_ns = 0;

        template <class Y>
        void add(const JoinResult<Y>& r) {
            if (r.waited) {
                ++waited;
                wait_total_ns += r.waited_ns;
                if (r.waited_ns > wait_max_ns) wait_max_ns = r.waited_ns;
            }
            if (r.timed_out) ++timeouts;
            discarded += r.discarded;
            if (r.kind == JoinKind::Miss) {
                ++miss;
                return;
            }
            if (r.stale) ++stale;
            if (r.kind == JoinKind::Exact) ++exact;
            else if (r.diff_ns < 0) ++older;
            else ++newer;
        }
        // 짝은 골랐지만 쓰지 않고 버린 경우(입력 컷 이전 결과): 기다림·버린 수만 센다(짝 종류에는 넣지 않는다).
        template <class Y>
        void addUnused(const JoinResult<Y>& r) {
            if (r.waited) {
                ++waited;
                wait_total_ns += r.waited_ns;
                if (r.waited_ns > wait_max_ns) wait_max_ns = r.waited_ns;
            }
            if (r.timed_out) ++timeouts;
            discarded += r.discarded + (r.yolo ? 1 : 0);
        }
        double waitMeanMs() const { return waited ? wait_total_ns / 1e6 / static_cast<double>(waited) : 0.0; }
    };

}
