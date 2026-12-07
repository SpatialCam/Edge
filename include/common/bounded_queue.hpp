#pragma once
#include <condition_variable>
#include <mutex>
#include <optional>
#include <queue>
#include <atomic>
#include <chrono>
#include <utility>

namespace edge::common {

template <typename T>
class BoundedQueue
{
public:
    enum class DropPolicy{DropOldest, DropNewest};

    explicit BoundedQueue(size_t capacity, DropPolicy policy = DropPolicy::DropOldest):
    capacity_(capacity), policy_(policy){}


    BoundedQueue(const BoundedQueue&) = delete;
    BoundedQueue& operator=(const BoundedQueue&) = delete;

    /**
     * @Consumer: push. if(full): processing on policy
     * @return if(item dropped): false, else: true
     */
    bool push(T item) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (q_.size() >= capacity_) {
                if (policy_ == DropPolicy::DropOldest) {
                    q_.pop();
                    ++dropped_;
                    q_.push(std::move(item));
                    cv_.notify_one();
                    return true;
                } else {
                    ++dropped_;
                    return false; //새 거 안 넣음
                }
            }
            q_.push(std::move(item));
        }
        cv_.notify_one();
        return true;
    }

    /**
     * @Consumer block pop, if(empty) wait
     * @return nullopt when shutdown
     */
    std::optional<T> pop() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this] { return !q_.empty() || shutdown_; });
        if (q_.empty()) return std::nullopt; // shutdown state

        T item = std::move(q_.front());
        q_.pop();
        return item;

    }

    /**
     * non-blocking pop. 비어있으면 즉시 nullopt (wait 안 함).
     *
     * 용도: orchestrator 처럼 한 큐(depth_q)에 blocking pop 으로 대기하면서
     *       다른 큐(yolo_q)를 짝 맞추기 위해 비파괴적으로 훑어야 할 때.
     *       blocking pop() 으로 yolo_q 를 기다리면 depth 트리거와 엇갈려
     *       데드락/지연이 생기므로, 있으면 꺼내고 없으면 바로 빠져나온다.
     *
     * shutdown 과 무관: 비어있으면 (shutdown 여부와 상관없이) nullopt.
     * "큐를 앞에서 하나씩 꺼내며 조건을 찾는" 패턴은 호출자가 이 메서드를
     * 반복 호출해서 구성 (큐는 조건/정책을 알지 않음 — SRP).
     *
     */
    std::optional<T> try_pop() {
        std::lock_guard<std::mutex> lk(mu_);
        if (q_.empty()) return std::nullopt;

        T item = std::move(q_.front());
        q_.pop();
        return item;
    }

    /**
     * non-blocking 비파괴 조회. front 원소의 복사본을 반환(큐에서 안 뺌).
     * 비어있으면 nullopt.
     *
     * 안전성: 단일 소비자 전제. 큐가 가득 차지 않은 동안에는 같은 스레드가 peek 후
     *        try_pop 하는 사이 front 가 바뀌지 않는다 (push 는 뒤에 붙음, FIFO).
     *        주의: DropOldest 로 가득 찬 큐에 push 가 오면 front 가 밀려난다 → peek 한 것과
     *        try_pop 한 것이 다를 수 있다. 꺼낸 원소로 다시 확인할 것.
     */
    std::optional<T> peek() const {
        std::lock_guard<std::mutex> lk(mu_);
        if (q_.empty()) return std::nullopt;
        return q_.front(); // copy
    }

    /**
     * non-blocking 비파괴 조회의 복사 없는 형태: front 원소에 f 를 적용한 값만 돌려준다(비면 nullopt).
     * f 는 잠금 안에서 불린다 → 필드 하나를 읽는 정도로 짧게, 이 큐를 다시 부르지 말 것.
     */
    template <typename F>
    auto front_apply(F&& f) const -> std::optional<decltype(f(std::declval<const T&>()))> {
        std::lock_guard<std::mutex> lk(mu_);
        if (q_.empty()) return std::nullopt;
        return f(q_.front());
    }

    /**
     * 원소가 생기거나 timeout 이 지날 때까지 기다린다(꺼내지 않음). shutdown 이면 바로 돌아온다.
     * @return 돌아온 시점에 원소가 있으면 true.
     *
     * 용도: orchestrator 가 depth 를 들고 같은 프레임의 yolo 결과를 잠깐 기다릴 때(common/frame_join.hpp).
     * 단일 소비자 전제 — 다른 소비자가 pop() 으로 같이 기다리면 notify_one 이 이쪽에만 올 수 있다.
     */
    template <typename Rep, typename Period>
    bool wait_nonempty_for(const std::chrono::duration<Rep, Period>& timeout) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait_for(lk, timeout, [this] { return !q_.empty() || shutdown_; });
        return !q_.empty();
    }

    /**
     * 종료 신호
     */
    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            shutdown_ = true;
        }
        cv_.notify_all();
    }

    size_t size() const {
        std::lock_guard<std::mutex> lk(mu_);
        return q_.size();
    }

    size_t dropped() const {return dropped_.load();}
    size_t capacity() const {return capacity_;}

    /**
     * timed pop. 최대 timeout 까지 기다린다.
     * @return 원소, 또는 nullopt (timeout 이거나, shutdown 이고 비어 있음).
     *         둘의 구분이 필요하면 is_shutdown() 을 본다.
     *
     * 용도: 전송 워커처럼 "새 원소" 와 "시간 경과(재시도 시각 도래)" 두 가지에
     *       모두 깨어나야 하는 소비자. pop() 은 원소가 올 때까지 무한 대기라
     *       backoff 만료를 놓치고, try_pop + sleep 은 shutdown 에 늦게 반응한다.
     * shutdown 후에도 남은 원소는 계속 꺼내 준다(pop() 과 같은 의미).
     */
    template <typename Rep, typename Period>
    std::optional<T> pop_for(const std::chrono::duration<Rep, Period>& timeout) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait_for(lk, timeout, [this] { return !q_.empty() || shutdown_; });
        if (q_.empty()) return std::nullopt;   // timeout, 또는 shutdown + 비어 있음

        T item = std::move(q_.front());
        q_.pop();
        return item;
    }

    bool is_shutdown() const {
        std::lock_guard<std::mutex> lk(mu_);
        return shutdown_;
    }

private:
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::queue<T> q_;
    size_t capacity_;
    DropPolicy policy_;
    bool shutdown_ = false;
    std::atomic<size_t> dropped_{0};
};

} // namespace edge::common
