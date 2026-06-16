#pragma once
#include <condition_variable>
#include <mutex>
#include <optional>
#include <queue>
#include <atomic>
#include <cstddef>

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
     * 안전성: 단일 소비자 전제. 같은 스레드가 peek 후 try_pop 하므로 그 사이
     *        front 가 바뀌지 않음 (push 는 뒤에 붙어 front 불변, FIFO).
     */
    std::optional<T> peek() const {
        std::lock_guard<std::mutex> lk(mu_);
        if (q_.empty()) return std::nullopt;
        return q_.front(); // copy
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
