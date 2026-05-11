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
