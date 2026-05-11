#pragma once
#include "common/bounded_queue.hpp"
#include <atomic>
#include <functional>
#include <string>
#include <thread>
#include <utility>
#include <spdlog/spdlog.h>

namespace edge::common {

template <typename T>
class Worker {
public:
    using Handler = std::function<void(T&&)>;

    Worker(const std::string& name, BoundedQueue<T>& in_queue, Handler handler)
        : name_(std::move(name)),
          queue_(in_queue),
          handler_(std::move(handler)) {}

    ~Worker() {stop();}

    Worker(const Worker&) = delete;
    Worker& operator=(const Worker&) = delete;

    void start() {
        if (running_.exchange(true)) return; //already running
        thread_ = std::thread(&Worker::run, this);
    }

    void stop() {
        if (!running_.exchange(false)) return;
        queue_.shutdown();
        if (thread_.joinable()) thread_.join();
    }

    bool is_running() const {return running_.load();}

private:
    void run() {
        spdlog::info("worker[{}] started", name_);
        while (running_.load()) {
            auto item = queue_.pop();
            if (!item) break;
            try {
                handler_(std::move(*item));
            }catch(const std::exception& e) {
                spdlog::error("worker[{}] handler error: {}", name_, e.what());
            }
        }
        spdlog::info("worker[{}] stopped", name_);
    }

    std::string name_;
    BoundedQueue<T>& queue_;
    Handler handler_;
    std::thread thread_;
    std::atomic<bool> running_{false};
};

} // namespace edge::common
