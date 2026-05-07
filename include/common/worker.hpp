#pragma once
#include "common/bounded_queue.hpp"
#include <atomic>
#include <functional>
#include <iostream>
#include <string>
#include <thread>
#include <utility>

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
        std::cout<<"[worker: "<<name_<<"] started\n";
        while (running_.load()) {
            auto item = queue_.pop();
            if (!item) break;
            try {
                handler_(std::move(*item));
            }catch(const std::exception& e) {
                std::cerr << "[worker:" << name_ << "] handler error: "
                         << e.what() << "\n";
            }
        }
        std::cout<<"[worker: "<<name_<<"] stopped\n";
    }

    std::string name_;
    BoundedQueue<T>& queue_;
    Handler handler_;
    std::thread thread_;
    std::atomic<bool> running_{false};
};