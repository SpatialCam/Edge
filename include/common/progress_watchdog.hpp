#pragma once

#include <chrono>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>

namespace edge::common {

    /**
     * "진행이 멈추면 한 번 알림" 감시자. arm(limit) 으로 기한을 다시 잡고(진행이 있을 때마다), 기한까지 다음 arm 이
     * 없으면 fire 를 감시 스레드에서 한 번 부른다. arm(0) = 해제(기한 없음).
     *
     * 쓰는 곳: 클립 업로드 스트림(GrpcClipSender). 고정 전체 deadline(60 s)만으로는 끊긴 연결을 늦게 안다 — 느리지만
     * 살아 있는 링크(125 KB/s)는 끝까지 보내되, 조각 하나가 오래 막히거나 서버 응답이 오지 않으면 일찍 끊는다.
     * HTTP/2 keepalive ping 과 달리 서버 설정(grpc-java permitKeepAliveTime 기본 5 분 — 넘으면 GOAWAY
     * too_many_pings)이 필요 없다.
     *
     * 스레드: arm/fired 는 어느 스레드에서나. fire 는 감시 스레드에서 lock 밖에서 불린다 — fire 가 쓰는 대상
     * (예: ClientContext)은 이 객체보다 오래 살아야 한다(선언 순서로 보장: 대상 먼저, 감시자 나중).
     * 소멸자는 감시 스레드를 멈추고 join 한다(진행 중인 fire 가 끝날 때까지 기다림).
     */
    class ProgressWatchdog {
    public:
        using Clock = std::chrono::steady_clock;

        explicit ProgressWatchdog(std::function<void()> fire) : fire_(std::move(fire)), t_([this] { run(); }) {}

        ~ProgressWatchdog() {
            {
                std::lock_guard<std::mutex> lk(m_);
                stop_ = true;
            }
            cv_.notify_all();
            t_.join();
        }

        ProgressWatchdog(const ProgressWatchdog&) = delete;
        ProgressWatchdog& operator=(const ProgressWatchdog&) = delete;

        // 지금부터 limit 안에 다음 arm 이 없으면 fire. limit <= 0 이면 해제. 이미 fire 했으면 무시(한 번만).
        void arm(std::chrono::milliseconds limit) {
            {
                std::lock_guard<std::mutex> lk(m_);
                if (fired_) return;
                if (limit.count() > 0) due_ = Clock::now() + limit;
                else due_.reset();
            }
            cv_.notify_all();
        }

        bool fired() const {
            std::lock_guard<std::mutex> lk(m_);
            return fired_;
        }

    private:
        void run() {
            std::unique_lock<std::mutex> lk(m_);
            while (!stop_) {
                if (!due_) {
                    cv_.wait(lk);
                    continue;
                }
                const auto due = *due_;
                cv_.wait_until(lk, due);
                // 깨어난 사이 arm 으로 기한이 바뀌었거나 해제·종료됐으면 다시 본다
                if (stop_ || !due_ || *due_ != due || Clock::now() < due) continue;
                fired_ = true;
                due_.reset();
                lk.unlock();
                if (fire_) fire_();
                lk.lock();
            }
        }

        std::function<void()> fire_;
        mutable std::mutex m_;
        std::condition_variable cv_;
        bool stop_ = false, fired_ = false;
        std::optional<Clock::time_point> due_;
        std::thread t_;   // 마지막 멤버: 위 상태가 모두 만들어진 뒤 시작
    };

}  // namespace edge::common
