#include "transmit/auth_gate.hpp"

#include <algorithm>

namespace edge::transmit {

    AuthGate::AuthGate(Params p) : p_(p) {
        p_.base = std::max(p_.base, kMinBase);
        p_.max = std::max(p_.max, p_.base);
        delay_ = p_.base;
    }

    AuthGate::RejectInfo AuthGate::reject(Clock::time_point now) {
        std::lock_guard<std::mutex> lk(m_);
        RejectInfo r;
        ++rejections_;
        if (!blocked_) {
            blocked_ = true;
            since_ = now;
            last_report_ = now;
            since_report_ = 0;
            retry_at_ = now + delay_;
            delay_ = std::min(delay_ * 2, p_.max);
            r.report = Report::First;
        } else {
            ++since_report_;
            // 같은 회차: 다른 워커가 방금 간격을 늘렸다(재시도 시각이 아직 미래) → 다시 늘리지 않는다.
            if (now >= retry_at_) {
                retry_at_ = now + delay_;
                delay_ = std::min(delay_ * 2, p_.max);
            }
            if (now - last_report_ >= p_.log_every) {
                r.report = Report::Summary;
                r.since_last_report = since_report_;
                last_report_ = now;
                since_report_ = 0;
            }
        }
        r.next_in = std::chrono::duration_cast<std::chrono::milliseconds>(retry_at_ - now);
        r.blocked_for = std::chrono::duration_cast<std::chrono::seconds>(now - since_);
        r.rejections = rejections_;
        return r;
    }

    // 알려진 한계(기록만): 결과는 RPC 가 끝난 순서로 들어온다. 보류 전에 출발한 요청의 늦은 accept 가 방금 걸린
    // 보류를 풀 수 있고(반대로 늦은 reject 가 막 풀린 게이트를 다시 걸 수도 있다). 둘 다 다음 회차 결과로 바로잡히므로
    // 요청 시작 시각 비교(세대 번호)까지는 두지 않는다.
    AuthGate::AcceptInfo AuthGate::accept(Clock::time_point now) {
        std::lock_guard<std::mutex> lk(m_);
        AcceptInfo a;
        if (blocked_) {
            a.recovered = true;
            a.blocked_for = std::chrono::duration_cast<std::chrono::seconds>(now - since_);
            a.rejections = rejections_;
        }
        blocked_ = false;
        delay_ = p_.base;
        rejections_ = 0;
        since_report_ = 0;
        last_accept_ = now;
        return a;
    }

    std::optional<AuthGate::Clock::time_point> AuthGate::lastAccept() const {
        std::lock_guard<std::mutex> lk(m_);
        return last_accept_;
    }

    std::optional<AuthGate::Clock::time_point> AuthGate::holdUntil(Clock::time_point now) const {
        std::lock_guard<std::mutex> lk(m_);
        if (blocked_ && now < retry_at_) return retry_at_;
        return std::nullopt;
    }

    bool AuthGate::blocked() const {
        std::lock_guard<std::mutex> lk(m_);
        return blocked_;
    }

}
