#pragma once

#include <chrono>
#include <cstdint>
#include <mutex>
#include <optional>

namespace edge::transmit {

    /**
     * 기기 인증 거부(UNAUTHENTICATED) 상태 — 이벤트 전송 워커와 클립 업로드 워커가 공유한다.
     *
     * 자격 증명은 기기 단위라 한쪽이 거부되면 다른 쪽도 같은 결과다. 따로 두면 두 워커가 각자 backoff 를 돌려
     * 서버에 거부될 요청(TLS 연결 + bcrypt 검증)을 두 배로 보낸다. 그래서:
     *   - 한쪽이 Unauthorized → 양쪽 보류 (holdUntil 이 재시도 시각을 돌려줌)
     *   - 한쪽이 서버 수용 신호(Ok, 또는 인증을 통과해야 나오는 Permanent = PERMISSION_DENIED 등) → 양쪽 해제
     *   - 보류가 끝난 시각에 두 워커가 같이 보내 둘 다 거부돼도 간격은 한 번만 늘린다(같은 회차)
     *
     * 간격: base → ×2 → max. base 하한 kMinBase(설정 오류 0/수 ms 로 서버를 두드리지 않게).
     * 로그는 호출한 워커가 남긴다 — 이 클래스는 "무엇을 남길지"(첫 거부 / 요약 / 조용히)만 정해 준다.
     * 스레드: 모든 메서드 thread-safe (mutex).
     */
    class AuthGate {
    public:
        using Clock = std::chrono::steady_clock;
        static constexpr std::chrono::milliseconds kMinBase{100};

        struct Params {
            std::chrono::milliseconds base{30000};
            std::chrono::milliseconds max{600000};
            std::chrono::milliseconds log_every{600000};   // 거부가 이어질 때 요약 주기
        };

        enum class Report {
            First,     // 이번 구간의 첫 거부 → error
            Summary,   // 요약 주기 도래 → warn
            Quiet,     // 그 외 → debug
        };
        struct RejectInfo {
            Report report = Report::Quiet;
            std::chrono::milliseconds next_in{0};   // 보류 해제까지 (재시도 시각 - now)
            std::chrono::seconds blocked_for{0};    // 이번 구간이 시작된 뒤 지난 시간
            std::uint64_t rejections = 0;           // 이번 구간 누적 거부 수 (양쪽 합)
            std::uint64_t since_last_report = 0;    // 마지막 First/Summary 이후 거부 수
        };
        struct AcceptInfo {
            bool recovered = false;                 // 보류 중이었다가 풀림 → info
            std::chrono::seconds blocked_for{0};
            std::uint64_t rejections = 0;           // 풀린 구간의 거부 수
        };

        AuthGate() : AuthGate(Params{}) {}
        explicit AuthGate(Params p);

        RejectInfo reject(Clock::time_point now);
        AcceptInfo accept(Clock::time_point now);
        // 보류 중이고 아직 재시도 시각 전이면 그 시각, 아니면 nullopt.
        std::optional<Clock::time_point> holdUntil(Clock::time_point now) const;
        bool blocked() const;
        // 마지막으로 서버가 요청을 받아 준 시각(accept 가 불린 시각). 한 번도 없으면 nullopt.
        // 이 게이트를 공유하는 워커(이벤트 전송·이벤트 클립·녹화 조각)가 서로 "다른 RPC 는 지금 통한다"를 아는 유일한 통로다
        // — 조각 업로더가 앞을 막는 조각을 dead-letter 할지 정할 때 쓴다(clip_uploader.hpp).
        std::optional<Clock::time_point> lastAccept() const;
        const Params& params() const { return p_; }

    private:
        Params p_;
        mutable std::mutex m_;
        bool blocked_ = false;
        std::chrono::milliseconds delay_;
        Clock::time_point retry_at_{};
        Clock::time_point since_{};
        Clock::time_point last_report_{};
        std::optional<Clock::time_point> last_accept_;
        std::uint64_t rejections_ = 0;
        std::uint64_t since_report_ = 0;
    };

}
