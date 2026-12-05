#pragma once

#include "clip/clip_spool.hpp"
#include "clip/i_clip_sender.hpp"
#include "transmit/auth_gate.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>

namespace edge::clip {

    /**
     * 클립 업로드 워커: 스풀에서 하나씩 꺼내 보내고 결과에 따라 삭제/보관/dead-letter.
     * 이벤트 전송 워커와 별도 스레드 — 클립(~1 MB) 업로드 동안 메타데이터 FIFO 가 막히지 않게.
     *
     * 정책 (EventForwarder 와 같은 형태):
     *   Ok          → spool.done, backoff 리셋
     *   Transient   → spool.retry(보관), backoff 200 ms → ×2 → 10 s 상한
     *                 (INTERNAL 포함 — 프록시 직접 오류 + RST_STREAM 경로, grpc_status_policy.hpp)
     *                 로그: 끊김 첫 건 warn, 복구 info. 실패가 이어지면 transient_log_every 마다 warn 요약
     *                 (건수·마지막 사유·클립) — 끊김 뒤 침묵하면 nginx 설정 실수가 조용한 무한 재시도가 된다.
     *                 같은 클립만 실패하고 다른 클립은 실제로 나가는 경우(그 클립만 문제)는 끊김으로 보지 않는다:
     *                 "keeping clips" ↔ "reachable again" 이 번갈아 찍히지 않게 그 클립의 재실패는 debug + 요약에만.
     *                 다른 클립이 실패하거나 Unauthorized·Unsupported 를 거치면 다시 첫 warn 대상.
     *                 집계 창은 막힌 클립 없이 성공하거나 마지막 실패에서 한 주기가 지나면 닫힌다.
     *                 앞을 막는 클립(stuck_max_transient > 0 일 때만 — 녹화 조각 업로더가 켠다): 조각 스풀은 오래된
     *                 것부터라 한 조각이 뒤 전체를 막는다. 그래서 같은 클립의 연속 Transient 가운데 **서버가 닿는다고
     *                 확인된 동안의 실패**가 stuck_max_transient 번이 되면 spool.dead 로 보내고 다음 클립으로 간다.
     *                 - 연속 = 같은 클립의 Transient 가 이어지는 동안. 다른 결과(Ok·Permanent·Unauthorized·Unsupported)나
     *                   다른 클립이 끼면 끝나고, 다음 실패부터 0 에서 새로 센다(Unauthorized 뒤는 서버 상태가 바뀐 것).
     *                 - 실패 하나가 세어지는 조건 = 그 실패 시각에 공유 AuthGate 의 lastAccept 가 (a) 이 연속의 첫 실패보다
     *                   뒤이고 (b) stuck_evidence_max_age 안. 연속 중에는 이 업로더가 accept 를 부를 수 없으므로(자기 Ok·
     *                   Permanent 는 연속을 끊는다) 그 accept 는 이벤트 전송이나 이벤트 클립 업로드의 것이다.
     *                   증거보다 앞선 실패는 세지 않는다 — 긴 단절로 연속이 길어진 뒤 서버가 돌아오고 한 번 더 실패한
     *                   것으로는 버리지 않는다(돌아온 뒤의 실패만으로 stuck_max_transient 번을 채워야 한다).
     *                   증거가 없는 실패(조각만 올라가는 조용한 구간·진짜 단절·게이트를 공유하지 않음)는 세지 않고
     *                   지금처럼 backoff 재시도 — 단절을 "이 조각 탓"으로 읽지 않게.
     *                 - accept 하나가 뒷받침하는 실패는 stuckPerAcceptCap = ceil(stuck_max_transient / 2) 번까지만 센다
     *                   (20 → 10). 그 뒤의 실패는 다른 accept 가 올 때까지 세지 않는다. 그래서 stuck_max_transient ≥ 2 면
     *                   서로 다른 accept 가 둘 이상 있어야 차고, 세어진 실패 가운데 floor(stuck_max_transient / 2) 번 이상은
     *                   두 accept 사이(서버가 그 앞뒤로 답한 구간)의 것이다 — 첫 실패 → accept 한 번 → 진짜 단절로는
     *                   차지 않는다. 재시도 간격으로는 이것을 보장할 수 없어 횟수로 막는다: 녹화 중에는 조각이 스풀에 들어올
     *                   때마다(조각 길이마다) notify 가 backoff 대기를 끊고, 전송 중에 온 notify 는 다음 대기를 건너뛰게
     *                   하므로 60 s 안의 실패 수가 설정(조각 길이 2–60 s)에 따라 달라진다.
     *                   "다른 accept" = lastAccept 의 시각이 지금까지 세던 accept 의 시각과 다르다(steady_clock, 같은
     *                   프로세스). 같은 시각에 찍힌 두 accept 는 하나로 본다(덜 세는 쪽). accept 가 실패 사이에 여러 번
     *                   와도 실패 시점에 보이는 마지막 하나만 쓴다. 연속이 새로 시작되면 이 상태도 0 부터다.
     *                   stuck_max_transient = 1 은 예외: 상한이 1 이라 accept 한 번 뒤의 실패 한 번으로 찬다(두 accept
     *                   보장 없음 — "서버가 닿은 뒤 첫 실패에 버린다"를 고른 설정). 2 와 3 은 accept 둘이 필요하다.
     *                 - 한 번 버린 뒤에는 이 업로더의 업로드가 하나 성공(Ok)할 때까지 다시 버리지 않는다(잠금). 이벤트는
     *                   받는데 클립 경로만 죽은 서버에서 조각을 차례로 버리지 않게: 버리는 것은 조각 하나까지고,
     *                   그 뒤 조각은 보관·재시도한다(조건이 다시 차면 warn 한 번).
     *                 남는 한계:
     *                 (1) 잘못 버리는 조각 하나: 이벤트는 받는데 조각 업로드만 실패하는 동안에는 멀쩡한 맨 앞 조각 하나가
     *                     dead/ 로 간다. 서버 고장이 아니어도 생긴다 — 느린 상향 회선(작은 이벤트 RPC 는 지나가고 큰 조각은
     *                     stall·finish timeout 에 걸린다), 재시작 뒤 저장소가 늦게 올라오는 서버(이벤트는 받고 클립 저장만
     *                     UNAVAILABLE). 잠금은 메모리에만 있어 프로세스를 다시 띄우면 하나 더 갈 수 있다. dead/ 의 조각은
     *                     자동으로 다시 보내지 않는다.
     *                 (2) 풀리지 않는 막힘: 조용한 구간(이벤트 accept 없음)의 나쁜 조각은 증거가 쌓일 때까지,
     *                     잠금 중의 나쁜 조각(나쁜 조각이 둘 이어짐)은 맨 앞이 막고 있어 다른 조각이 성공할 수 없으므로
     *                     계속 막는다 — 풀리는 것은 재시작이나, 예전처럼 스풀 상한이 오래된 조각부터 버릴 때다.
     *                 (3) accept 한 번이 뒷받침하는 실패는 stuck_evidence_max_age(60 s) 동안의 것이고 그중에서도 상한
     *                     (위)까지다. backoff 가 상한 10 s 에 있고 notify 가 없으면 60 s 에 6 번 이하 [계산]. 이벤트가
     *                     드물면 그만큼 늦게 찬다.
     *   Unsupported → spool.retry(보관), unsupported_retry(60 s) 간격 — 서버가 클립을 구현하면 자동 재개
     *   Permanent   → spool.dead
     *   Unauthorized → spool.retry(보관), auth 간격(30 s → ×2 → 10 min) 동안 전송 보류. 새 클립 notify 로
     *                 깨어나도 보류 시각 전에는 보내지 않는다(거부될 게 뻔한 전송으로 서버 bcrypt 부하를 만들지 않게).
     *                 첫 거부 error, 이후 auth_log_every 마다 warn 요약, 풀리면 info.
     *                 인증 상태는 AuthGate 로 이벤트 전송 워커와 공유(params.auth_gate) — 한쪽 거부면 양쪽 보류,
     *                 한쪽이 서버 수용(Ok / Permanent)이면 양쪽 해제.
     *   종료 중 실패 → 결과와 무관하게 spool.retry (취소로 생긴 CANCELLED 를 영구 실패로 보지 않음)
     *
     * 종료: stop() 은 진행 중인 전송을 sender.cancel() 로 끊는다 → 느린 서버가 종료를 deadline 만큼 늦추지 않음.
     * 끊긴 클립은 스풀에 남아 다음 실행이 보낸다.
     * 유예 종료(post-freeze J3): stop() 전에 drain(grace) 을 부르면 워커가 평소처럼 보내는 동안 기다린다 — 스풀이 비거나,
     * grace 가 지나거나, abort(종료 중 신호)가 서거나, 유예 중에 서버가 받지 않는 결과(Transient·Unauthorized·
     * Unsupported)를 보거나 인증 보류 중이면 바로 돌아온다(어차피 못 보낼 것을 기다리지 않음). 유예 시작 때 이전 실패
     * 기록은 지우고 backoff 대기 중인 워커를 깨운다 — 막 복구된 서버나 앞 클립만의 실패로 유예를 건너뛰지 않게. 그 뒤 stop() 이 남은 전송을 끊고,
     * 못 보낸 클립은 디스크 스풀에 남는다(유실 없음). 끊긴 스트림은 서버가 total_bytes 검증 전이라 저장하지 않는다(proto 계약).
     */
    class ClipUploader {
    public:
        struct Params {
            std::chrono::milliseconds backoff_base{200};
            std::chrono::milliseconds backoff_max{10000};
            std::chrono::milliseconds unsupported_retry{60000};
            std::chrono::milliseconds idle_tick{1000};   // 할 일 없을 때도 이 주기로 스풀 확인(디스크 복구/외부 변화)
            // 공유 인증 상태(이벤트 전송 워커와 같은 객체). nullptr 이면 아래 값으로 자기 것을 만든다.
            transmit::AuthGate* auth_gate = nullptr;
            std::chrono::milliseconds auth_retry_base{30000};   // auth_gate 가 없을 때만. 하한 AuthGate::kMinBase
            std::chrono::milliseconds auth_retry_max{600000};
            std::chrono::milliseconds auth_log_every{600000};
            // Transient 실패가 이어질 때 warn 요약 주기 (건수·마지막 사유·클립)
            std::chrono::milliseconds transient_log_every{600000};
            // 앞을 막는 클립 dead-letter(위 "앞을 막는 클립"): 서버가 닿는다고 확인된 동안의 연속 Transient 횟수.
            // 0 = 끔(기본 — 이벤트 클립 업로더는 그대로).
            // 조각 업로더는 CLIP_STAY_STUCK_MAX_TRANSIENT(기본 20, pipeline_config.hpp)로 켠다.
            int stuck_max_transient = 0;
            // "다른 RPC 가 통했다"는 증거의 유효 시간: accept 뒤 이 시간 안의 실패만 센다. backoff 상한(10 s)의 여러 배 —
            // 증거 뒤 몇 번 더 실패해도 세어지고, 오래전 성공을 지금의 도달 가능으로 읽지 않을 만큼 짧게.
            std::chrono::milliseconds stuck_evidence_max_age{60000};
        };
        // accept 하나가 뒷받침할 수 있는 실패 수의 상한 = ceil(stuck_max_transient / 2). 2 이상이면 서로 다른 accept 가
        // 둘 이상 있어야 stuck_max_transient 번이 찬다(1 은 상한 1 = accept 한 번으로 참. 위 "앞을 막는 클립").
        static constexpr int stuckPerAcceptCap(int stuck_max_transient) { return stuck_max_transient - stuck_max_transient / 2; }

        struct Stats {
            std::uint64_t sent = 0, transient = 0, unsupported = 0, dead = 0, cancelled = 0, unauthorized = 0;
            std::uint64_t sent_bytes = 0;
            std::uint64_t stuck_dead = 0;   // dead 중 "앞을 막는 클립"으로 보낸 수
            // 마지막 성공 클립의 이벤트 발생 → ack 지연(wall). 실시간 경로 확인용.
            std::int64_t last_lag_ms = 0;
        };

        ClipUploader(Params p, ClipSpool& spool, IClipSender& sender);
        ~ClipUploader();

        void start();
        void stop();

        enum class DrainEnd { Empty, Timeout, Aborted, Unreachable, NotRunning };   // Unreachable = 서버가 받지 않음(미도달·거부)
        struct DrainResult {
            DrainEnd end = DrainEnd::NotRunning;
            std::chrono::milliseconds waited{0};
            std::size_t left = 0;   // 끝났을 때 스풀에 남은 클립 수(전송 중 포함)
        };
        // 메인 스레드에서 stop() 전에. grace <= 0 이면 바로 돌아온다(기존 동작). abort 는 nullptr 가능.
        DrainResult drain(std::chrono::milliseconds grace, const std::atomic<bool>* abort,
                          std::chrono::milliseconds poll = std::chrono::milliseconds(20));
        // 스풀에 새 클립이 들어왔음을 알린다(대기 중이면 즉시 깨움). 어느 스레드에서나.
        void notify();

        // 1건 처리(테스트용 공개). 보낼 게 없거나 인증 거부로 보류 중이면 false.
        bool step();

        Stats stats() const;

    private:
        void run();
        void waitFor(std::chrono::milliseconds d);   // stop/notify 로 깨어날 수 있는 대기

        Params p_;
        ClipSpool& spool_;
        IClipSender& sender_;
        std::thread thread_;
        std::atomic<bool> running_{false};
        std::atomic<bool> stopping_{false};
        std::mutex wm_;
        std::condition_variable wcv_;
        bool woken_ = false;
        std::chrono::milliseconds delay_;
        bool server_down_ = false;   // 상태 전이 로그용
        // 마지막 결과의 막힘 종류(0 = 없음/Ok, 1 Transient, 2 Unauthorized, 3 Unsupported) — drain 용. drain 시작 때 0 으로
        // 지우고(오래전 실패로 유예를 건너뛰지 않게) 그 뒤 관측된 실패로만 끝낸다.
        std::atomic<int> blocked_{0};
        void onTransient(const ClipSpool::Item& item, const std::string& detail);
        // Transient 로그 상태 (업로더 스레드 전용)
        std::string last_failed_name_;        // 마지막으로 Transient 였던 클립 (그 클립이 성공하면 비움)
        // last_failed_name_ 이 실패한 뒤 "다른 클립"이 실제로 성공했다 = 서버는 살아 있고 그 클립만 문제.
        // 다른 클립의 Transient·Unauthorized·Unsupported 로 지운다(서버 상태가 바뀌었을 수 있음).
        bool other_ok_since_fail_ = false;
        std::uint64_t fail_window_count_ = 0;  // 이번 집계 창의 Transient 수 (0 = 창 닫힘)
        std::string fail_window_detail_, fail_window_name_;
        std::chrono::steady_clock::time_point fail_window_since_{}, summary_due_{}, last_fail_at_{};
        // 같은 클립의 연속 Transient (업로더 스레드 전용). 다른 결과·다른 클립이면 새로 센다.
        std::string streak_name_;
        int streak_count_ = 0;       // 이 연속의 실패 수(로그용)
        int streak_reachable_ = 0;   // 그중 서버 도달 증거가 있던 실패 수 — dead-letter 기준
        std::chrono::steady_clock::time_point streak_since_{};   // 이 연속의 첫 실패 시각
        // 지금 세고 있는 accept(시각으로 구분)와 그 accept 로 센 실패 수 — stuckPerAcceptCap 까지. 연속과 함께 지운다.
        std::optional<std::chrono::steady_clock::time_point> streak_accept_at_;
        int streak_per_accept_ = 0;
        int streak_accepts_ = 0;     // 이 연속에서 실패를 뒷받침한 서로 다른 accept 수(로그용)
        // 앞을 막는 클립을 한 번 버린 뒤의 잠금: 업로드 하나가 성공(Ok)할 때까지 다시 버리지 않는다.
        bool stuck_latched_ = false;
        bool stuck_latch_warned_ = false;   // 잠금 중 조건이 다시 찼다는 warn 은 잠금마다 한 번
        // UNAUTHENTICATED 보류 상태 (이벤트 전송 워커와 공유 가능)
        using Clock = transmit::AuthGate::Clock;
        std::unique_ptr<transmit::AuthGate> own_gate_;
        transmit::AuthGate* gate_ = nullptr;
        void onServerAccepted();
        std::atomic<std::uint64_t> sent_{0}, transient_{0}, unsupported_{0}, dead_{0}, cancelled_{0}, sent_bytes_{0},
            unauthorized_{0}, stuck_dead_{0};
        std::atomic<std::int64_t> last_lag_ms_{0};
    };

}