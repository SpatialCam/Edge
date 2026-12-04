#pragma once

#include "common/bounded_queue.hpp"
#include "transmit/auth_gate.hpp"
#include "transmit/event_stamp.hpp"
#include "transmit/i_event_sender.hpp"
#include "transmit/i_event_store.hpp"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace edge::graph { struct Event; }

namespace edge::transmit {

    /**
     * 이벤트 전송 워커 (store-and-forward, 설계문서 RedisLocalCache 의 drainQueue/syncWithServer).
     *
     * 한 스레드가 두 일을 번갈아 한다:
     *   수용(accept): event_queue 에서 꺼내 스탬프 → 직렬화 → 저장소에 append
     *   배출(drain) : 가장 오래된 것부터 1건씩 서버로 → 성공하면 지움 (FIFO, in-flight 1건)
     * 스레드를 하나로 둔 이유: redisContext 가 thread-safe 가 아니고, FIFO + in-flight 1건이면
     * 병렬 전송의 이득이 없다. 대부분 대기(cv/RPC/backoff)라 CPU 부담도 없다.
     *
     * 보관 계층 (위에서부터 사용):
     *   1) 저장소(IEventStore, Redis) — 재시작/정전에도 남음. nullptr 이면 사용 안 함.
     *   2) 메모리 deque(memory_capacity) — 저장소가 없거나 죽었을 때. 프로세스 종료 시 소실.
     *      가득 차면 가장 오래된 것부터 버림(카운트). 저장소가 살아나면 순서대로 옮긴다.
     * 서버가 죽어도 "N회 후 drop" 하지 않는다 — 보관 상한 안에서 복구까지 재시도.
     *
     * 결과 분류(IEventSender):
     *   Ok        → 제거, backoff 해제
     *   Transient → 보관 유지, backoff(base→×2→max) 후 같은 레코드부터 재시도
     *   Permanent → 저장소면 dead-letter 로, 메모리면 로그 후 폐기. 다음 레코드로 진행.
     *               dead-letter 에는 DeadLetterFilter 를 거친 사본을 넣는다(다시 보내지 않을 레코드에서 장면 사진을 뺌).
     *               큰 레코드 안전망: 같은 레코드가 big_record_bytes 보다 크고 RESOURCE_EXHAUSTED 를
     *               big_record_max_exhausted 번 잇달아 받으면 그 레코드만 dead-letter 로 옮기고 다음으로 진행한다
     *               (수신 쪽이 못 받는 크기의 메시지는 재시도해도 같고, 맨 앞을 막으면 뒤가 전부 멈춘다).
     *               그보다 작은 레코드의 RESOURCE_EXHAUSTED 는 과부하·rate limit 로 보고 지금처럼 계속 재시도한다.
     *               지금 배포에서 이 코드가 오는 경로(12-04 확인)는 Params::big_record_bytes 주석 참고.
     *   Unauthorized → 보관 유지, auth backoff(30 s → ×2 → 10 min) 후 같은 레코드부터 재시도.
     *               기기 자격 증명 문제라 모든 레코드가 같은 결과 — 레코드를 버리면 backlog 전체가 사라진다.
     *               간격이 긴 이유: 실패마다 TLS 연결 + 서버 bcrypt 검증 비용이 든다(즉시 실패 경로 없음).
     *               첫 거부는 error, 이후 auth_log_every 마다 warn 요약, 풀리면 info.
     *               인증 상태는 AuthGate 로 클립 업로더와 공유(params.auth_gate): 한쪽이 거부되면 양쪽 보류,
     *               한쪽이 서버 수용(Ok, 또는 인증 통과 뒤에만 나오는 Permanent)을 받으면 양쪽 해제.
     *
     * 진단: unavailable_hint 가 있으면(TLS 켜짐) Transient 가 unavailable_hint_after 이상 이어질 때
     * error 로 점검 항목을 남긴다 — 인증서 오류(신뢰 못 하는 CA, 이름 불일치, 만료, 시계)는 gRPC 클라이언트에
     * 단절과 같은 UNAVAILABLE 로만 오기 때문.
     *
     * RPC 소요시간: Ok 인 sendOnce 의 소요시간을 최근 rpc_latency_window 건 기억해 주기 로그·종료 로그에
     * p50/p95/max 로 남긴다 (T_meta 의 RPC 구간 측정용).
     *
     * 전달 보장: at-least-once. 중복 경로(서버 저장 후 ack 유실, 저장소 timeout 후
     * 메모리 경로 사용 등)는 서버가 event_id 로 흡수한다.
     *
     * 종료(stop): 큐에 남은 이벤트는 수용(저장소에 영속)까지만 하고 전송은 더 하지 않는다
     * (서버가 죽어 있으면 RPC deadline 만큼 종료가 늦어지므로). 저장소 레코드는 다음
     * 실행에서 이어 보낸다. 메모리 레코드는 저장소로 옮겨 보고, 못 옮긴 수를 로그로 남긴다.
     */
    class EventForwarder {
    public:
        // Event + 스탬프 → 직렬화 bytes. proto 의존을 이 클래스 밖에 둔다
        // (USE_GRPC=OFF 빌드/단위 테스트에서도 컴파일). 예외는 잡아서 카운트.
        using Encoder = std::function<std::string(const graph::Event&, const EventStamp&)>;

        struct Params {
            std::string camera_id = "cam-01";              // event_id 접두사
            std::chrono::milliseconds backoff_base{200};
            // 장기 단절 시 재시도 간격 상한 = 서버 복구 후 전송 재개까지의 최대 지연.
            // 실패한 재시도 비용은 즉시 실패하는 RPC 1회라 짧게 잡아도 부담 없다.
            std::chrono::milliseconds backoff_max{10000};
            std::chrono::milliseconds idle_tick{1000};     // 할 일 없을 때도 이 주기로 깨어남(저장소 복구 확인)
            std::size_t memory_capacity = 256;             // event_queue 와 같은 크기
            std::uint64_t log_every_sent = 10;             // 주기 로그 간격(전송 건수)
            // 공유 인증 상태(클립 업로더와 같은 객체). nullptr 이면 아래 값으로 자기 것을 만든다.
            AuthGate* auth_gate = nullptr;
            // UNAUTHENTICATED 재시도 간격 (auth_gate 가 없을 때만). 자격 증명은 사람이 고쳐야 바뀌므로 길게.
            // base 하한 AuthGate::kMinBase.
            std::chrono::milliseconds auth_backoff_base{30000};
            std::chrono::milliseconds auth_backoff_max{600000};
            std::chrono::milliseconds auth_log_every{600000};   // 거부가 이어질 때 warn 요약 주기
            // 장기 UNAVAILABLE 진단 문구. 빈 값 = 진단 로그 끔(평문 개발 모드).
            std::string unavailable_hint;
            std::chrono::milliseconds unavailable_hint_after{300000};
            std::chrono::milliseconds unavailable_hint_every{1800000};
            std::size_t rpc_latency_window = 512;          // p50/p95 계산용 최근 Ok RPC 수
            // 큰 레코드 안전망(사용자 결정 12-04, scene_jpeg 크기 상한을 없앤 대신). 직렬화 크기가 big_record_bytes 를
            // 넘는 같은 레코드가 RESOURCE_EXHAUSTED 를 big_record_max_exhausted 번 잇달아 받으면 dead-letter.
            // 횟수는 맨 앞 레코드가 바뀌거나 다른 결과(Ok·다른 Transient·Unauthorized·Permanent)가 오면 0 으로.
            // big_record_bytes 0 = 끔.
            // 지금 배포(12-04 확인)에서 RESOURCE_EXHAUSTED(grpc-status 8)가 오는 경로:
            //   - 서버 gRPC 수신 상한 16 MiB 초과 → 8. 같은 레코드는 몇 번을 보내도 같다 = 이 안전망이 푸는 경우.
            //   - nginx limit_req 의 429 → grpc-status 8 로 매핑된다. 즉 8 은 rate limit 일 수도 있다(레코드 잘못 아님).
            //   - nginx 본문 상한(edge 블록 600m) 초과의 413 은 grpc-status 로 바뀌지 않는다 → 8 이 아니라 Permanent
            //     경로로 가서 바로 dead-letter 된다(이 안전망과 무관).
            // 그래서 1 MiB 는 "수신 상한"이 아니라 "정상 레코드(수 KB–110 KB)보다 확실히 큰 것"을 가르는 값이다:
            // rate limit 의 8 을 받아도 1 MiB 이하 레코드는 세지 않는다. 1 MiB 를 넘는 레코드가 rate limit 로 5 번을
            // 잇달아 받으려면 backoff(200 ms → ×2) 약 3 s 동안 계속 제한에 걸려야 한다 — 드물다. 동작은 그대로다.
            std::size_t big_record_bytes = 1024 * 1024;
            int big_record_max_exhausted = 5;
        };

        // 이 프로세스 기준 계측. 다른 스레드에서 읽어도 안전(atomic).
        struct Stats {
            std::uint64_t accepted = 0;         // 수용한 이벤트
            std::uint64_t sent = 0;             // 서버 ack 받은 레코드
            std::uint64_t transient_failures = 0;
            std::uint64_t dead_lettered = 0;    // Permanent → 저장소 dead-letter
            std::uint64_t rejected_dropped = 0; // Permanent → 메모리라 폐기
            // 큰 레코드 안전망으로 내보낸 수 (dead_lettered 또는 rejected_dropped 에도 포함)
            std::uint64_t big_record_discarded = 0;
            std::uint64_t memory_dropped = 0;   // 메모리 상한 초과로 폐기
            std::uint64_t encode_failed = 0;
            std::uint64_t memory_pending = 0;   // 현재 메모리 보관 수
            std::uint64_t auth_failures = 0;    // Unauthorized 결과 수 (레코드는 보관)
            // Ok 인 sendOnce 소요시간 (이 프로세스 누적). 분위수는 rpcLatency() — 워커 스레드 전용.
            std::uint64_t rpc_ok = 0;
            std::uint64_t rpc_ok_total_us = 0;
            std::uint64_t rpc_ok_max_us = 0;
        };

        // 최근 rpc_latency_window 건의 Ok RPC 소요시간 분위수(ms). count=0 이면 측정 없음.
        struct LatencySummary {
            std::size_t count = 0;
            double p50_ms = 0, p95_ms = 0, max_ms = 0;
        };

        EventForwarder(Params params,
                       common::BoundedQueue<graph::Event>& in,
                       IEventSender& sender,
                       IEventStore* store,   // nullptr = 메모리만
                       Encoder encoder);
        ~EventForwarder();

        EventForwarder(const EventForwarder&) = delete;
        EventForwarder& operator=(const EventForwarder&) = delete;

        // 수용 직후(스탬프 + 직렬화 성공) 이벤트당 1회 호출. event_id 가 확정되는 유일한 지점이라,
        // 같은 키를 써야 하는 다른 경로(이벤트 클립)가 여기에 붙는다. 워커 스레드에서 불리므로 빨리 반환할 것.
        // 훅의 예외는 잡아서 로그만 — 메타데이터 전송에 영향 없음. start() 전에만 설정.
        using AcceptHook = std::function<void(const graph::Event&, const EventStamp&)>;
        void setAcceptHook(AcceptHook hook) { on_accept_ = std::move(hook); }

        // dead-letter 로 옮기기 직전 레코드를 바꾼다(저장소에는 반환값이 들어간다). 다시 보내지 않을 레코드에서
        // 민감한 필드를 빼는 용도 — proto 를 아는 쪽(main: transmit::stripSceneForDeadLetter)이 넣는다.
        // 예외·빈 반환이면 원본을 그대로 옮긴다(레코드를 잃지 않는 쪽). start() 전에만 설정.
        using DeadLetterFilter = std::function<std::string(const std::string&)>;
        void setDeadLetterFilter(DeadLetterFilter f) { dead_filter_ = std::move(f); }

        void start();
        // 입력 큐를 shutdown 하고 워커 종료를 기다린다. 남은 이벤트는 수용까지만.
        void stop();

        // 1 스텝(최대 1건 수용 + 최대 1건 전송). 끝났으면 false.
        // start() 없이 테스트에서 직접 돌릴 수 있게 공개.
        bool step();

        Stats stats() const;
        // 워커 스레드(또는 start() 없이 step() 을 돌리는 테스트)에서만 호출.
        LatencySummary rpcLatency() const;

    private:
        using Clock = std::chrono::steady_clock;

        void run();
        void accept(const graph::Event& ev);
        void pushMemory(std::string record);
        void migrateMemoryToStore();
        void sendOne();
        // 맨 앞 레코드를 내보낸다: 저장소면 dead-letter(필터 적용), 메모리면 폐기. id 는 로그용.
        // 반환: 내보냈는가(저장소 Error 면 false — 레코드는 그대로 맨 앞에 있다).
        bool discardHead(const std::string& rec, bool from_store, const std::string& id);
        // 큰 레코드 안전망: 이 결과로 맨 앞 레코드를 내보냈으면 true (호출자는 backoff 를 걸지 않는다).
        bool checkBigRecord(const std::string& rec, bool from_store, const SendResult& r);
        void onSent();
        void onTransient(const SendResult& r);
        void onUnauthorized(const SendResult& r);
        void onServerAccepted();   // 인증을 통과한 응답(Ok/Permanent) → 공유 인증 보류 해제
        void recordLatency(Clock::duration d);
        void finish();
        bool hasWork() const;

        Params params_;
        common::BoundedQueue<graph::Event>& in_;
        IEventSender& sender_;
        IEventStore* store_;
        Encoder encoder_;
        EventStamper stamper_;
        AcceptHook on_accept_;
        DeadLetterFilter dead_filter_;

        std::deque<std::string> memory_;
        // 저장소에 보낼 게 있을 수 있는가. append 성공 시 true, peek Empty 시 false.
        // 시작 시 true: 이전 실행이 남긴 backlog 가 있을 수 있으므로 한 번은 확인.
        bool store_maybe_nonempty_ = true;

        // 큰 레코드 안전망: 지금 세고 있는 레코드(크기 + 해시)와 연속 RESOURCE_EXHAUSTED 수
        std::size_t exhausted_size_ = 0;
        std::size_t exhausted_hash_ = 0;
        int exhausted_streak_ = 0;

        Clock::time_point next_attempt_{};
        std::chrono::milliseconds delay_;
        bool server_down_ = false;     // 상태 전이 로그용(끊김/복구 때 1번씩만)
        Clock::time_point down_since_{};   // 이번 단절 시작(첫 Transient)
        Clock::time_point last_hint_{};    // 마지막 진단 로그. {} = 이번 단절에서 아직 없음

        // UNAUTHENTICATED 상태 (네트워크 backoff 와 별개, 클립 업로더와 공유 가능)
        std::unique_ptr<AuthGate> own_gate_;
        AuthGate* gate_ = nullptr;

        // 최근 Ok RPC 소요시간(us) 링
        std::vector<std::uint32_t> lat_us_;
        std::size_t lat_pos_ = 0;

        std::thread thread_;

        std::atomic<std::uint64_t> accepted_{0}, sent_{0}, transient_{0}, dead_{0},
            rejected_{0}, mem_dropped_{0}, encode_failed_{0}, mem_pending_{0}, auth_failures_{0}, big_discarded_{0},
            rpc_ok_{0}, rpc_ok_total_us_{0}, rpc_ok_max_us_{0};
    };

}