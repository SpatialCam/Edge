#pragma once

#include "common/bounded_queue.hpp"
#include "transmit/event_stamp.hpp"
#include "transmit/i_event_sender.hpp"
#include "transmit/i_event_store.hpp"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <string>
#include <thread>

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
     *   Permanent → 저장소면 dead-letter 로, 메모리면 로그 후 폐기. 다음 레코드로 진행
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
        };

        // 이 프로세스 기준 계측. 다른 스레드에서 읽어도 안전(atomic).
        struct Stats {
            std::uint64_t accepted = 0;         // 수용한 이벤트
            std::uint64_t sent = 0;             // 서버 ack 받은 레코드
            std::uint64_t transient_failures = 0;
            std::uint64_t dead_lettered = 0;    // Permanent → 저장소 dead-letter
            std::uint64_t rejected_dropped = 0; // Permanent → 메모리라 폐기
            std::uint64_t memory_dropped = 0;   // 메모리 상한 초과로 폐기
            std::uint64_t encode_failed = 0;
            std::uint64_t memory_pending = 0;   // 현재 메모리 보관 수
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

        void start();
        // 입력 큐를 shutdown 하고 워커 종료를 기다린다. 남은 이벤트는 수용까지만.
        void stop();

        // 1 스텝(최대 1건 수용 + 최대 1건 전송). 끝났으면 false.
        // start() 없이 테스트에서 직접 돌릴 수 있게 공개.
        bool step();

        Stats stats() const;

    private:
        using Clock = std::chrono::steady_clock;

        void run();
        void accept(const graph::Event& ev);
        void pushMemory(std::string record);
        void migrateMemoryToStore();
        void sendOne();
        void onSent();
        void onTransient(const SendResult& r);
        void finish();
        bool hasWork() const;

        Params params_;
        common::BoundedQueue<graph::Event>& in_;
        IEventSender& sender_;
        IEventStore* store_;
        Encoder encoder_;
        EventStamper stamper_;
        AcceptHook on_accept_;

        std::deque<std::string> memory_;
        // 저장소에 보낼 게 있을 수 있는가. append 성공 시 true, peek Empty 시 false.
        // 시작 시 true: 이전 실행이 남긴 backlog 가 있을 수 있으므로 한 번은 확인.
        bool store_maybe_nonempty_ = true;

        Clock::time_point next_attempt_{};
        std::chrono::milliseconds delay_;
        bool server_down_ = false;     // 상태 전이 로그용(끊김/복구 때 1번씩만)

        std::thread thread_;

        std::atomic<std::uint64_t> accepted_{0}, sent_{0}, transient_{0}, dead_{0},
            rejected_{0}, mem_dropped_{0}, encode_failed_{0}, mem_pending_{0};
    };

}