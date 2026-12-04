#pragma once

#include "transmit/i_event_store.hpp"

#include <chrono>
#include <cstdint>
#include <memory>
#include <string>

namespace edge::transmit {

    /**
     * IEventStore 의 Redis 구현 (설계문서 RedisLocalCache).
     *
     * 자료구조: LIST 두 개.
     *   <prefix>:outbox      전송 대기 (RPUSH 로 뒤에, LINDEX 0 / LPOP 으로 앞에서)
     *   <prefix>:deadletter  서버가 거부한 레코드
     * Stream(XADD) 을 안 쓴 이유: 소비자가 전송 워커 하나뿐이라 consumer group /
     * pending entry 의 이점이 없고, LIST 가 FIFO 의미를 그대로 표현한다.
     *
     * 원자성: 용량 trim, compare-and-pop, dead-letter 이동은 Lua 스크립트(EVAL)로
     * 한 번에 수행한다 — 중간에 프로세스가 죽어도 "꺼냈는데 dead-letter 엔 없음"
     * 같은 반쪽 상태가 생기지 않는다.
     *
     * durability 는 Redis 서버 설정이 결정한다: appendonly yes + appendfsync everysec
     * (정전 시 최대 ~1s 손실, Redis 문서 기준). 연결 시 appendonly 를 조회해 꺼져
     * 있으면 경고만 한다(설정 강제는 운영 책임).
     *
     * 장애: 연결 실패/명령 실패 시 Error 를 돌려주고 연결을 버린다. 다음 호출에서
     * reconnect_interval 이 지났으면 재연결을 시도한다(매 호출 재시도로 전송 워커가
     * connect timeout 에 계속 묶이지 않게). 명령 timeout 으로 Redis 가 멈춰도 워커는
     * 최대 command_timeout 만 기다린다.
     *
     * pimpl: hiredis 헤더를 이 헤더에서 격리(main.cpp 가 hiredis 를 몰라도 됨).
     * 스레드: 단일 스레드 전제 (redisContext 는 thread-safe 가 아님).
     */
    class RedisEventStore final : public IEventStore {
    public:
        struct Params {
            std::string host = "127.0.0.1";
            int port = 6379;
            // 키 접두사. 카메라별로 분리(같은 Redis 를 여러 프로세스가 써도 안 섞임).
            std::string key_prefix = "edge:cam-01";
            // 대기 레코드 상한(개수 — 값 크기 상한은 없다). 1시간 요구 대비: 평상시 분당 수 건, 비관치 초당 1건이어도 3600.
            // 레코드 크기: Loitering·Fall·Transit 은 수백 bytes–수 KB. UnknownDetected 는 장면(scene_jpeg, 640x360)이
            // 붙으면 50–110 KB, 장면이 없으면 snapshot + embedding 으로 15–25 KB.
            // 최악 합계(대략): 장면 붙은 Unknown 은 EVENT_SCENE_SKIP_PENDING(1000)건까지만 쌓인다 → 1000 × 110 KB ≈ 110 MB,
            // 그 뒤 9000건이 전부 장면 없는 Unknown 이어도 ≈ 225 MB, 합 ≈ 335 MB. 그 보호를 끄면 10000 × 110 KB ≈ 1.1 GB.
            // 실제 이벤트 구성(Unknown 은 사람당 1건)에서는 수십 MB 아래다.
            std::int64_t max_pending = 10000;
            // dead-letter 의 Unknown 은 장면을 빼고 들어간다(EventForwarder 의 dead-letter 필터) → 1000 × 25 KB ≈ 25 MB.
            // 한계(AOF): 그것은 Redis 메모리의 값만 바꾼다. 원본(장면 포함)은 append 때 이미 AOF 에 기록됐고, 다음
            // AOF rewrite 까지 디스크에 남는다(전송 뒤 지운 레코드도 같다). Jetson Redis 6.0.16.
            std::int64_t max_dead_letter = 1000;
            std::chrono::milliseconds connect_timeout{500};
            std::chrono::milliseconds command_timeout{500};
            std::chrono::milliseconds reconnect_interval{5000};
        };

        explicit RedisEventStore(Params params);
        ~RedisEventStore() override;

        RedisEventStore(const RedisEventStore&) = delete;
        RedisEventStore& operator=(const RedisEventStore&) = delete;

        StoreStatus append(const std::string& record) override;
        PeekResult peekOldest() override;
        StoreStatus removeOldest(const std::string& expected) override;
        using IEventStore::deadLetterOldest;
        StoreStatus deadLetterOldest(const std::string& expected, const std::string& stored) override;
        std::int64_t pendingCount() override;
        bool available() const override;
        std::uint64_t droppedCount() const override;
        std::uint64_t deadLetteredCount() const override;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

}