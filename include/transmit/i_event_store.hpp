#pragma once

// 이벤트 영속 버퍼 추상화 (설계문서 RedisLocalCache 의 cacheEvent / drainQueue 역할).
//
// 서버 전송이 실패해도 이벤트를 잃지 않게, 전송 전에 먼저 여기에 넣고(outbox)
// 서버가 ack 한 뒤에야 지운다 → at-least-once. 중복은 서버가 event_id 로 거른다.
//
// 레코드는 불투명 바이트열이다(실제로는 직렬화된 EventDTO). 저장소는 proto 를
// 모른다 → 저장 엔진(Redis/SQLite/파일)과 wire 스키마가 서로 독립(DIP/OCP).
// event_id/wall time 이 이미 박힌 bytes 를 저장하므로 재시작 후 재전송도 같은 값.
//
// 순서: FIFO. append 는 뒤에, peek/remove 는 앞에서.
// 스레드: 단일 스레드(전송 워커) 전제. 구현은 내부 동기화를 하지 않아도 된다.
//
// 장애: 저장소 자체가 죽을 수 있다(로컬 데몬 미기동/크래시). 모든 연산은 예외 대신
// Error 를 돌려주고, 호출자는 "버퍼링 없이 직접 전송" 으로 강등한다(부가 기능의
// 장애가 핵심 기능을 막지 않음). 재연결은 구현이 다음 호출에서 알아서 시도한다.

#include <cstdint>
#include <string>

namespace edge::transmit {

    enum class StoreStatus {
        Ok,
        Empty,      // peek: 비어 있음
        Mismatch,   // remove/deadLetter: 맨 앞이 기대한 레코드가 아님(이미 빠졌거나 용량 초과로 밀려남)
        // 저장소 사용 불가(연결 끊김 등) → 호출자는 직접 전송으로 강등.
        // 주의: Error 는 "실패"가 아니라 "결과 모름"이다. 명령 timeout 의 경우 요청은
        // 이미 소켓에 나갔으므로 저장소가 나중에 실행할 수 있다(실측: Redis 를 멈춘 채
        // append → timeout Error → 재개 후 레코드 존재). 그래서 append Error 후 직접
        // 전송하면 같은 이벤트가 나중에 저장소에서 한 번 더 나갈 수 있다 → 서버의
        // event_id 중복 제거가 흡수한다(at-least-once 계약 안).
        Error,
    };

    struct PeekResult {
        StoreStatus status = StoreStatus::Error;
        std::string record;   // status == Ok 일 때만 유효
    };

    class IEventStore {
    public:
        virtual ~IEventStore() = default;

        // 맨 뒤에 추가. 용량 상한을 넘으면 가장 오래된 것부터 버린다(DropOldest —
        // event_queue 와 같은 정책을 디스크로 옮긴 것). 버린 수는 droppedCount().
        virtual StoreStatus append(const std::string& record) = 0;

        // 가장 오래된 레코드를 지우지 않고 읽는다(전송 시도용).
        virtual PeekResult peekOldest() = 0;

        // 전송 성공 후 제거. 맨 앞이 `expected` 와 같을 때만 지운다(compare-and-pop).
        // peek 과 remove 사이에 용량 초과로 맨 앞이 밀려났으면 엉뚱한(아직 안 보낸)
        // 레코드를 지우지 않고 Mismatch 를 돌려준다.
        virtual StoreStatus removeOldest(const std::string& expected) = 0;

        // 결정적 실패(서버가 거부) 레코드를 dead-letter 로 옮긴다(버리지 않음 — 사후 분석용).
        // compare 조건은 removeOldest 와 같다: 맨 앞이 `expected` 일 때만 꺼내고, dead-letter 에는 `stored` 를 넣는다.
        // stored 가 expected 와 다른 경우: 호출자가 민감한 필드를 뺀 사본(UnknownData.scene_jpeg — 다른 사람 얼굴이
        // 있는 장면)을 넘긴다. 저장소는 여전히 bytes 의 뜻을 모른다. 꺼내기와 넣기는 한 번에(반쪽 이동 없음).
        virtual StoreStatus deadLetterOldest(const std::string& expected, const std::string& stored) = 0;
        // 같은 bytes 를 그대로 옮긴다. 구현 클래스에서 이름이 가려지지 않게 `using IEventStore::deadLetterOldest;` 를 둘 것.
        StoreStatus deadLetterOldest(const std::string& expected) { return deadLetterOldest(expected, expected); }

        // 대기 중인 레코드 수. 실패 시 -1.
        virtual std::int64_t pendingCount() = 0;

        // 지금 사용 가능한가(마지막 연산 기준). 강등/복귀 로그 판단용.
        virtual bool available() const = 0;

        // 계측: 용량 초과로 버린 수, dead-letter 로 옮긴 수 (이 프로세스 기준).
        virtual std::uint64_t droppedCount() const = 0;
        virtual std::uint64_t deadLetteredCount() const = 0;
    };

}