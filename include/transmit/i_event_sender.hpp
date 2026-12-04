#pragma once

// 직렬화된 이벤트 1건을 서버로 "한 번" 보내는 추상화.
//
// 재시도/보관/순서는 이 인터페이스의 책임이 아니다 — EventForwarder 가 결과
// 분류(SendOutcome)를 보고 결정한다. 구현(GrpcClientAgent)은 1회 시도 + 분류만:
// 전송 수단(gRPC/REST)과 신뢰성 정책(backoff, 버퍼링)을 분리(SRP).
//
// 스레드: 단일 스레드(전송 워커) 전제.

#include <string>

namespace edge::transmit {

    enum class SendOutcome {
        Ok,          // 서버가 수용(중복이어도 서버가 ack=true 면 Ok)
        Transient,   // 일시 오류(서버 다운/네트워크/과부하) → 보관, backoff 후 재시도
        Permanent,   // 결정적 오류(서버가 거부/레코드 손상) → 재시도해도 같음 → dead-letter
        // 기기 자격 증명 거부(UNAUTHENTICATED). 레코드 잘못이 아니므로 버리지 않는다
        // → 보관, 긴 backoff 후 재시도 (비밀번호가 고쳐지거나 서버 등록이 되면 그대로 배출)
        Unauthorized,
    };

    struct SendResult {
        SendOutcome outcome = SendOutcome::Transient;
        std::string event_id;   // 로그 대조용(알 수 있으면)
        std::string detail;     // 실패 사유(상태 코드/메시지)
        // 서버 인증(interceptor)을 통과한 뒤에만 나오는 응답인가 (OK, PERMISSION_DENIED, INVALID_ARGUMENT).
        // Permanent 중 이것만 인증 보류 해제 신호로 쓴다 — nginx 가 만든 UNKNOWN/INTERNAL 은 인증 전일 수 있다.
        bool server_authenticated = false;
        // 이 결과가 RESOURCE_EXHAUSTED 였는가(outcome 은 그대로 Transient). 서버 과부하·쿼터일 수도, 메시지가 수신
        // 상한보다 커서일 수도 있다 — 뒤의 경우 같은 레코드는 몇 번을 보내도 같다. EventForwarder 가 큰 레코드에
        // 한해 연속 횟수를 세는 데만 쓴다(분류표 grpc_status_policy 는 바꾸지 않는다).
        bool resource_exhausted = false;
    };

    class IEventSender {
    public:
        virtual ~IEventSender() = default;

        // record = 직렬화된 EventDTO (event_id/wall time 포함). 예외를 던지지 않는다.
        virtual SendResult sendOnce(const std::string& record) = 0;
    };

}