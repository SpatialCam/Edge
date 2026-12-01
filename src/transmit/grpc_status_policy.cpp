#include "transmit/grpc_status_policy.hpp"

#include <algorithm>

namespace edge::transmit {

    namespace {

        enum class Kind { Ok, Rejected, Transient, Unauthorized, Unimplemented, Permanent };

        Kind kindOf(int code, bool accepted) {
            switch (static_cast<GrpcStatusCode>(code)) {
            case GrpcStatusCode::Ok:
                return accepted ? Kind::Ok : Kind::Rejected;
            case GrpcStatusCode::Unavailable:         // 서버 다운, 연결 거부, 네트워크 단절, TLS handshake 실패
            case GrpcStatusCode::DeadlineExceeded:    // 응답 지연(서버는 처리했을 수도 → 중복은 event_id 로)
            case GrpcStatusCode::ResourceExhausted:   // 서버 과부하/쿼터
                return Kind::Transient;
            case GrpcStatusCode::Unauthenticated:     // 비밀번호 없음/틀림, 모르는 기기, 폐기된 기기
                return Kind::Unauthorized;
            case GrpcStatusCode::Unimplemented:
                return Kind::Unimplemented;
            default:                                   // PERMISSION_DENIED(본문 camera_id 불일치) 포함
                return Kind::Permanent;
            }
        }

    }

    SendOutcome classifySendStatus(int code, bool accepted) {
        switch (kindOf(code, accepted)) {
        case Kind::Ok: return SendOutcome::Ok;
        case Kind::Transient: return SendOutcome::Transient;
        case Kind::Unauthorized: return SendOutcome::Unauthorized;
        default: return SendOutcome::Permanent;
        }
    }

    clip::ClipOutcome classifyClipStatus(int code, bool accepted) {
        // 클립(client-streaming) 전용: INTERNAL → Transient (사용자 결정 2026-12-01, 통합 시험 T7·T9 실측).
        // nginx 가 grpc-status 없이 직접 낸 오류(502·503·429·403·404·400·500·413)는 본문이 남은 스트림을
        // RST_STREAM(NO_ERROR)으로 끊고, gRPC 1.30 은 이를 "Received RST_STREAM with error code 0" = 13 으로 보고한다
        // → HTTP 코드와 무관하게 13. 서버 계약상 앱은 INTERNAL 을 내지 않으므로(내부 오류 = UNAVAILABLE) 13 은
        // 전송·프록시 쪽 신호다 → 버리지 않고 보관·재시도. 이벤트(unary)는 HTTP 매핑이 정상이라 그대로 둔다.
        if (static_cast<GrpcStatusCode>(code) == GrpcStatusCode::Internal) return clip::ClipOutcome::Transient;
        switch (kindOf(code, accepted)) {
        case Kind::Ok: return clip::ClipOutcome::Ok;
        case Kind::Transient: return clip::ClipOutcome::Transient;
        case Kind::Unauthorized: return clip::ClipOutcome::Unauthorized;
        // 메서드 없음 = 서버가 아직 클립을 구현하지 않음(또는 구 서버). 클립이 잘못된 게 아니므로
        // dead-letter 로 보내지 않는다 — 서버가 업그레이드되면 쌓인 클립이 그대로 나가야 한다.
        case Kind::Unimplemented: return clip::ClipOutcome::Unsupported;
        default: return clip::ClipOutcome::Permanent;
        }
    }

    bool statusImpliesAuthenticated(int code) {
        // PERMISSION_DENIED 는 서버 계약상 "인증 뒤 본문 camera_id 불일치" 전용이지만, nginx HTTP 403(deny·WAF)도
        // 같은 코드로 매핑된다 → 그 경우엔 인증 전인데도 true. 정책은 유지하고 한계로 기록한다(헤더 주석 참고).
        switch (static_cast<GrpcStatusCode>(code)) {
        case GrpcStatusCode::Ok:
        case GrpcStatusCode::PermissionDenied:
        case GrpcStatusCode::InvalidArgument:
            return true;
        default:
            return false;
        }
    }

    std::string sanitizeServerMessage(std::string_view msg, std::size_t max_len) {
        std::string out;
        const bool cut = msg.size() > max_len;
        out.reserve(std::min(msg.size(), max_len) + 3);
        for (std::size_t i = 0; i < msg.size() && i < max_len; ++i) {
            const auto c = static_cast<unsigned char>(msg[i]);
            out.push_back((c < 0x20 || c == 0x7F) ? '?' : static_cast<char>(c));
        }
        if (cut) out += "...";
        return out;
    }

}
