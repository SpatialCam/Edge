#pragma once

// gRPC 상태 코드 → 엣지 처리 분류. 이벤트(SendMetadata)와 클립(StreamVideoClip)이 같은 규칙을 쓰는 단일 출처.
// grpc 헤더 없이 정수 코드로 받는다(grpc::StatusCode 값과 동일) → gRPC 없는 check 에서 시험.
//
//   OK + accepted                          → Ok
//   OK + !accepted                         → Permanent   (서버가 이 레코드를 거부)
//   UNAVAILABLE / DEADLINE_EXCEEDED /
//   RESOURCE_EXHAUSTED                     → Transient   (서버 다운·네트워크·과부하. TLS handshake 실패도 여기:
//                                                         gRPC 클라이언트에는 UNAVAILABLE "failed to connect
//                                                         to all addresses" 로만 온다 — 단절과 구분 불가)
//   UNAUTHENTICATED                        → Unauthorized (기기 자격 증명 문제 — 레코드 잘못이 아님.
//                                                         보관하고 긴 간격으로 재시도, dead-letter 하지 않음)
//   PERMISSION_DENIED                      → Permanent   (서버 계약: 본문 camera_id 불일치에만 사용 → 그 레코드만)
//   UNIMPLEMENTED                          → 클립: Unsupported (서버가 클립 미구현) / 이벤트: Permanent
//   그 외                                  → Permanent

#include "clip/i_clip_sender.hpp"
#include "transmit/i_event_sender.hpp"

namespace edge::transmit {

    enum class GrpcStatusCode : int {
        Ok = 0,
        Cancelled = 1,
        Unknown = 2,
        InvalidArgument = 3,
        DeadlineExceeded = 4,
        NotFound = 5,
        AlreadyExists = 6,
        PermissionDenied = 7,
        ResourceExhausted = 8,
        FailedPrecondition = 9,
        Aborted = 10,
        OutOfRange = 11,
        Unimplemented = 12,
        Internal = 13,
        Unavailable = 14,
        DataLoss = 15,
        Unauthenticated = 16,
    };

    SendOutcome classifySendStatus(int code, bool accepted);
    clip::ClipOutcome classifyClipStatus(int code, bool accepted);

}
