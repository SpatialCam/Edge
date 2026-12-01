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
//   INTERNAL                               → 클립: Transient (nginx 직접 오류 + RST_STREAM 이 13 으로 보임, 아래)
//                                            / 이벤트: Permanent
//   그 외                                  → Permanent
//
// 클립 INTERNAL 예외 (2026-12-01 통합 시험 실측, 사용자 결정): nginx 가 grpc-status 없이 직접 내는 오류는 본문을
// 보내는 중인 스트림을 RST_STREAM(NO_ERROR)으로 끊어, gRPC 1.30 클라이언트에는 HTTP 코드와 무관하게
// "13: Received RST_STREAM with error code 0" 으로 온다(앱 다운 502·limit 429/503·403·404·400·500·413 전부).
// 앱은 계약상 INTERNAL 을 내지 않는다 → 클립의 13 은 전송·프록시 신호로 보고 보관한다. 1차 방어는 nginx
// error_page 가 grpc-status 14/8 을 헤더로 주는 것(Server deploy/nginx), 이것은 2차 방어.
// 알려진 영향: 같은 클립이 진짜 INTERNAL 을 계속 받으면 그 클립이 backlog 의 가장 오래된 항목인 동안 매번 다시
// 뽑혀(ClipSpool::next) 뒤의 backlog 클립을 막는다. 새 클립(fresh)은 먼저 나간다.
// 메모리 항목(디스크 장애 중 받은 클립)이면 더 넓다: retry 뒤에도 memory 맨 앞에 남고 memory 는 디스크 backlog
// 보다 먼저 뽑히므로, 그 클립 하나가 뒤의 메모리 클립과 디스크 backlog 전부를 막는다(fresh 만 나감). 디스크가
// 되돌아와도 메모리 항목은 그대로 메모리에 있다. 범위는 memory_cap(16)·디스크 장애 + 진짜 INTERNAL 이 겹칠
// 때뿐이라 정책은 유지하고, ClipUploader 의 Transient 요약 warn(transient_log_every)으로 드러나게 한다.

#include "clip/i_clip_sender.hpp"
#include "transmit/i_event_sender.hpp"

#include <cstddef>
#include <string>
#include <string_view>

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

    // 이 상태가 서버 인증(interceptor)을 통과한 뒤에만 나올 수 있는가: OK, PERMISSION_DENIED(본문 camera_id 불일치),
    // INVALID_ARGUMENT(형식 위반). 인증 보류 해제는 이 경우에만 — UNKNOWN/INTERNAL/UNIMPLEMENTED 는 nginx 가
    // 인증 전에 만들 수 있다(HTTP 500/400/404 매핑).
    // 알려진 한계(정책 유지, 기록): nginx 의 HTTP 403(deny 규칙·WAF)도 gRPC 매핑상 PERMISSION_DENIED 가 되므로,
    // 그런 프록시 거부는 인증 전인데도 보류를 풀 수 있다. 영향은 보류가 일찍 끝나 거부될 요청이 몇 번 더 나가는 정도
    // (레코드 처리는 어차피 Permanent). 배포 전 시스템 테스트(run_probe_scenarios S8)에서 403 경로를 확인한다.
    bool statusImpliesAuthenticated(int code);

    // 서버 오류 메시지를 로그에 넣기 전에 다듬는다: 제어문자(개행 등)는 '?' 로, 길이는 max_len 바이트로 자르고 "..."
    // — 서버나 중간 프록시가 보낸 긴 HTML/여러 줄 본문이 로그 줄을 깨뜨리거나 부풀리지 않게.
    std::string sanitizeServerMessage(std::string_view msg, std::size_t max_len = 200);

}
