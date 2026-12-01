#pragma once

#include "transmit/i_event_sender.hpp"
#include "transmit/transmit_security.hpp"

#include <chrono>
#include <memory>
#include <string>

namespace edge::transmit {

    /**
     * gRPC 전송 구현 (설계문서 GrpcClientAgent).
     *
     * sendMetadata = unary RPC 1회 + 결과 분류. 재시도·backoff·보관은 하지 않는다
     * — EventForwarder 가 분류를 보고 결정한다(전송 수단과 신뢰성 정책 분리).
     * 이전 버전의 "4회 backoff 후 drop" 은 여기서 빠지고, 재시도는 forwarder 에서
     * 서버가 돌아올 때까지(보관 상한 안에서) 계속된다.
     *
     * 분류 (gRPC status code — 규칙의 단일 출처는 grpc_status_policy.hpp):
     *   Transient    : UNAVAILABLE, DEADLINE_EXCEEDED, RESOURCE_EXHAUSTED
     *                  (서버 다운/네트워크/과부하/TLS handshake 실패 — 시간이 지나면 성공할 수 있음)
     *   Unauthorized : UNAUTHENTICATED (기기 자격 증명 거부 — 보관, 긴 backoff)
     *   Permanent    : 그 외 non-OK(PERMISSION_DENIED = 본문 camera_id 불일치 포함), 그리고 OK 이지만
     *                  ack.accepted=false (서버가 이 이벤트를 거부 — 같은 bytes 로 재시도해도 같음)
     * 서버는 모르는 enum 값을 거부하지 않는다는 계약(proto 주석)이 있으므로,
     * Permanent 는 서버 버그/계약 위반 신호로 보고 dead-letter 로 보존한다.
     *
     * pimpl: grpc++ / edge_event.pb.h 를 이 헤더에서 격리.
     * 스레드: 전송 워커 단일 스레드 전제(DTO 재사용).
     */
    class GrpcClientAgent final : public IEventSender {
    public:
        struct Params {
            std::string server_address = "localhost:50051";
            // 1회 RPC deadline. 넘기면 DEADLINE_EXCEEDED → Transient.
            std::chrono::milliseconds rpc_timeout{2000};
            // gRPC 채널 자체의 재연결 backoff 상한. 기본값(1s → ×1.6 → 최대 120s)을 두면
            // 연결 실패 중 RPC 는 연결 시도 없이 즉시 UNAVAILABLE 이 되고, 서버가 돌아와도
            // 채널이 다음 재연결 시각까지 모른다(실측: 3s 단절 → 복구 7s 늦게 감지).
            // 재시도 간격은 EventForwarder 가 정하므로 채널 쪽은 짧게 묶는다.
            std::chrono::milliseconds reconnect_backoff_max{1000};
            // 채널 보안(TLS/평문, CA). 값은 main 이 prepareTransmitSecurity 결과로 채운다.
            ChannelSecurity security;
            // 기기 인증 metadata. 꺼져 있으면(비밀번호 없음) 붙이지 않는다 — 평문 목 서버용.
            DeviceCredential credential;
        };

        explicit GrpcClientAgent(Params params);
        ~GrpcClientAgent() override;

        GrpcClientAgent(const GrpcClientAgent&) = delete;
        GrpcClientAgent& operator=(const GrpcClientAgent&) = delete;

        SendResult sendOnce(const std::string& record) override;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

}