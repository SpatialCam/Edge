#pragma once

#include "clip/i_clip_sender.hpp"
#include "transmit/transmit_security.hpp"

#include <chrono>
#include <cstddef>
#include <memory>
#include <string>

namespace edge::transmit {

    /**
     * StreamVideoClip(stream ClipChunk) client-streaming 1회 전송 + 결과 분류.
     *
     * meta = 직렬화된 ClipHeader(encodeMeta). total_bytes 는 보낼 때 payload 크기로 다시 채운다
     * (스풀에 저장된 값보다 실제로 보내는 bytes 가 정답).
     *
     * 분류(classifyClipStatus, grpc_status_policy.hpp — 이벤트와 같은 규칙): OK+accepted → Ok /
     *       OK+!accepted → Permanent / UNIMPLEMENTED → Unsupported / UNAUTHENTICATED → Unauthorized /
     *       UNAVAILABLE·DEADLINE_EXCEEDED·RESOURCE_EXHAUSTED·INTERNAL → Transient / 그 외 → Permanent.
     *       (INTERNAL 은 클립만: 프록시 직접 오류 + RST_STREAM 이 13 으로 보이는 경로 — grpc_status_policy.hpp)
     * 스트림 중간 실패(Write false)는 Finish() 의 상태로 판정한다(서버가 abort 한 사유가 거기 있음).
     *
     * 채널은 makeEdgeChannel 로 별도 생성(설정은 GrpcClientAgent 와 동일). 같은 args 라 gRPC 가 하위 연결을
     * 공유할 수 있고, 메타 RPC 는 HTTP/2 프레임 단위로 끼어든다.
     * 스레드: sendOnce 는 업로더 단일 스레드, cancel 은 어느 스레드에서나(진행 중 ClientContext::TryCancel).
     */
    class GrpcClipSender final : public clip::IClipSender {
    public:
        struct Params {
            std::string server_address = "localhost:50051";
            // 스트림 전체 deadline. 60 s(12-03, 이전 10 s): 실측-Jetson s1(Tailscale 경유)에서 클립 1개 처리량이
            // 125 KB/s–1 MB/s 로 흔들려 10 s deadline 에 걸렸고, Transient 는 처음부터 다시 보내 대역을 낭비했다.
            // 클립 1개 약 1.5 MB(360p30 1200 kbps) 를 125 KB/s 로도 끝낼 여유. 대가: 끊긴 스트림 감지가 최대 60 s 늦다.
            std::chrono::milliseconds stream_timeout{60000};
            std::chrono::milliseconds reconnect_backoff_max{1000};
            std::size_t chunk_bytes = 64 * 1024;
            ChannelSecurity security;     // GrpcClientAgent 와 같은 값
            DeviceCredential credential;  // 〃
        };

        explicit GrpcClipSender(Params p);
        ~GrpcClipSender() override;

        GrpcClipSender(const GrpcClipSender&) = delete;
        GrpcClipSender& operator=(const GrpcClipSender&) = delete;

        std::string encodeMeta(const clip::ClipMeta& m) const override;
        clip::ClipSendResult sendOnce(const std::string& meta, const std::string& payload) override;
        void cancel() override;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

}