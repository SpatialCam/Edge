#pragma once

#include <grpcpp/channel.h>

#include <chrono>
#include <memory>
#include <string>

namespace edge::transmit {

    /**
     * 엣지 → 서버 gRPC 채널 생성(메타데이터·클립 sender 공용 — 채널 설정의 단일 출처).
     *
     * 재연결 backoff 를 짧게 묶는다: 기본값(1 s → ×1.6 → 최대 120 s)이면 연결 실패 중 RPC 가 연결
     * 시도 없이 즉시 UNAVAILABLE 이 되고, 서버가 돌아와도 채널이 다음 재연결 시각까지 모른다
     * (실측: 3 s 단절 → 복구 7 s 늦게 감지). 재시도 간격은 상위(EventForwarder/ClipUploader)가 정한다.
     *
     * InsecureChannelCredentials: 1차는 평문(로컬 목 서버/사내망). 실배포 시 TLS 로 교체(보안 NFR).
     */
    std::shared_ptr<grpc::Channel> makeEdgeChannel(const std::string& server_address,
                                                   std::chrono::milliseconds reconnect_backoff_max);

}