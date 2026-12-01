#pragma once

#include "transmit/transmit_security.hpp"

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
     * 보안: security.tls 면 SslCredentials(서버 인증서를 security.root_certs_pem 으로 검증, mTLS 아님).
     * 운영은 서버 앞 nginx 가 TLS 를 종료한다. tls=false 는 로컬 목 서버/노트북 서버 전용 평문.
     * 기기 인증은 채널이 아니라 호출마다 metadata 로 붙인다(applyDeviceAuth) — 평문 개발 모드에서도
     * 같은 metadata 가 나가 서버 interceptor 를 시험할 수 있고, 비밀번호가 저장 레코드에 섞이지 않는다.
     */
    std::shared_ptr<grpc::Channel> makeEdgeChannel(const std::string& server_address,
                                                   std::chrono::milliseconds reconnect_backoff_max,
                                                   const ChannelSecurity& security);

}
