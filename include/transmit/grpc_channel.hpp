#pragma once

#include "transmit/transmit_security.hpp"

#include <grpcpp/channel.h>
#include <grpcpp/client_context.h>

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
     *
     * max_receive_bytes: 응답 1건의 수신 상한. 0 = gRPC 기본(4 MiB) — 이벤트·클립은 응답이 Ack 뿐이라 그대로 둔다.
     * 프로필 동기화만 올린다(응답에 임베딩이 실린다). 채널 args 가 달라지므로 그 채널은 하위 연결을 따로 쓴다.
     */
    std::shared_ptr<grpc::Channel> makeEdgeChannel(const std::string& server_address,
                                                   std::chrono::milliseconds reconnect_backoff_max,
                                                   const ChannelSecurity& security, int max_receive_bytes = 0);

    /**
     * 기기 인증 metadata 를 호출에 붙인다 (x-camera-id, x-device-secret). credential 이 꺼져 있으면 아무것도 안 함.
     * 모든 엣지 RPC 는 stub 호출 전에 이 함수를 거친다 — 붙이는 곳을 한 군데로 두어 빠뜨림을 막는다
     * (빠뜨리면 서버 interceptor 가 UNAUTHENTICATED 로 거부하므로 시험에서 바로 드러난다).
     * 값 검증(0x21–0x7E)은 시작 시 prepareTransmitSecurity 가 끝냈다.
     */
    void applyDeviceAuth(grpc::ClientContext& ctx, const DeviceCredential& credential);

}
