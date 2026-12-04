#include "transmit/grpc_channel.hpp"

#include <grpcpp/grpcpp.h>

#include <algorithm>

namespace edge::transmit {

    std::shared_ptr<grpc::Channel> makeEdgeChannel(const std::string& server_address,
                                                   std::chrono::milliseconds reconnect_backoff_max,
                                                   const ChannelSecurity& security, int max_receive_bytes) {
        grpc::ChannelArguments args;
        const int max_ms = static_cast<int>(reconnect_backoff_max.count());
        const int min_ms = std::min(200, max_ms);
        args.SetInt(GRPC_ARG_INITIAL_RECONNECT_BACKOFF_MS, min_ms);
        args.SetInt(GRPC_ARG_MIN_RECONNECT_BACKOFF_MS, min_ms);
        args.SetInt(GRPC_ARG_MAX_RECONNECT_BACKOFF_MS, max_ms);
        if (max_receive_bytes > 0) args.SetMaxReceiveMessageSize(max_receive_bytes);
        if (!security.tls)
            return grpc::CreateCustomChannel(server_address, grpc::InsecureChannelCredentials(), args);

        grpc::SslCredentialsOptions ssl;
        ssl.pem_root_certs = security.root_certs_pem;   // 빈 값이면 gRPC 기본 루트(운영 경로는 항상 채움)
        // 검증 이름(SNI 포함) override: 자체 서명 인증서를 다른 이름으로 시험할 때만. 운영은 주소의 호스트명.
        if (!security.server_name_override.empty()) args.SetSslTargetNameOverride(security.server_name_override);
        return grpc::CreateCustomChannel(server_address, grpc::SslCredentials(ssl), args);
    }

    void applyDeviceAuth(grpc::ClientContext& ctx, const DeviceCredential& credential) {
        if (!credential.enabled()) return;
        ctx.AddMetadata(kCameraIdMetadataKey, credential.camera_id);
        ctx.AddMetadata(kDeviceSecretMetadataKey, credential.secret);
    }

}
