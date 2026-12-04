#pragma once

#include "transmit/profile_sync_agent.hpp"
#include "transmit/transmit_security.hpp"

#include <chrono>
#include <memory>
#include <string>

namespace edge::transmit {
    /**
     * IProfileChangesSource 의 gRPC 구현 — ProfileSyncService.GetProfileChanges (unary) 1회.
     * 채널·기기 인증은 이벤트·클립과 같은 helper(makeEdgeChannel / applyDeviceAuth). 응답을 identity::SyncBatch 로 옮긴다.
     * 수신 상한: 응답 1건 8 MiB(kProfileSyncMaxReceiveBytes). 서버는 응답을 약 3 MB 로 자르지만(같은 version 은 가르지 않아
     * 조금 넘을 수 있다) gRPC 기본 4 MiB 에 기대지 않는다 — 넘으면 RESOURCE_EXHAUSTED 로 동기화가 멈춘다(proto 계약).
     * pimpl: grpc++ / pb 헤더 격리.
     */
    constexpr int kProfileSyncMaxReceiveBytes = 8 * 1024 * 1024;

    class GrpcProfileChangesSource final : public IProfileChangesSource {
    public:
        struct Params {
            std::string server_address;
            std::chrono::milliseconds rpc_timeout{5000};
            std::chrono::milliseconds reconnect_backoff_max{1000};
            ChannelSecurity security;
            DeviceCredential credential;
            int max_receive_bytes = kProfileSyncMaxReceiveBytes;   // 응답 1건 수신 상한 (0 = gRPC 기본 4 MiB)
        };
        explicit GrpcProfileChangesSource(Params p);
        ~GrpcProfileChangesSource() override;
        Page fetch(const std::string& camera_id, std::int64_t since_version, int max_changes) override;
        void cancel() override;   // 진행 중 RPC TryCancel + 이후 fetch 는 바로 CANCELLED

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };
}
