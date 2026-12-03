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
     * pimpl: grpc++ / pb 헤더 격리.
     */
    class GrpcProfileChangesSource final : public IProfileChangesSource {
    public:
        struct Params {
            std::string server_address;
            std::chrono::milliseconds rpc_timeout{5000};
            std::chrono::milliseconds reconnect_backoff_max{1000};
            ChannelSecurity security;
            DeviceCredential credential;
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
