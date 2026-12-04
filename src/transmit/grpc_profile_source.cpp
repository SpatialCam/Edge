#include "transmit/grpc_profile_source.hpp"
#include "transmit/grpc_channel.hpp"
#include "transmit/grpc_status_policy.hpp"

#include "edge_event.grpc.pb.h"   // 빌드 디렉터리(generated)

#include <grpcpp/grpcpp.h>

#include <mutex>

namespace edge::transmit {
    namespace pb = edge::event::v1;

    struct GrpcProfileChangesSource::Impl {
        Params params;
        std::shared_ptr<grpc::Channel> channel;
        std::unique_ptr<pb::ProfileSyncService::Stub> stub;
        std::mutex m;
        grpc::ClientContext* active = nullptr;   // m 아래
        bool cancelled = false;
        explicit Impl(Params p) : params(std::move(p)) {
            channel = makeEdgeChannel(params.server_address, params.reconnect_backoff_max, params.security,
                                      params.max_receive_bytes);
            stub = pb::ProfileSyncService::NewStub(channel);
        }
    };

    GrpcProfileChangesSource::GrpcProfileChangesSource(Params p) : impl_(std::make_unique<Impl>(std::move(p))) {}
    GrpcProfileChangesSource::~GrpcProfileChangesSource() = default;

    void GrpcProfileChangesSource::cancel() {
        std::lock_guard<std::mutex> lk(impl_->m);
        impl_->cancelled = true;
        if (impl_->active) impl_->active->TryCancel();
    }

    IProfileChangesSource::Page GrpcProfileChangesSource::fetch(const std::string& camera_id, std::int64_t since_version,
                                                                int max_changes) {
        Page out;
        grpc::ClientContext ctx;
        ctx.set_deadline(std::chrono::system_clock::now() + impl_->params.rpc_timeout);
        applyDeviceAuth(ctx, impl_->params.credential);
        {
            std::lock_guard<std::mutex> lk(impl_->m);
            if (impl_->cancelled) {
                out.status = static_cast<int>(grpc::StatusCode::CANCELLED);
                return out;
            }
            impl_->active = &ctx;
        }
        struct Clear {
            Impl* i;
            ~Clear() { std::lock_guard<std::mutex> lk(i->m); i->active = nullptr; }
        } clear{impl_.get()};
        pb::ProfileChangesRequest req;
        req.set_camera_id(camera_id);
        req.set_since_version(since_version);
        req.set_max_changes(max_changes);
        pb::ProfileChangesResponse resp;
        const grpc::Status st = impl_->stub->GetProfileChanges(&ctx, req, &resp);
        out.status = static_cast<int>(st.error_code());
        if (!st.ok()) {
            out.message = sanitizeServerMessage(st.error_message());
            return out;
        }
        out.batch.version = resp.version();
        out.batch.reset = resp.reset();
        out.has_more = resp.has_more();
        out.batch.changes.reserve(static_cast<std::size_t>(resp.changes_size()));
        for (const auto& c : resp.changes()) {
            identity::SyncChange sc;
            sc.version = c.version();
            if (c.has_remove()) {
                sc.remove = true;
                sc.upsert.profile_id = c.remove().profile_id();
            } else if (c.has_upsert()) {
                const auto& u = c.upsert();
                sc.upsert.profile_id = u.profile_id();
                sc.upsert.display_name = u.display_name();
                sc.upsert.merged_from.assign(u.merged_from().begin(), u.merged_from().end());
                sc.upsert.embedding.assign(u.embedding().begin(), u.embedding().end());
                sc.upsert.sub_embeddings.reserve(static_cast<std::size_t>(u.sub_embeddings_size()));
                for (const auto& v : u.sub_embeddings())   // 검사(차원·norm)·상한은 적용 쪽
                    sc.upsert.sub_embeddings.emplace_back(v.values().begin(), v.values().end());
            } else {
                continue;   // 모르는 변경 종류(새 서버) → 건너뜀
            }
            out.batch.changes.push_back(std::move(sc));
        }
        return out;
    }
}
