#include "transmit/grpc_clip_sender.hpp"

#include "transmit/grpc_channel.hpp"
#include "transmit/grpc_client_agent.hpp"   // isTransientGrpcCode — 분류 규칙의 단일 출처

#include "edge_event.grpc.pb.h"   // 빌드 디렉터리(generated)

#include <grpcpp/grpcpp.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <mutex>

namespace edge::transmit {

    namespace pb = edge::event::v1;

    clip::ClipOutcome classifyClipStatus(int code, bool accepted) {
        if (code == static_cast<int>(grpc::StatusCode::OK))
            return accepted ? clip::ClipOutcome::Ok : clip::ClipOutcome::Permanent;
        // 메서드 없음 = 서버가 아직 클립을 구현하지 않음(또는 구 서버). 클립이 잘못된 게 아니므로
        // dead-letter 로 보내지 않는다 — 서버가 업그레이드되면 쌓인 클립이 그대로 나가야 한다.
        if (code == static_cast<int>(grpc::StatusCode::UNIMPLEMENTED)) return clip::ClipOutcome::Unsupported;
        return isTransientGrpcCode(code) ? clip::ClipOutcome::Transient : clip::ClipOutcome::Permanent;
    }

    struct GrpcClipSender::Impl {
        Params params;
        std::shared_ptr<grpc::Channel> channel;
        std::unique_ptr<pb::EdgeEventService::Stub> stub;
        // 진행 중 스트림의 context — cancel() 이 다른 스레드에서 TryCancel 한다.
        // cancelled 는 sticky: cancel 이 sendOnce 의 context 등록보다 먼저 와도(경합) 그 전송을 막는다.
        std::mutex cm;
        grpc::ClientContext* active = nullptr;
        bool cancelled = false;

        explicit Impl(Params p) : params(std::move(p)) {
            channel = makeEdgeChannel(params.server_address, params.reconnect_backoff_max, params.security);
            stub = pb::EdgeEventService::NewStub(channel);
        }
    };

    GrpcClipSender::GrpcClipSender(Params p) : impl_(std::make_unique<Impl>(std::move(p))) {
        spdlog::info("GrpcClipSender ready (server={}, tls={}, stream_timeout={}ms, chunk={}KB)",
                     impl_->params.server_address, impl_->params.security.tls ? "on" : "OFF",
                     impl_->params.stream_timeout.count(), impl_->params.chunk_bytes / 1024);
    }

    GrpcClipSender::~GrpcClipSender() = default;

    std::string GrpcClipSender::encodeMeta(const clip::ClipMeta& m) const {
        pb::ClipHeader h;
        h.set_event_id(m.event_id);
        h.set_camera_id(m.camera_id);
        h.set_start_wall_ms(m.start_wall_ms);
        h.set_end_wall_ms(m.end_wall_ms);
        h.set_event_wall_ms(m.event_wall_ms);
        h.set_content_type(m.content_type);
        h.set_width(m.width);
        h.set_height(m.height);
        h.set_fps(m.fps);
        h.set_truncated(m.truncated);
        h.set_keyframe_jpeg(m.keyframe_jpeg);
        // total_bytes 는 sendOnce 가 실제 payload 로 채운다
        std::string out;
        h.SerializeToString(&out);
        return out;
    }

    void GrpcClipSender::cancel() {
        std::lock_guard<std::mutex> lk(impl_->cm);
        impl_->cancelled = true;
        if (impl_->active) impl_->active->TryCancel();
    }

    clip::ClipSendResult GrpcClipSender::sendOnce(const std::string& meta, const std::string& payload) {
        clip::ClipSendResult res;
        pb::ClipChunk first;
        // 스풀에서 꺼낸 meta 가 깨졌으면 몇 번 보내도 같다 → Permanent
        if (!first.mutable_header()->ParseFromString(meta) || first.header().event_id().empty()) {
            res.outcome = clip::ClipOutcome::Permanent;
            res.detail = "corrupt clip meta (" + std::to_string(meta.size()) + " bytes)";
            return res;
        }
        first.mutable_header()->set_total_bytes(static_cast<std::int64_t>(payload.size()));

        grpc::ClientContext ctx;
        ctx.set_deadline(std::chrono::system_clock::now() + impl_->params.stream_timeout);
        applyDeviceAuth(ctx, impl_->params.credential);
        {
            std::lock_guard<std::mutex> lk(impl_->cm);
            if (impl_->cancelled) {
                res.outcome = clip::ClipOutcome::Transient;
                res.detail = "sender cancelled (shutting down)";
                return res;
            }
            impl_->active = &ctx;
        }

        pb::Ack ack;
        std::unique_ptr<grpc::ClientWriter<pb::ClipChunk>> w(impl_->stub->StreamVideoClip(&ctx, &ack));
        // 첫 메시지 = header. 이후 data 조각. Write 가 false 면 스트림이 끝난 것(서버 abort/끊김/취소)
        // → 더 쓰지 않고 Finish 로 사유를 받는다.
        bool ok = w->Write(first);
        pb::ClipChunk chunk;
        for (std::size_t off = 0; ok && off < payload.size(); off += impl_->params.chunk_bytes) {
            const std::size_t n = std::min(impl_->params.chunk_bytes, payload.size() - off);
            chunk.set_data(payload.data() + off, n);
            ok = w->Write(chunk);
        }
        if (ok) w->WritesDone();
        const grpc::Status st = w->Finish();

        {
            std::lock_guard<std::mutex> lk(impl_->cm);
            impl_->active = nullptr;
        }

        res.outcome = classifyClipStatus(static_cast<int>(st.error_code()), ack.accepted());
        if (!st.ok())
            res.detail = "grpc " + std::to_string(static_cast<int>(st.error_code())) + ": " + st.error_message();
        else if (!ack.accepted())
            res.detail = "rejected by server (accepted=false)";
        return res;
    }

}