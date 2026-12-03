#include "transmit/grpc_clip_sender.hpp"

#include "transmit/grpc_channel.hpp"
#include "common/progress_watchdog.hpp"
#include "transmit/grpc_status_policy.hpp"   // classifyClipStatus — 분류 규칙의 단일 출처

#include "edge_event.grpc.pb.h"   // 빌드 디렉터리(generated)

#include <grpcpp/grpcpp.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <mutex>

namespace edge::transmit {

    namespace pb = edge::event::v1;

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
        spdlog::info("GrpcClipSender ready (server={}, tls={}, stream_timeout={}ms, stall={}ms, finish={}ms, chunk={}KB)",
                     impl_->params.server_address, impl_->params.security.tls ? "on" : "OFF",
                     impl_->params.stream_timeout.count(), impl_->params.stall_timeout.count(),
                     impl_->params.finish_timeout.count(), impl_->params.chunk_bytes / 1024);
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
        grpc::Status st;
        // 감시자가 끊은 단계(write / server ack). fire 는 감시 스레드에서 그때의 단계를 적는다.
        std::atomic<bool> in_finish{false};
        std::atomic<int> stalled_phase{0};   // 0 = 안 끊김, 1 = write, 2 = server ack
        {
            // 진행 감시: ctx 보다 뒤에 선언 → 먼저 소멸(감시 스레드 join) → TryCancel 이 죽은 ctx 를 건드리지 않음.
            // 단계마다 기한을 다시 잡는다: 연결·조각마다 stall_timeout, 마지막 조각 뒤 서버 응답은 finish_timeout.
            common::ProgressWatchdog wd([&] {
                stalled_phase = in_finish ? 2 : 1;
                ctx.TryCancel();
            });
            wd.arm(impl_->params.stall_timeout);
            std::unique_ptr<grpc::ClientWriter<pb::ClipChunk>> w(impl_->stub->StreamVideoClip(&ctx, &ack));
            // 첫 메시지 = header. 이후 data 조각. Write 가 false 면 스트림이 끝난 것(서버 abort/끊김/취소)
            // → 더 쓰지 않고 Finish 로 사유를 받는다.
            bool ok = w->Write(first);
            pb::ClipChunk chunk;
            for (std::size_t off = 0; ok && off < payload.size(); off += impl_->params.chunk_bytes) {
                wd.arm(impl_->params.stall_timeout);
                const std::size_t n = std::min(impl_->params.chunk_bytes, payload.size() - off);
                chunk.set_data(payload.data() + off, n);
                ok = w->Write(chunk);
            }
            if (ok) {
                wd.arm(impl_->params.stall_timeout);
                w->WritesDone();
            }
            in_finish = true;
            wd.arm(impl_->params.finish_timeout);
            st = w->Finish();
            wd.arm(std::chrono::milliseconds{0});
        }

        {
            std::lock_guard<std::mutex> lk(impl_->cm);
            impl_->active = nullptr;
        }

        // 감시자가 끊은 것: CANCELLED(→ Permanent 분류)로 두지 않고 Transient — 연결 문제라 다시 보낼 가치가 있다.
        // 종료 중 cancel() 과 겹치면 업로더가 종료 경로(무조건 retry)로 처리한다.
        if (stalled_phase != 0 && st.error_code() == grpc::StatusCode::CANCELLED) {
            const bool w_phase = stalled_phase == 1;
            res.outcome = clip::ClipOutcome::Transient;
            res.detail = std::string("stream stalled (no progress during ") + (w_phase ? "write" : "server ack") +
                         " for " +
                         std::to_string((w_phase ? impl_->params.stall_timeout : impl_->params.finish_timeout).count()) +
                         " ms)";
            return res;
        }

        const int code = static_cast<int>(st.error_code());
        res.outcome = classifyClipStatus(code, ack.accepted());
        res.server_authenticated = statusImpliesAuthenticated(code);
        if (!st.ok())
            res.detail = "grpc " + std::to_string(code) + ": " + sanitizeServerMessage(st.error_message());
        else if (!ack.accepted())
            res.detail = "rejected by server (accepted=false)";
        return res;
    }

}