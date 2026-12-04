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
        // 진행 감시가 스트림을 끊었다 → 다음 전송 전에 채널을 새로 만든다(업로더 스레드 전용, sendOnce 안에서만).
        bool reconnect = false;

        explicit Impl(Params p) : params(std::move(p)) { connect(); }
        void connect() {
            channel = makeEdgeChannel(params.server_address, params.reconnect_backoff_max, params.security);
            stub = pb::EdgeEventService::NewStub(channel);
        }
    };

    namespace {
        // sendOnce 가 어떻게 나가든(예외 포함) active 를 지운다 — cancel() 이 죽은 ctx 를 TryCancel 하지 않게
        struct ActiveGuard {
            std::mutex& m;
            grpc::ClientContext*& active;
            ~ActiveGuard() {
                std::lock_guard<std::mutex> lk(m);
                active = nullptr;
            }
        };
    }

    GrpcClipSender::GrpcClipSender(Params p) : impl_(std::make_unique<Impl>(std::move(p))) {
        spdlog::info("GrpcClipSender ready (server={}, tls={}, stream_timeout={}ms + size/{}B/s, stall={}ms, finish={}ms, "
                     "chunk={}KB)",
                     impl_->params.server_address, impl_->params.security.tls ? "on" : "OFF",
                     impl_->params.stream_timeout.count(), impl_->params.min_rate_bytes_per_sec,
                     impl_->params.stall_timeout.count(), impl_->params.finish_timeout.count(),
                     impl_->params.chunk_bytes / 1024);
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
        for (std::size_t i = 0; i < m.extra_event_ids.size(); ++i) {
            const auto& id = m.extra_event_ids[i];
            const auto seen_end = m.extra_event_ids.begin() + static_cast<std::ptrdiff_t>(i);
            if (id.empty() || id == m.event_id || std::find(m.extra_event_ids.begin(), seen_end, id) != seen_end)
                continue;   // 빈 값·대표와 중복·앞에 나온 것과 중복은 보내지 않음
            h.add_extra_event_ids(id);
        }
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
        if (impl_->reconnect) {   // 직전 전송이 정체로 끊김 → 죽었을 수 있는 연결을 버리고 새 채널
            impl_->connect();
            impl_->reconnect = false;
            spdlog::info("clip upload: new channel after a stalled stream");
        }

        grpc::ClientContext ctx;
        // 전체 deadline 은 크기에 비례한다(고정값이면 큰 payload 는 느린 회선에서 끝낼 수 없다 — streamDeadline)
        ctx.set_deadline(std::chrono::system_clock::now() + streamDeadline(impl_->params, payload.size()));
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
        const ActiveGuard active_guard{impl_->cm, impl_->active};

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
            // ack 단계 한도 = 기본 + 버퍼에 남았을 수 있는 bytes 의 drain 시간(최악 = payload 전체 ÷ 최저 처리량)
            auto finish_limit = impl_->params.finish_timeout;
            if (finish_limit.count() > 0) finish_limit += sizeBudget(payload.size(), impl_->params.min_rate_bytes_per_sec);
            wd.arm(finish_limit);
            in_finish = true;   // arm 뒤: 그 전에 fire 했다면 write 단계 기한이라 write 로 적힌다
            st = w->Finish();
            wd.arm(std::chrono::milliseconds{0});
        }

        // 감시자가 끊은 것: CANCELLED(→ Permanent 분류)로 두지 않고 Transient — 연결 문제라 다시 보낼 가치가 있다.
        // 종료 중 cancel() 과 겹치면 업로더가 종료 경로(무조건 retry)로 처리한다.
        if (stalled_phase != 0 && st.error_code() == grpc::StatusCode::CANCELLED) {
            const bool w_phase = stalled_phase == 1;
            impl_->reconnect = true;
            res.outcome = clip::ClipOutcome::Transient;
            res.detail = std::string("stream stalled (no progress during ") + (w_phase ? "write" : "server ack") +
                         (w_phase ? " for " + std::to_string(impl_->params.stall_timeout.count()) + " ms)"
                                  : " within the finish limit)");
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