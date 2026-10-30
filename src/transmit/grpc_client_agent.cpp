#include "transmit/grpc_client_agent.hpp"

#include "transmit/event_mapper.hpp"
#include "transmit/event_stamp.hpp"
#include "graph/spatio_temporal_graph.hpp"

#include "edge_event.grpc.pb.h"   // 빌드 디렉터리(generated)

#include <grpcpp/grpcpp.h>
#include <spdlog/spdlog.h>

#include <thread>

namespace edge::transmit {

    namespace pb = edge::event::v1;

    struct GrpcClientAgent::Impl {
        Params params;
        std::shared_ptr<grpc::Channel> channel;
        std::unique_ptr<pb::EdgeEventService::Stub> stub;
        // DTO 를 재사용한다(이벤트마다 할당 안 하려고). toDto 가 Clear() 하므로
        // oneof 잔재 없음. 전송 워커 단일 스레드 전제.
        pb::EventDTO dto;
        // event_id/wall time 부여. 스탬프는 재시도 루프 밖에서 1회 → 재시도해도 같은 id.
        // (저장 후 전송 구조로 바뀌면 스탬프 위치는 저장 직전으로 옮겨간다.)
        EventStamper stamper;
        std::uint64_t sent = 0;
        std::uint64_t failed = 0;

        explicit Impl(Params p) : params(std::move(p)), stamper(params.camera_id) {
            // InsecureChannelCredentials: 1차는 평문. 사내망/로컬 목 서버 기준이며
            // 실배포 시 TLS(SslCredentials) 로 교체해야 한다(보안 NFR).
            channel = grpc::CreateChannel(params.server_address,
                                          grpc::InsecureChannelCredentials());
            stub = pb::EdgeEventService::NewStub(channel);
        }

        // 1회 unary 호출. 성공하면 true.
        bool attempt(grpc::Status& status_out) {
            grpc::ClientContext ctx;
            // deadline: 서버가 응답 없이 매달릴 때 워커가 무한 대기하지 않게.
            ctx.set_deadline(std::chrono::system_clock::now() + params.rpc_timeout);

            pb::Ack ack;
            status_out = stub->SendMetadata(&ctx, dto, &ack);
            return status_out.ok() && ack.accepted();
        }
    };

    GrpcClientAgent::GrpcClientAgent(Params params)
        : impl_(std::make_unique<Impl>(std::move(params))) {
        spdlog::info("GrpcClientAgent ready (server={}, camera={}, timeout={}ms)",
                     impl_->params.server_address, impl_->params.camera_id,
                     impl_->params.rpc_timeout.count());
    }

    GrpcClientAgent::~GrpcClientAgent() {
        spdlog::info("GrpcClientAgent closed (sent={}, failed={})",
                     impl_->sent, impl_->failed);
    }

    void GrpcClientAgent::send(const graph::Event& ev) {
        const EventStamp stamp = impl_->stamper.stamp(ev.timestamp_ns);
        toDto(ev, impl_->params.camera_id, stamp, impl_->dto);

        grpc::Status status;
        auto delay = impl_->params.backoff_base;

        for (int tries = 0; tries <= impl_->params.max_retries; ++tries) {
            if (impl_->attempt(status)) {
                ++impl_->sent;
                spdlog::debug("sendMetadata ok (id={}, track={}, tries={})",
                              stamp.event_id, ev.track_id, tries + 1);
                return;
            }

            // 마지막 시도였으면 더 안 잔다.
            if (tries == impl_->params.max_retries) break;

            spdlog::warn("sendMetadata failed ({}), retry in {}ms",
                         status.error_message(), delay.count());
            std::this_thread::sleep_for(delay);
            delay *= 2;   // exponential backoff: 200 → 400 → 800
        }

        // 최종 실패: 이벤트 드롭. 1차 범위에선 여기까지(장기 버퍼링은
        // RedisLocalCache 후속). 태그를 남겨 무엇이 유실됐는지는 추적 가능하게.
        ++impl_->failed;
        spdlog::error("sendMetadata dropped after {} tries: {} | id={} {}",
                      impl_->params.max_retries + 1,
                      status.error_message(),
                      stamp.event_id,
                      graph::describe(ev));
    }

}