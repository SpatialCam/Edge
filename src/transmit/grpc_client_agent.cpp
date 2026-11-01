#include "transmit/grpc_client_agent.hpp"

#include "edge_event.grpc.pb.h"   // 빌드 디렉터리(generated)

#include <grpcpp/grpcpp.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <string>

namespace edge::transmit {

    namespace pb = edge::event::v1;

    bool isTransientGrpcCode(int code) {
        switch (static_cast<grpc::StatusCode>(code)) {
        case grpc::StatusCode::UNAVAILABLE:          // 서버 다운, 연결 거부, 네트워크 단절
        case grpc::StatusCode::DEADLINE_EXCEEDED:    // 응답 지연(서버는 처리했을 수도 → 중복은 event_id 로)
        case grpc::StatusCode::RESOURCE_EXHAUSTED:   // 서버 과부하/쿼터
            return true;
        default:
            return false;
        }
    }

    struct GrpcClientAgent::Impl {
        Params params;
        std::shared_ptr<grpc::Channel> channel;
        std::unique_ptr<pb::EdgeEventService::Stub> stub;
        // 재사용 DTO: ParseFromString 이 기존 내용을 지우고 채운다. 단일 스레드 전제.
        pb::EventDTO dto;

        explicit Impl(Params p) : params(std::move(p)) {
            // InsecureChannelCredentials: 1차는 평문. 사내망/로컬 목 서버 기준이며
            // 실배포 시 TLS(SslCredentials) 로 교체해야 한다(보안 NFR).
            grpc::ChannelArguments args;
            const int max_ms = static_cast<int>(params.reconnect_backoff_max.count());
            const int min_ms = std::min(200, max_ms);
            args.SetInt(GRPC_ARG_INITIAL_RECONNECT_BACKOFF_MS, min_ms);
            args.SetInt(GRPC_ARG_MIN_RECONNECT_BACKOFF_MS, min_ms);
            args.SetInt(GRPC_ARG_MAX_RECONNECT_BACKOFF_MS, max_ms);
            channel = grpc::CreateCustomChannel(params.server_address,
                                                grpc::InsecureChannelCredentials(), args);
            stub = pb::EdgeEventService::NewStub(channel);
        }
    };

    GrpcClientAgent::GrpcClientAgent(Params params)
        : impl_(std::make_unique<Impl>(std::move(params))) {
        spdlog::info("GrpcClientAgent ready (server={}, timeout={}ms, reconnect_max={}ms)",
                     impl_->params.server_address, impl_->params.rpc_timeout.count(),
                     impl_->params.reconnect_backoff_max.count());
    }

    GrpcClientAgent::~GrpcClientAgent() = default;

    SendResult GrpcClientAgent::sendOnce(const std::string& record) {
        SendResult res;
        auto& dto = impl_->dto;

        // 저장소에서 꺼낸 bytes 가 깨졌으면 몇 번 보내도 같다 → Permanent.
        if (!dto.ParseFromString(record)) {
            res.outcome = SendOutcome::Permanent;
            res.detail = "corrupt record (" + std::to_string(record.size()) + " bytes)";
            return res;
        }
        res.event_id = dto.event_id();

        grpc::ClientContext ctx;
        // deadline: 서버가 응답 없이 매달릴 때 워커가 무한 대기하지 않게.
        ctx.set_deadline(std::chrono::system_clock::now() + impl_->params.rpc_timeout);

        pb::Ack ack;
        const grpc::Status status = impl_->stub->SendMetadata(&ctx, dto, &ack);

        if (status.ok()) {
            if (ack.accepted()) {
                res.outcome = SendOutcome::Ok;
            } else {
                res.outcome = SendOutcome::Permanent;
                res.detail = "rejected by server (accepted=false)";
            }
            return res;
        }

        res.outcome = isTransientGrpcCode(status.error_code()) ? SendOutcome::Transient
                                                               : SendOutcome::Permanent;
        res.detail = "grpc " + std::to_string(static_cast<int>(status.error_code())) +
                     ": " + status.error_message();
        return res;
    }

}