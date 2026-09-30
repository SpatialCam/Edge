#pragma once

#include "transmit/i_transmitter.hpp"

#include <chrono>
#include <cstdint>
#include <memory>
#include <string>

namespace edge::transmit {

    /**
     * gRPC 전송 구현 (설계문서 GrpcClientAgent).
     *
     * sendMetadata = unary RPC. 전송 워커 스레드에서만 호출된다(단일 스레드
     * 가정) — orchestrator 는 event_queue 에 push 만 하므로 네트워크 지연이
     * 파이프라인(depth 페이스)을 막지 않는다.
     *
     * 재시도: exponential backoff. 1차 범위는 "연결되면 보내고 최종 실패는
     * 로그" — 네트워크 단절 장기 버퍼링(RedisLocalCache, 1시간 back-filling)은
     * 후속 단계. 그래서 여기서의 재시도 총 시간은 짧게 묶는다(뒤에 큐가 쌓임).
     *
     * pimpl: grpc++ / edge_event.pb.h 를 이 헤더에서 격리. main.cpp 등 사용처가
     * gRPC 헤더를 끌어오지 않게 한다(빌드 시간 + 헤더 의존성 최소화).
     */
    class GrpcClientAgent final : public ITransmitter {
    public:
        struct Params {
            std::string server_address = "localhost:50051";
            std::string camera_id = "cam-01";
            // 1회 RPC deadline. 넘기면 실패로 보고 backoff 재시도.
            std::chrono::milliseconds rpc_timeout{2000};
            int max_retries = 3;              // 최초 시도 후 재시도 횟수
            std::chrono::milliseconds backoff_base{200};  // 200 → 400 → 800 ...
        };

        explicit GrpcClientAgent(Params params);
        ~GrpcClientAgent() override;

        GrpcClientAgent(const GrpcClientAgent&) = delete;
        GrpcClientAgent& operator=(const GrpcClientAgent&) = delete;

        // 전송. 실패해도 예외를 던지지 않는다(워커 스레드를 죽이지 않기 위해)
        // — 최종 실패는 로그로 남기고 이벤트는 드롭된다.
        void send(const graph::Event& ev) override;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

}