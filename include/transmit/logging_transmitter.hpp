#pragma once

#include "transmit/i_transmitter.hpp"
#include "graph/spatio_temporal_graph.hpp"

#include <spdlog/spdlog.h>

namespace edge::transmit {

    /**
     * ITransmitter 의 로그 구현.
     *
     * 이벤트를 graph::describe 로 문장화해 로그로 남긴다(Loitering/Fall/Transit 타입 무관)
     * 용도 세 가지:
     *   1) USE_GRPC=OFF 빌드의 실동작(이 컨테이너/gRPC 미설치 머신에서도 컴파일).
     *   2) GrpcClientAgent 최종 실패 시 폴백(이벤트 유실 대신 로그 잔존).
     *   3) 전송 배선(큐+워커) 자체를 gRPC 없이 검증하는 목.
     *
     * header-only: 로직이 로그 한 줄뿐이라 별도 .cpp/CMake 소스가 불필요
     * → 폴백 단계에서 CMakeLists.txt 무수정으로 성립.
     */
    class LoggingTransmitter final : public ITransmitter {
    public:
        void send(const graph::Event& ev) override {
            // 타입별 문장은 graph::describe 가 생성(Loitering/Fall/Transit 공통).
            // box 좌표는 디버그용으로 유지.
            spdlog::info("EVENT {} box=[{},{},{},{}]",
                         graph::describe(ev),
                         ev.box.x, ev.box.y, ev.box.width, ev.box.height);
        }
    };

}