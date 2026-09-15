#pragma once

// 전송 추상화 (설계문서 GrpcClientAgent 의 상위 인터페이스).
//
// graph 는 "이벤트를 전송한다"만 알고, gRPC/log/Redis 등 구체 수단은 모른다(DIP).
// orchestrator 는 이 인터페이스 뒤로 전송을 밀어넣으므로, 구현 교체 시
// 파이프라인 코드는 불변 — SRS 변경가능성 NFR(모듈화)의 통신판.
//
// Event 전체 정의는 필요 없다(참조 파라미터뿐) → forward declaration 으로
// spatio_temporal_graph.hpp(및 그 하위 opencv/tracker 의존)를 이 헤더에서 격리.
// 헤더 컨벤션: 무거운 의존성은 구현(.cpp/구체 헤더)에서만 끌어온다.

namespace edge::graph { struct Event; }

namespace edge::transmit {

    class ITransmitter {
    public:
        virtual ~ITransmitter() = default;

        // 이벤트 1건을 전송 경로로 넘긴다. 호출자(전송 워커) 스레드에서 실행되며,
        // 블로킹/재시도 여부는 구현이 정한다(orchestrator 는 이 호출에 관여 안 함).
        virtual void send(const graph::Event& ev) = 0;
    };

}