#pragma once

// graph::Event(도메인) → EventDTO(wire) 변환.
//
// GrpcClientAgent 에서 분리한 이유:
//   1) 순수 함수 → gRPC 채널/네트워크 없이 단위 테스트 가능(매핑 버그와 전송
//      버그를 분리해 진단).
//   2) graph 는 proto 를 모르고(도메인 순수), transmit 레이어만 wire 를 안다.
//   3) 전송 수단이 바뀌어도(REST/MQTT) 매핑은 재사용.
//
// 무거운 의존성(edge_event.pb.h, spatio_temporal_graph.hpp) 은 .cpp 에서만
// 끌어오고 여기선 forward declaration 으로 격리한다.

namespace edge::graph { struct Event; }
namespace edge::event::v1 { class EventDTO; }   // proto 생성 클래스

#include <string>

namespace edge::transmit {

    /**
     * Event 를 EventDTO 로 변환한다.
     * @param ev         graph 가 생산한 도메인 이벤트.
     * @param camera_id  카메라 정체성(배포 속성) — graph 는 모르므로 여기서 주입.
     * @param out        채워질 DTO(호출자 소유). 기존 내용은 덮어쓴다.
     *
     * semantic_tag 는 graph::describe(ev) 결과로 채운다(서버 벡터 임베딩용).
     */
    void toDto(const graph::Event& ev,
               const std::string& camera_id,
               event::v1::EventDTO& out);

}