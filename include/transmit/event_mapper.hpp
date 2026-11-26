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

    struct EventStamp;   // event_stamp.hpp

    /**
     * Event 를 EventDTO 로 변환한다.
     * @param ev         graph 가 생산한 도메인 이벤트.
     * @param camera_id  카메라 정체성(배포 속성) — graph 는 모르므로 여기서 주입.
     * @param stamp      전송 메타(event_id, wall time). 이벤트당 한 번 찍은 값을 넘긴다
     *                   — 매퍼는 시계를 읽지 않는다(순수 함수 유지, 재전송 시 같은 값).
     * @param out        채워질 DTO(호출자 소유). 기존 내용은 덮어쓴다.
     *
     * semantic_tag 는 graph::describe(ev) 결과로 채운다(서버 벡터 임베딩용).
     * ev.timestamp_ns(steady)는 wire 로 나가지 않는다 — stamp.wall_time_unix_ms 가 대체.
     * frame_width/height 는 ev 의 값 그대로(0 = 모름) — 매퍼는 프레임을 보지 않는다.
     * present 도 ev.present 그대로(순서·상한은 graph 책임) — 매퍼는 거르지 않는다.
     */
    void toDto(const graph::Event& ev,
               const std::string& camera_id,
               const EventStamp& stamp,
               event::v1::EventDTO& out);

    /**
     * Event → 직렬화된 EventDTO bytes (저장/전송 단위).
     * 저장소에 넣는 것도, 서버로 보내는 것도 이 bytes 다 → 재전송이 원본과 바이트 단위로 같다.
     * UnknownDetected 의 JPEG 인코딩도 여기서 1회만 일어난다.
     */
    std::string encode(const graph::Event& ev,
                       const std::string& camera_id,
                       const EventStamp& stamp);

}