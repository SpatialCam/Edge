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
     * UnknownDetected: snapshot → snapshot_jpeg, scene(사진 프레임 축소본) → scene_jpeg (대표 이미지와 같은 품질,
     * 프레임 없음·인코딩 실패면 비움, 크기 상한 없음 — transmit/event_frames.hpp).
     * include_scene = false 면 scene 이 있어도 scene_jpeg 를 만들지 않는다(outbox 가 밀렸을 때 — SceneBacklogGuard).
     * present 도 ev.present 그대로(순서·상한은 graph 책임) — 매퍼는 거르지 않는다.
     */
    void toDto(const graph::Event& ev,
               const std::string& camera_id,
               const EventStamp& stamp,
               event::v1::EventDTO& out,
               bool include_scene = true);

    /**
     * Event → 직렬화된 EventDTO bytes (저장/전송 단위).
     * 저장소에 넣는 것도, 서버로 보내는 것도 이 bytes 다 → 재전송이 원본과 바이트 단위로 같다.
     * UnknownDetected 의 JPEG 인코딩도 여기서 1회만 일어난다.
     * scene_jpeg_out: UnknownDetected 에 실은 scene_jpeg 사본(없으면 빈 값)을 돌려준다 — 같은 축소본을 쓰는 클립
     * 대표 이미지가 다시 인코딩하지 않게(main 의 수용 훅). nullptr 이면 돌려주지 않는다.
     */
    std::string encode(const graph::Event& ev,
                       const std::string& camera_id,
                       const EventStamp& stamp,
                       std::string* scene_jpeg_out = nullptr,
                       bool include_scene = true);

    /**
     * dead-letter 로 옮길 레코드에서 UnknownData.scene_jpeg 를 뺀 bytes (사용자 결정 12-04).
     * 거부된 레코드는 다시 보내지 않는데, 장면에는 다른 사람 얼굴도 있다 → 남기지 않는다. snapshot_jpeg(그 사람의
     * crop)와 나머지 필드는 그대로라 사후 분석에는 충분하다.
     * 장면이 없는 레코드(다른 이벤트 종류·scene 없는 Unknown)와 파싱 못 하는 bytes 는 입력과 바이트 단위로 같은 값.
     * 던지지 않는다. EventForwarder::setDeadLetterFilter 에 그대로 넣을 수 있는 모양.
     */
    std::string stripSceneForDeadLetter(const std::string& record);

}