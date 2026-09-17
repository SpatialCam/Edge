#include "transmit/event_mapper.hpp"

#include "graph/spatio_temporal_graph.hpp"
#include "edge_event.pb.h"      // 빌드 디렉터리(generated)에서 생성됨

#include <variant>

namespace edge::transmit {

    namespace pb = edge::event::v1;

    namespace {

        void fillPoint3(const cv::Point3f& src, pb::Point3* dst) {
            dst->set_x(src.x);
            dst->set_y(src.y);
            dst->set_z(src.z);
        }

        pb::EventType toPbType(graph::EventType t) {
            switch (t) {
            case graph::EventType::Loitering: return pb::EVENT_TYPE_LOITERING;
            case graph::EventType::Fall:      return pb::EVENT_TYPE_FALL;
            case graph::EventType::Transit:   return pb::EVENT_TYPE_TRANSIT;
            }
            return pb::EVENT_TYPE_UNSPECIFIED;
        }

        pb::TransitEnd toPbEnd(graph::TransitEnd e) {
            switch (e) {
            case graph::TransitEnd::Settled:     return pb::TRANSIT_END_SETTLED;
            case graph::TransitEnd::ExitedFrame: return pb::TRANSIT_END_EXITED_FRAME;
            }
            return pb::TRANSIT_END_UNSPECIFIED;
        }

        // payload variant → oneof. std::visit 로 arm 누락을 컴파일 타임에 막는다
        // (variant 에 arm 추가 시 이 overload set 이 안 맞으면 컴파일 에러).
        struct PayloadVisitor {
            pb::EventDTO& dto;

            void operator()(const graph::LoiteringData& d) const {
                auto* p = dto.mutable_loitering();
                p->set_dwell_sec(d.dwell_sec);
                fillPoint3(d.anchor, p->mutable_anchor());
                p->set_metric_3d(d.metric_3d);
            }
            void operator()(const graph::FallData& d) const {
                auto* p = dto.mutable_fall();
                p->set_aspect_before(d.aspect_before);
                p->set_aspect_after(d.aspect_after);
                p->set_descent_ratio(d.descent_ratio);
                p->set_transition_sec(d.transition_sec);
                p->set_depth_confirmed(d.depth_confirmed);
            }
            void operator()(const graph::TransitData& d) const {
                auto* p = dto.mutable_transit();
                fillPoint3(d.from, p->mutable_from());
                fillPoint3(d.to, p->mutable_to());
                p->set_metric_3d(d.metric_3d);
                p->set_end(toPbEnd(d.end));
            }
        };

    }  // namespace

    void toDto(const graph::Event& ev,
               const std::string& camera_id,
               pb::EventDTO& out) {
        out.Clear();   // 재사용되는 DTO 일 수 있으므로(oneof 잔재 방지) 초기화

        out.set_type(toPbType(ev.type));
        out.set_track_id(ev.track_id);
        out.set_class_id(ev.class_id);
        out.set_timestamp_ns(ev.timestamp_ns);
        out.set_camera_id(camera_id);

        // 서버 벡터 임베딩(Pinecone)용 시맨틱 태그 — 엣지가 생성(Thread 3).
        out.set_semantic_tag(graph::describe(ev));

        auto* box = out.mutable_box();
        box->set_x(ev.box.x);
        box->set_y(ev.box.y);
        box->set_width(ev.box.width);
        box->set_height(ev.box.height);

        std::visit(PayloadVisitor{out}, ev.payload);
    }

}