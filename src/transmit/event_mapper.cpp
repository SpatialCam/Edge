#include "transmit/event_mapper.hpp"
#include "transmit/event_stamp.hpp"
#include "transmit/event_frames.hpp"

#include "graph/spatio_temporal_graph.hpp"
#include "edge_event.pb.h"      // 빌드 디렉터리(generated)에서 생성됨

#include <opencv2/imgcodecs.hpp>
#include <spdlog/spdlog.h>

#include <cstdint>
#include <variant>
#include <vector>
#include <stdexcept>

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
            case graph::EventType::UnknownDetected: return pb::EVENT_TYPE_UNKNOWN_DETECTED;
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

        pb::LoiteringPhase toPbPhase(graph::LoiterPhase p) {
            switch (p) {
            case graph::LoiterPhase::Started: return pb::LOITERING_PHASE_STARTED;
            case graph::LoiterPhase::Ended:   return pb::LOITERING_PHASE_ENDED;
            }
            return pb::LOITERING_PHASE_UNSPECIFIED;
        }

        // payload variant → oneof. std::visit 로 arm 누락을 컴파일 타임에 막는다
        // (variant 에 arm 추가 시 이 overload set 이 안 맞으면 컴파일 에러).
        struct PayloadVisitor {
            pb::EventDTO& dto;
            const graph::Event& ev;
            const EventStamp& stamp;

            void operator()(const graph::LoiteringData& d) const {
                auto* p = dto.mutable_loitering();
                p->set_dwell_sec(d.dwell_sec);
                fillPoint3(d.anchor, p->mutable_anchor());
                p->set_metric_3d(d.metric_3d);
                p->set_phase(toPbPhase(d.phase));
                // episode 키: 프로세스 접두어 + graph 번호. 두 이벤트가 시계와 무관하게 같은 값.
                if (d.episode_seq != 0)
                    p->set_episode_id(stamp.instance_id + "-ep" + std::to_string(d.episode_seq));
                // 시작 시각(표시용) = 이 이벤트의 wall − (이벤트 − 체류 시작). 같은 스탬프 기준 환산이라 dwell 과 일관.
                // STARTED 는 시각이 체류 시작보다 lead_loiter 만큼 이르다(마커 여유) → 부호 있는 차이로 실제 시작을 낸다.
                const std::int64_t back_ms =
                    (static_cast<std::int64_t>(ev.timestamp_ns) - static_cast<std::int64_t>(d.episode_start_ns)) / 1'000'000LL;
                p->set_episode_start_wall_ms(stamp.wall_time_unix_ms - back_ms);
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
            void operator()(const graph::UnknownData& d) const {
                auto* p = dto.mutable_unknown();
                p->set_profile_id(d.profile_id);
                p->mutable_embedding()->Add(d.embedding.begin(), d.embedding.end());
                p->set_best_score(d.best_score);
                p->set_best_profile_id(d.best_profile_id);
                // JPEG 인코딩은 여기(transmit 스레드)에서: graph(orchestrator)는 crop clone
                // 만 하고 인코딩 비용(수 ms)을 실시간 경로 밖으로 뺀다.
                if (!d.snapshot.empty()) {
                    std::vector<unsigned char> jpg;
                    const std::vector<int> params{cv::IMWRITE_JPEG_QUALITY, kSnapshotJpegQuality};
                    if (cv::imencode(".jpg", d.snapshot, jpg, params))
                        p->set_snapshot_jpeg(jpg.data(), jpg.size());
                    else
                        spdlog::warn("toDto: snapshot JPEG encode failed ({})", d.profile_id);
                }
                // 장면: snapshot 을 자른 프레임의 전체 화면(orchestrator 가 클립 대표 이미지와 같은 축소로 넣음).
                // 대표 이미지와 같은 품질로 인코딩한다. 프레임 없음·인코딩 실패·상한 초과 → 비운다(이벤트는 그대로 나감).
                // 로그에는 크기만 남긴다.
                if (!d.scene.empty()) {
                    std::string jpg = encodeFrameJpeg(d.scene, "toDto: scene");
                    if (jpg.size() > kSceneJpegMaxBytes) {
                        spdlog::warn("toDto: scene JPEG {} bytes ({}x{}) is over the {} byte limit -> sent without "
                                     "scene_jpeg ({})", jpg.size(), d.scene.cols, d.scene.rows, kSceneJpegMaxBytes,
                                     d.profile_id);
                    } else if (!jpg.empty()) {
                        spdlog::debug("toDto: scene JPEG {} bytes ({}x{}) for {}", jpg.size(), d.scene.cols,
                                      d.scene.rows, d.profile_id);
                        p->set_scene_jpeg(std::move(jpg));
                    }
                }
            }

            // 썸네일 용도라 85 면 충분 (사람 crop ~150x400 → 대략 10~20KB)
            static constexpr int kSnapshotJpegQuality = 85;
        };

    }  // namespace

    void toDto(const graph::Event& ev,
               const std::string& camera_id,
               const EventStamp& stamp,
               pb::EventDTO& out) {
        out.Clear();   // 재사용되는 DTO 일 수 있으므로(oneof 잔재 방지) 초기화

        out.set_type(toPbType(ev.type));
        out.set_track_id(ev.track_id);
        out.set_class_id(ev.class_id);
        out.set_camera_id(camera_id);
        out.set_event_id(stamp.event_id);
        out.set_wall_time_unix_ms(stamp.wall_time_unix_ms);
        // 판정 프레임 시각(box·keyframe 의 시점). 직접 만든 스탬프(0)는 발생 시각으로 — 새 엣지는 0 을 보내지 않는다.
        out.set_judged_wall_ms(stamp.judged_wall_ms ? stamp.judged_wall_ms : stamp.wall_time_unix_ms);
        // 판정 프레임 원본 px (0 = 모름 — 프레임 없이 닫힌 관측 단절 Ended). 서버 crop 비율용.
        out.set_frame_width(ev.frame_width);
        out.set_frame_height(ev.frame_height);
        out.set_profile_id(ev.profile_id);
        out.set_profile_known(ev.profile_known);

        // 서버 벡터 임베딩(Pinecone)용 시맨틱 태그 — 엣지가 생성(Thread 3).
        out.set_semantic_tag(graph::describe(ev));

        auto* box = out.mutable_box();
        box->set_x(ev.box.x);
        box->set_y(ev.box.y);
        box->set_width(ev.box.width);
        box->set_height(ev.box.height);

        // 장면 동반 대상 (주체 제외, graph 가 정렬·상한 적용). 비어 있으면 필드 없음 = 구 엣지와 같은 wire.
        for (const auto& o : ev.present) {
            auto* p = out.add_present();
            p->set_track_id(o.track_id);
            p->set_class_id(o.class_id);
            auto* b = p->mutable_box();
            b->set_x(o.box.x);
            b->set_y(o.box.y);
            b->set_width(o.box.width);
            b->set_height(o.box.height);
            p->set_profile_id(o.profile_id);
            p->set_profile_known(o.profile_known);
        }

        // 가구 기준 위치 (주체 기준, graph 가 타입별 시점·상한 적용). 비면 필드 없음 = 구 엣지와 같은 wire.
        for (const auto& pl : ev.places) {
            auto* p = out.add_places();
            p->set_class_id(pl.class_id);
            auto* b = p->mutable_box();
            b->set_x(pl.box.x);
            b->set_y(pl.box.y);
            b->set_width(pl.box.width);
            b->set_height(pl.box.height);
            p->set_relation(pl.relation == graph::PlaceRelation::On ? edge::event::v1::PLACE_RELATION_ON
                                                                   : edge::event::v1::PLACE_RELATION_IN_FRONT);
        }

        std::visit(PayloadVisitor{out, ev, stamp}, ev.payload);
    }

    std::string encode(const graph::Event& ev,
                       const std::string& camera_id,
                       const EventStamp& stamp,
                       std::string* scene_jpeg_out) {
        pb::EventDTO dto;
        toDto(ev, camera_id, stamp, dto);
        if (scene_jpeg_out) {
            if (dto.has_unknown()) *scene_jpeg_out = dto.unknown().scene_jpeg();
            else scene_jpeg_out->clear();
        }
        std::string out;
        // 실패 조건은 필수 필드 누락뿐인데 proto3 엔 required 가 없다 → 사실상 불가.
        // 그래도 계약상 실패를 무시하지 않는다(빈 bytes 저장 방지).
        if (!dto.SerializeToString(&out))
            throw std::runtime_error("encode: SerializeToString failed");
        return out;
    }

    std::string stripSceneForDeadLetter(const std::string& record) {
        pb::EventDTO dto;
        if (!dto.ParseFromString(record)) {
            spdlog::debug("dead-letter: record does not parse ({} bytes) -> stored unchanged", record.size());
            return record;
        }
        // 장면이 없으면 다시 직렬화하지 않는다 → 입력과 바이트 단위로 같다
        if (!dto.has_unknown() || dto.unknown().scene_jpeg().empty()) return record;
        const std::size_t scene_bytes = dto.unknown().scene_jpeg().size();
        dto.mutable_unknown()->clear_scene_jpeg();
        std::string out;
        if (!dto.SerializeToString(&out) || out.empty()) {
            spdlog::warn("dead-letter: could not re-serialize {} -> stored unchanged", dto.event_id());
            return record;
        }
        spdlog::debug("dead-letter: {} stored without scene_jpeg ({} -> {} bytes, scene {} bytes)", dto.event_id(),
                      record.size(), out.size(), scene_bytes);
        return out;
    }

}