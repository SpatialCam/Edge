#include "graph/spatio_temporal_graph.hpp"

#include <cmath>
#include <iomanip>

namespace edge::graph {
    SpatioTemporalGraph::SpatioTemporalGraph(int frame_width, Params params)
        : tracker_(params.tracker),
          loiter_radius_px_(static_cast<float>(frame_width) *
              params.loiter_radius_ratio),
          loiter_dwell_ns_(static_cast<std::uint64_t>(
              params.loiter_dwell_sec * 1e9f)),
          event_classes(std::move(params.event_classes)) {
    }

    std::vector<Event> SpatioTemporalGraph::update(
        std::vector<inference::Detection>& dets, std::uint64_t ts_ns) {
        tracker_.update(dets, ts_ns); // trackId 부여(in-place)

        std::vector<Event> events;
        checkAnomalies(ts_ns, events);
        return events;
    }

    void SpatioTemporalGraph::checkAnomalies(std::uint64_t ts_ns,
                                             std::vector<Event>& out) {
        const auto& tracks = tracker_.tracks();

        // ---- 1) 트랙별 정착/이동 갱신 + loitering 판별 ----
        for (const auto& kv : tracks) {
            const int id = kv.first;
            const Track& trk = kv.second;

            // loitering 은 사람/반려동물 행동만. 정적 가구(소파57/화분58/책73/
            // 꽃병75/식탁60 등)는 제외 — 안 움직여서 항상 loitering 으로 오발생.
            if (!event_classes.empty() &&
                event_classes.count(trk.class_id) == 0)
                continue;

            const cv::Point2f c(
                trk.box.x + trk.box.width * 0.5f,
                trk.box.y + trk.box.height * 0.5f);

            auto it = loiter_.find(id);
            if (it == loiter_.end()) {
                // 새 트랙: 현재 위치를 anchor 로 정착 시작
                loiter_.emplace(id, LoiterState{c, ts_ns, false});
                continue;
            }

            LoiterState& st = it->second;
            const float dx = c.x - st.anchor.x;
            const float dy = c.y - st.anchor.y;
            const float disp = std::sqrt(dx * dx + dy * dy);

            if (disp <= loiter_radius_px_) {
                // anchor 반경 내 = 정착 유지. dwell 누적.
                // ts 역전(언더플로) 방어: join nearest 로 ts 가 드물게 뒤섞일 수 있음.
                const std::uint64_t dwell_ns =
                    (ts_ns >= st.since_ns) ? (ts_ns - st.since_ns) : 0;
                if (!st.fired && dwell_ns >= loiter_dwell_ns_) {
                    const float dwell_sec = static_cast<float>(dwell_ns) / 1e9f;
                    out.push_back(Event{
                        EventType::Loitering, id, trk.class_id,
                        trk.box, ts_ns, LoiteringData{dwell_sec,
                            cv::Point3f(st.anchor.x, st.anchor.y, 0.0f), false}
                    });
                    st.fired = true; // 같은 정착 구간 중복 발생 방지
                }
            }
            else {
                // 반경 이탈 = 이동. anchor/타이머 리셋.
                st.anchor = c;
                st.since_ns = ts_ns;
                st.fired = false;
            }
        }

        // ---- 2) 소멸 트랙의 loiter 상태 정리(메모리 동기화) ----
        for (auto it = loiter_.begin(); it != loiter_.end();) {
            if (tracks.find(it->first) == tracks.end()) {
                it = loiter_.erase(it);
            }
            else {
                ++it;
            }
        }
    }

    // -- Event 팩토리 (type/payload 생성) --
    Event Event::loitering(int track_id, int class_id, cv::Rect box,
                           std::uint64_t ts_ns, LoiteringData d) {
        Event e;
        e.type = EventType::Loitering;
        e.track_id = track_id;
        e.class_id = class_id;
        e.timestamp_ns = ts_ns;
        e.box = box;
        e.payload = std::move(d);
        return e;
    }

    Event Event::fall(int track_id, int class_id, cv::Rect box,
                      std::uint64_t ts_ns, FallData d) {
        Event e;
        e.type = EventType::Fall;
        e.track_id = track_id;
        e.class_id = class_id;
        e.timestamp_ns = ts_ns;
        e.box = box;
        e.payload = std::move(d);
        return e;
    }

    Event Event::transit(int track_id, int class_id, cv::Rect box,
                         std::uint64_t ts_ns, TransitData d) {
        Event e;
        e.type = EventType::Transit;
        e.track_id = track_id;
        e.class_id = class_id;
        e.timestamp_ns = ts_ns;
        e.box = box;
        e.payload = std::move(d);
        return e;
    }

    // -- describe: payload 별 RAG 시맨틱 태그 --
    namespace {
        std::string track_prefix(const Event& e) {
            std::ostringstream os;
            os << "track " << e.track_id << " (class " << e.class_id << ")";
            return os.str();
        }
    }

    std::string describe(const Event& e) {
        std::ostringstream os;
        os << track_prefix(e) << std::fixed << std::setprecision(1);

        switch (e.type) {
        case EventType::Loitering: {
            const auto& d = std::get<LoiteringData>(e.payload);
            os << " loitered " << d.dwell_sec << "s at ";
            if (d.metric_3d)
                os << "(" << d.anchor.x << ", " << d.anchor.y << ", " << d.anchor.z << ")";
            else
                os << "(" << d.anchor.x << ", " << d.anchor.y << ")px";
            break;
        }
        case EventType::Fall: {
            const auto& d = std::get<FallData>(e.payload);
            os << " fell (h/w " << std::setprecision(2)
                << d.aspect_before << "->" << d.aspect_after
                << std::setprecision(1) << " in " << d.transition_sec << "s)";
            if (d.depth_confirmed) os << "[depth-confirmed]";
            break;
        }
        case EventType::Transit: {
            const auto& d = std::get<TransitData>(e.payload);
            auto pt = [&](const cv::Point3f& p) {
                std::ostringstream s;
                s << std::fixed << std::setprecision(1);
                if (d.metric_3d) s << "(" << p.x << ", " << p.y << ", " << p.z << ")";
                else             s << "(" << p.x << ", " << p.y << ")px";
                return s.str();
            };
            if (d.end == TransitEnd::ExitedFrame)
                os << " moved from " << pt(d.from)
                   << " then left the frame at " << pt(d.to);
            else
                os << " moved from " << pt(d.from) << " to " << pt(d.to);
            break;
        }
        }

        return os.str();
    }
}
