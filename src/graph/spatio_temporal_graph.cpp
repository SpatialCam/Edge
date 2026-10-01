#include "graph/spatio_temporal_graph.hpp"

#include <cmath>
#include <iomanip>

namespace edge::graph {
    SpatioTemporalGraph::SpatioTemporalGraph(int frame_width, int frame_height, Params params)
        : tracker_(params.tracker),
          frame_height_(frame_height),
          loiter_radius_px_(static_cast<float>(frame_width) *
              params.loiter_radius_ratio),
          loiter_dwell_ns_(static_cast<std::uint64_t>(
              params.loiter_dwell_sec * 1e9f)),
          event_classes(std::move(params.event_classes)),
          fall_classes_(std::move(params.fall_classes)),
          fall_aspect_standing_(params.fall_aspect_standing),
          fall_aspect_fallen_(params.fall_aspect_fallen),
          fall_window_ns_(static_cast<std::uint64_t>(
              params.fall_window_sec * 1e9f)),
          fall_descent_min_(params.fall_descent_min),
          fall_z_consistency_(params.fall_z_consistency) {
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

        // ---- 1) 트랙별 판정 + arbitration ----
        for (const auto& kv : tracks) {
            const int id = kv.first;
            const Track& trk = kv.second;

            // 대상 클래스: loitering 은 사람/반려동물(event_classes, 빈 집합=전체),
            // fall 은 person(fall_classes). 정적 가구는 둘 다 아님 → 상태도 안 만듦.
            const bool want_loiter = event_classes.empty() ||
                event_classes.count(trk.class_id) > 0;
            const bool want_fall = fall_classes_.count(trk.class_id) > 0;
            if (!want_loiter && !want_fall) continue;

            // 관측 게이트: 이번 프레임 미매칭 트랙은 box 가 고정된 유령 —
            // 판정에서 제외(ghost loitering 방지). 상태는 보존(재관측 시 이어감).
            if (trk.missed_frames > 0) continue;

            EventState& st = state_[id];

            // Arbitration: 우선순위 높은 순으로 평가, 첫 후보만 내보낸다.
            // 낮은 쪽도 평가는 한다 — 상태(anchor/타이머/이력) 갱신은 매 관측마다
            // 필요하고, 같은 프레임에 밀린 후보는 내부 fired 로 소비된다.
            std::optional<Event> chosen;
            if (want_fall) {
                if (auto e = checkFall(trk, st, ts_ns)) chosen = std::move(e);
            }
            if (want_loiter) {
                auto e = checkLoitering(trk, st, ts_ns);
                if (e && !chosen) chosen = std::move(e);
            }
            if (chosen) out.push_back(std::move(*chosen));
        }

        // ---- 2) 소멸 트랙의 이벤트 상태 정리(메모리 동기화) ----
        for (auto it = state_.begin(); it != state_.end();) {
            if (tracks.find(it->first) == tracks.end()) {
                it = state_.erase(it);
            }
            else {
                ++it;
            }
        }
    }

    std::optional<Event> SpatioTemporalGraph::checkFall(
        const Track& trk, EventState& st, std::uint64_t ts_ns) const {
        if (trk.box.width <= 0 || trk.box.height <= 0) return std::nullopt;

        const float aspect = static_cast<float>(trk.box.height) /
                             static_cast<float>(trk.box.width);
        const float cy = trk.box.y + trk.box.height * 0.5f;

        // window 밖 표본 제거. ts 역전(join nearest) 시 언더플로 방어:
        // 현재보다 미래 시각 표본은 오래된 것으로 보지 않고 남긴다.
        while (!st.fall_hist.empty()) {
            const std::uint64_t t0 = st.fall_hist.front().ts_ns;
            if (ts_ns > t0 && ts_ns - t0 > fall_window_ns_) st.fall_hist.pop_front();
            else break;
        }

        std::optional<Event> ev;

        if (st.fall_fired) {
            // 같은 낙하로 재발생 금지. 다시 서면(aspect 회복) 에피소드 종료.
            if (aspect >= fall_aspect_standing_) st.fall_fired = false;
        }
        else if (aspect <= fall_aspect_fallen_) {
            // window 안에서 "서 있던" 가장 최근 표본 → transition 최소로 측정.
            for (auto it = st.fall_hist.rbegin(); it != st.fall_hist.rend(); ++it) {
                if (it->aspect < fall_aspect_standing_) continue;

                const float descent = (cy - it->cy) /
                                      static_cast<float>(frame_height_);
                if (descent < fall_descent_min_) break; // 최근 직립 표본 기준 미달 → 낙하 아님

                FallData d;
                d.aspect_before = it->aspect;
                d.aspect_after = aspect;
                d.descent_ratio = descent;
                d.transition_sec = (ts_ns >= it->ts_ns)
                    ? static_cast<float>(ts_ns - it->ts_ns) / 1e9f : 0.0f;
                // depth 보조 확증: 전·후 모두 3D 이고, 같은 거리(Z 일관 —
                // ID switch/겹침 artifact 아님)에서 Y(카메라 좌표, 아래 +)가 증가.
                // ground-plane 이 없으므로 "바닥 도달" 증명은 아니다(§6).
                if (it->has_position && trk.has_position && it->position.z > 0.0f) {
                    const float dz = std::fabs(trk.position.z - it->position.z) /
                                     it->position.z;
                    d.depth_confirmed = (dz <= fall_z_consistency_) &&
                                        (trk.position.y > it->position.y);
                }
                ev = Event::fall(trk.track_id, trk.class_id, trk.box, ts_ns, d);
                st.fall_fired = true;
                break;
            }
        }

        st.fall_hist.push_back(FallSample{ts_ns, aspect, cy,
                                          trk.has_position, trk.position});
        return ev;
    }

    std::optional<Event> SpatioTemporalGraph::checkLoitering(
        const Track& trk, EventState& st, std::uint64_t ts_ns) const {
        const cv::Point2f c(
            trk.box.x + trk.box.width * 0.5f,
            trk.box.y + trk.box.height * 0.5f);

        if (!st.initialized) {
            // 새 트랙: 현재 위치를 anchor 로 정착 시작
            st.initialized = true;
            st.anchor = c;
            st.since_ns = ts_ns;
            st.loiter_fired = false;
            return std::nullopt;
        }

        const float dx = c.x - st.anchor.x;
        const float dy = c.y - st.anchor.y;
        const float disp = std::sqrt(dx * dx + dy * dy);

        if (disp > loiter_radius_px_) {
            // 반경 이탈 = 이동. anchor/타이머 리셋.
            st.anchor = c;
            st.since_ns = ts_ns;
            st.loiter_fired = false;
            return std::nullopt;
        }

        // anchor 반경 내 = 정착 유지. dwell 누적.
        // ts 역전(언더플로) 방어: join nearest 로 ts 가 드물게 뒤섞일 수 있음.
        const std::uint64_t dwell_ns =
            (ts_ns >= st.since_ns) ? (ts_ns - st.since_ns) : 0;
        if (st.loiter_fired || dwell_ns < loiter_dwell_ns_) return std::nullopt;

        st.loiter_fired = true; // 같은 정착 구간 중복 발생 방지(밀려도 소비)
        LoiteringData d;
        d.dwell_sec = static_cast<float>(dwell_ns) / 1e9f;
        d.anchor = cv::Point3f(st.anchor.x, st.anchor.y, 0.0f);
        d.metric_3d = false;
        return Event::loitering(trk.track_id, trk.class_id, trk.box, ts_ns, d);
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
                else s << "(" << p.x << ", " << p.y << ")px";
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
