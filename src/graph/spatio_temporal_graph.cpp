#include "graph/spatio_temporal_graph.hpp"

#include <cmath>
#include <iomanip>
#include <spdlog/spdlog.h>

namespace edge::graph {
    namespace {
        float dist2(const cv::Point2f& a, const cv::Point2f& b) {
            const float dx = a.x - b.x;
            const float dy = a.y - b.y;
            return std::sqrt(dx * dx + dy * dy);
        }

        float dist3(const spatial::Point3D& a, const spatial::Point3D& b) {
            const float dx = a.x - b.x;
            const float dy = a.y - b.y;
            const float dz = a.z - b.z;
            return std::sqrt(dx * dx + dy * dy + dz * dz);
        }

        cv::Point3f toCv(const spatial::Point3D& p) { return cv::Point3f(p.x, p.y, p.z); }

        // 축별 median (n 은 수~수십 개). 짝수면 상위 중앙값.
        template <class It>
        spatial::Point3D median3(It begin, It end) {
            std::array<std::vector<float>, 3> ax;
            for (It it = begin; it != end; ++it) {
                ax[0].push_back(it->x);
                ax[1].push_back(it->y);
                ax[2].push_back(it->z);
            }
            const std::size_t n = ax[0].size();
            spatial::Point3D m;
            float* out[3] = {&m.x, &m.y, &m.z};
            for (int k = 0; k < 3; ++k) {
                std::nth_element(ax[k].begin(), ax[k].begin() + n / 2, ax[k].end());
                *out[k] = ax[k][n / 2];
            }
            return m;
        }

        constexpr std::size_t kMaxSegSamples = 32; // 구간 3D 표본 상한(최근 우선)
        // 반경 판정 기준점은 구간 첫 K 개 평활값의 median 으로 만든 뒤 고정.
        // 계속 갱신하면 걷는 동안 기준점이 사람을 따라가(creep) 반경을 못 벗어난다.
        constexpr std::size_t kRefSamples = 3;

        std::uint64_t toNs(float sec) { return static_cast<std::uint64_t>(sec * 1e9f); }
    }

    SpatioTemporalGraph::SpatioTemporalGraph(int frame_width, int frame_height, Params params)
        : tracker_(params.tracker),
          frame_width_(frame_width),
          frame_height_(frame_height),
          loiter_radius_px_(static_cast<float>(frame_width) *
              params.loiter_radius_ratio),
          loiter_dwell_ns_(toNs(params.loiter_dwell_sec)),
          settle_ns_(toNs(params.settle_sec)),
          loiter_radius_rel_(params.loiter_radius_rel),
          transit_dist_rel_(params.transit_dist_rel),
          transit_dist_ratio_(params.transit_dist_ratio),
          smooth_window_ns_(toNs(params.smooth_window_sec)),
          smooth_min_samples_(std::max(1, params.smooth_min_samples)),
          exit_margin_px_(params.exit_margin_px),
          event_classes(std::move(params.event_classes)),
          fall_classes_(std::move(params.fall_classes)),
          fall_aspect_standing_(params.fall_aspect_standing),
          fall_aspect_fallen_(params.fall_aspect_fallen),
          fall_window_ns_(toNs(params.fall_window_sec)),
          fall_descent_min_(params.fall_descent_min),
          fall_z_consistency_(params.fall_z_consistency) {
        // 임계 관계 sanity — 깨지면 정착 지터만으로 Transit 이 나거나
        // 정착/이동 경계가 뒤집힌다. 동작은 시키되 경고로 드러낸다.
        if (transit_dist_rel_ <= loiter_radius_rel_)
            spdlog::warn("graph: transit_dist_rel({}) <= loiter_radius_rel({})",
                         transit_dist_rel_, loiter_radius_rel_);
        if (transit_dist_ratio_ * frame_width_ <= loiter_radius_px_)
            spdlog::warn("graph: transit 2D dist({}px) <= loiter radius({}px)",
                         transit_dist_ratio_ * frame_width_, loiter_radius_px_);
        if (settle_ns_ >= loiter_dwell_ns_)
            spdlog::warn("graph: settle_sec >= loiter_dwell_sec — Transit/Loitering "
                "same-frame collision every settle");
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

            // 대상 클래스: loitering/transit 은 사람/반려동물(event_classes,
            // 빈 집합=전체), fall 은 person(fall_classes). 정적 가구는 둘 다 아님.
            const bool want_settle = event_classes.empty() ||
                event_classes.count(trk.class_id) > 0;
            const bool want_fall = fall_classes_.count(trk.class_id) > 0;
            if (!want_settle && !want_fall) continue;

            // 관측 게이트: 이번 프레임 미매칭 트랙은 box 가 고정된 유령 —
            // 판정에서 제외(ghost loitering 방지). 상태는 보존(재관측 시 이어감).
            if (trk.missed_frames > 0) continue;

            EventState& st = state_[id];
            st.settle_enabled = want_settle;
            st.class_id = trk.class_id;

            const auto s3 = smoothPosition(trk, st, ts_ns);

            // Arbitration: Fall > Transit > Loitering. 낮은 쪽도 평가는 한다 —
            // 상태 갱신은 매 관측마다 필요하고, 밀린 후보는 내부 fired 로 소비된다.
            std::optional<Event> chosen;
            if (want_fall) {
                if (auto e = checkFall(trk, st, ts_ns)) chosen = std::move(e);
            }
            if (want_settle) {
                SettleResult r = checkSettle(trk, st, ts_ns, s3);
                if (r.transit && !chosen) chosen = std::move(r.transit);
                if (r.loitering && !chosen) chosen = std::move(r.loitering);
            }
            if (chosen) out.push_back(std::move(*chosen));

            // 마지막 관측 (트랙 소멸 시 ExitedFrame 의 B)
            st.last_box = trk.box;
            st.last_seen_ns = ts_ns;
            st.last2d = cv::Point2f(trk.box.x + trk.box.width * 0.5f,
                                    trk.box.y + trk.box.height * 0.5f);
            st.last3d_valid = trk.has_position;
            if (trk.has_position) st.last3d = trk.position;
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

    std::optional<spatial::Point3D> SpatioTemporalGraph::smoothPosition(
        const Track& trk, EventState& st, std::uint64_t ts_ns) const {
        // window 밖 표본 제거 (ts 역전 시 언더플로 방어 — checkFall 과 동일 규칙)
        while (!st.pos_hist.empty()) {
            const std::uint64_t t0 = st.pos_hist.front().ts_ns;
            if (ts_ns > t0 && ts_ns - t0 > smooth_window_ns_) st.pos_hist.pop_front();
            else break;
        }
        if (trk.has_position) st.pos_hist.push_back(PosSample{ts_ns, trk.position});

        if (st.pos_hist.size() < static_cast<std::size_t>(smooth_min_samples_))
            return std::nullopt;
        std::vector<spatial::Point3D> v;
        v.reserve(st.pos_hist.size());
        for (const auto& s : st.pos_hist) v.push_back(s.p);
        return median3(v.begin(), v.end());
    }

    void SpatioTemporalGraph::startSegment(EventState& st, const cv::Point2f& c,
                                           std::uint64_t ts_ns) {
        st.anchor = c;
        st.ref_samples.clear();
        st.ref3d_valid = false;
        st.ref3d = spatial::Point3D{};
        st.seg_samples.clear();
        st.seg3d_valid = false;
        st.seg3d = spatial::Point3D{};
        st.since_ns = ts_ns;
        st.settled = false;
        st.loiter_fired = false;
    }

    void SpatioTemporalGraph::addSegmentSample(
        EventState& st, const std::optional<spatial::Point3D>& s3) const {
        // 구간 기준점도 "평활값"으로 만든다 — 비교값(평활, lag 有)과 같은 시간축.
        // raw(현재)로 기준점을 찍고 평활(과거)과 비교하면, 뒤처진 평활값이 기준점을
        // 뒤에서 통과하는 동안 반경 내에 머물러 걷는 중에 "정착" 오판이 난다.
        // 같은 시간축이면 lag 는 판정을 틀리게 하지 않고 일관되게 늦출 뿐이다.
        if (!s3) return;
        // 반경 판정 기준점: 구간 첫 K 개 평활값 median → 이후 고정(creep 방지).
        if (st.ref_samples.size() < kRefSamples) {
            st.ref_samples.push_back(*s3);
            st.ref3d = median3(st.ref_samples.begin(), st.ref_samples.end());
            st.ref3d_valid = true;
        }
        st.seg_samples.push_back(*s3);
        if (st.seg_samples.size() > kMaxSegSamples) st.seg_samples.pop_front();
        // 구간 좌표(A/B 보고용): 구간 내 평활값 median — 출발/도착 ramp 몇 프레임이
        // 섞여도 정지 표본이 다수라 정지 위치로 수렴한다.
        st.seg3d = median3(st.seg_samples.begin(), st.seg_samples.end());
        st.seg3d_valid = true;
    }

    std::optional<TransitData> SpatioTemporalGraph::makeTransit(
        const cv::Point2f& a2, bool a3_valid, const spatial::Point3D& a3,
        const cv::Point2f& b2, bool b3_valid, const spatial::Point3D& b3,
        TransitEnd end) const {
        TransitData d;
        d.end = end;
        // §5-2: metric_3d = (A 3D) ∧ (B 3D). 하나라도 없으면 2D — 섞지 않는다.
        if (a3_valid && b3_valid) {
            const float dist = dist3(a3, b3);
            spdlog::debug("graph: transit cand 3D dist={:.3f} (thr {:.3f})",
                          dist, transit_dist_rel_);
            if (dist < transit_dist_rel_) return std::nullopt;
            d.from = toCv(a3);
            d.to = toCv(b3);
            d.metric_3d = true;
        }
        else {
            const float ratio = dist2(a2, b2) / static_cast<float>(frame_width_);
            spdlog::debug("graph: transit cand 2D dist={:.3f}W (thr {:.3f}W)",
                          ratio, transit_dist_ratio_);
            if (ratio < transit_dist_ratio_) return std::nullopt;
            d.from = cv::Point3f(a2.x, a2.y, 0.0f);
            d.to = cv::Point3f(b2.x, b2.y, 0.0f);
            d.metric_3d = false;
        }
        return d;
    }

    SpatioTemporalGraph::SettleResult SpatioTemporalGraph::checkSettle(
        const Track& trk, EventState& st, std::uint64_t ts_ns,
        const std::optional<spatial::Point3D>& s3) const {
        SettleResult r;
        const cv::Point2f c(trk.box.x + trk.box.width * 0.5f,
                            trk.box.y + trk.box.height * 0.5f);

        if (!st.initialized) {
            // 새 트랙: 입장 구간 시작 (first_segment = true 기본값)
            st.initialized = true;
            startSegment(st, c, ts_ns);
            addSegmentSample(st, s3);
            return r;
        }

        // 이동 판정: 3D 우선(현재 평활 3D·구간 3D 모두 있음), 아니면 2D 폴백.
        // 한 거리 계산에 2D/3D 혼합 금지.
        const bool use3d = s3.has_value() && st.ref3d_valid;
        const float disp = use3d ? dist3(*s3, st.ref3d) : dist2(c, st.anchor);
        const float radius = use3d ? loiter_radius_rel_ : loiter_radius_px_;
        spdlog::debug("graph: trk={} {} disp={:.3f} r={:.3f} Z={:.3f} dwell={:.1f}s",
                      trk.track_id, use3d ? "3D" : "2D", disp, radius,
                      s3 ? s3->z : -1.0f,
                      (ts_ns >= st.since_ns) ? (ts_ns - st.since_ns) / 1e9 : 0.0);

        if (disp > radius) {
            // 구간 종료. 정착했던 구간(또는 입장 구간)이면 Transit 출발점 A 로 보존.
            // 정착 없이 지나간 구간(이동 중 매 프레임 리셋)은 A 를 덮어쓰지 않는다.
            if (st.settled || st.first_segment) {
                st.has_origin = true;
                st.origin2d = st.anchor;
                st.origin3d_valid = st.seg3d_valid;
                st.origin3d = st.seg3d;
            }
            st.first_segment = false;
            startSegment(st, c, ts_ns);
            addSegmentSample(st, s3);
            return r;
        }

        // 반경 내 = 정착 유지. 구간 3D 갱신(정지 표본 median).
        addSegmentSample(st, s3);

        // ts 역전(언더플로) 방어: join nearest 로 ts 가 드물게 뒤섞일 수 있음.
        const std::uint64_t dwell_ns =
            (ts_ns >= st.since_ns) ? (ts_ns - st.since_ns) : 0;

        // 정착 확정 → B 확정 → A→B Transit 판정. A 는 판정 후 소비(성립 여부 무관):
        // 다음 Transit 은 이 B 를 떠날 때 새 A 로 시작.
        if (!st.settled && dwell_ns >= settle_ns_) {
            st.settled = true;
            if (st.has_origin) {
                if (auto d = makeTransit(st.origin2d, st.origin3d_valid, st.origin3d,
                                         st.anchor, st.seg3d_valid, st.seg3d,
                                         TransitEnd::Settled)) {
                    r.transit = Event::transit(trk.track_id, trk.class_id, trk.box,
                                               ts_ns, *d);
                }
                st.has_origin = false;
            }
        }

        if (!st.loiter_fired && dwell_ns >= loiter_dwell_ns_) {
            st.loiter_fired = true; // 구간당 1회(밀려도 소비)
            LoiteringData d;
            d.dwell_sec = static_cast<float>(dwell_ns) / 1e9f;
            if (st.seg3d_valid) {
                d.anchor = toCv(st.seg3d);
                d.metric_3d = true;
            }
            else {
                d.anchor = cv::Point3f(st.anchor.x, st.anchor.y, 0.0f);
                d.metric_3d = false;
            }
            r.loitering = Event::loitering(trk.track_id, trk.class_id, trk.box,
                                           ts_ns, d);
        }
        return r;
    }

    std::optional<Event> SpatioTemporalGraph::checkExit(int track_id,
                                                        const EventState& st) const {
        if (!st.initialized || !st.settle_enabled) return std::nullopt;

        // 프레임 이탈 = 마지막 관측 box 가 경계 접촉 (+ 트랙 소멸 = 호출 시점).
        // 경계 밖이 아닌 곳에서 사라짐(가림/미검출)은 Transit 아님.
        const cv::Rect& b = st.last_box;
        const bool at_border =
            b.x <= exit_margin_px_ || b.y <= exit_margin_px_ ||
            b.x + b.width >= frame_width_ - exit_margin_px_ ||
            b.y + b.height >= frame_height_ - exit_margin_px_;
        if (!at_border) return std::nullopt;

        // A: 마지막 구간이 정착 상태였거나 입장 구간이면 그 구간 자체,
        //    아니면(이동 중 이탈) 보존된 A.
        cv::Point2f a2;
        bool a3v;
        spatial::Point3D a3;
        if (st.settled || st.first_segment) {
            a2 = st.anchor;
            a3v = st.seg3d_valid;
            a3 = st.seg3d;
        }
        else if (st.has_origin) {
            a2 = st.origin2d;
            a3v = st.origin3d_valid;
            a3 = st.origin3d;
        }
        else {
            return std::nullopt;
        }

        auto d = makeTransit(a2, a3v, a3, st.last2d, st.last3d_valid, st.last3d,
                             TransitEnd::ExitedFrame);
        if (!d) return std::nullopt;
        return Event::transit(track_id, st.class_id, st.last_box, st.last_seen_ns, *d);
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
                                       ? static_cast<float>(ts_ns - it->ts_ns) / 1e9f
                                       : 0.0f;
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

        st.fall_hist.push_back(FallSample{
            ts_ns, aspect, cy,
            trk.has_position, trk.position
        });
        return ev;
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
