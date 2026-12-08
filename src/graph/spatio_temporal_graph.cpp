#include "graph/spatio_temporal_graph.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <exception>
#include <iomanip>
#include <set>
#include <sstream>

namespace edge::graph {
    namespace {
        float rectIou(const cv::Rect& a, const cv::Rect& b) {
            const float inter = static_cast<float>((a & b).area());
            const float uni = static_cast<float>(a.area() + b.area()) - inter;
            return uni > 0.0f ? inter / uni : 0.0f;
        }

        // 클래스 게이트의 '그룹에 없는 대상 클래스' = event_classes. 명시하지 않았으면 graph 의 값을 쓴다.
        ObjectTracker::Params withGateClasses(ObjectTracker::Params p, const std::set<int>& event_classes) {
            if (p.gate_classes.empty()) p.gate_classes = event_classes;
            return p;
        }

        // 가구를 가리는 주체 = 이벤트 대상 클래스 (비면 = 전체 허용이라 PlaceParams 기본 사람·고양이·개 유지)
        PlaceParams withSubjectClasses(PlaceParams p, const std::set<int>& event_classes) {
            if (!event_classes.empty()) p.subject_classes = event_classes;
            return p;
        }

        // A(가림으로 끊긴 episode 이어받기)의 대상: 가려진 트랙 · 가린 트랙 · 이어받는 트랙 모두 사람 (COCO person)
        constexpr int kPersonClass = 0;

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

        cv::Point2f centroid(const cv::Rect& b) {
            return cv::Point2f(b.x + b.width * 0.5f, b.y + b.height * 0.5f);
        }

        cv::Point3f toCv(const spatial::Point3D& p) { return cv::Point3f(p.x, p.y, p.z); }

        // 축별 median (n 은 수~수십 개). 짝수면 상위 중앙값. 빈 범위면 nullopt.
        template <class It>
        std::optional<spatial::Point3D> median3(It begin, It end) {
            if (begin == end) return std::nullopt;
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

        constexpr std::size_t kMaxSegSamples = 32;  // 구간 3D 표본 상한(최근 우선)
        constexpr std::size_t kMaxSegHeights = 90;  // ② 기준 높이 표본 상한(최근 우선, 30 fps 에서 약 3 s)
        // 반경 판정 기준점은 구간 첫 K 개 평활값의 median 으로 만든 뒤 고정.
        // 계속 갱신하면 걷는 동안 기준점이 사람을 따라가(creep) 반경을 못 벗어난다.
        // K 는 스윕(3/4/5)으로 선정: 3 만 느린 걸음 검출과 지터 내성을 둘 다 만족.
        constexpr std::size_t kRefSamples = 3;

        // 화면 속 주체 들어감에 필요한 연속 화면 판정 관측 프레임 수 (screen_enter_sec > 0 일 때). 2 개(관측 두 번)만으로는
        // 들어가지 않게 — 사이에 관측이 없었던 두 판정이 enter 만큼 떨어져 있어도 화면 속이 되지 않는다.
        constexpr int kScreenEnterMinFrames = 3;

        std::uint64_t toNs(float sec) { return static_cast<std::uint64_t>(sec * 1e9f); }

        std::uint64_t elapsed(std::uint64_t now, std::uint64_t since) {
            // ts 역전(언더플로) 방어: join nearest 로 ts 가 드물게 뒤섞일 수 있음.
            return (now >= since) ? (now - since) : 0;
        }
    }

    // ================= Segment / SettleState =================

    SpatioTemporalGraph::Segment SpatioTemporalGraph::Segment::begin(
        const cv::Point2f& c, std::uint64_t ts_ns) {
        Segment s;
        s.anchor = c;
        s.since_ns = ts_ns;
        s.last_inside_ns = ts_ns;
        return s;
    }

    void SpatioTemporalGraph::Segment::add(const std::optional<spatial::Point3D>& s3) {
        if (!s3) return;
        if (ref.size() < kRefSamples) ref.push_back(*s3);   // 첫 K 개 이후 기준점 고정
        samples.push_back(*s3);
        if (samples.size() > kMaxSegSamples) samples.pop_front();
    }

    void SpatioTemporalGraph::Segment::addHeight(int h) {
        heights.push_back(static_cast<float>(h));
        if (heights.size() > kMaxSegHeights) heights.pop_front();
    }

    float SpatioTemporalGraph::Segment::hRef() const {
        if (heights.empty()) return 0.0f;
        std::vector<float> v(heights.begin(), heights.end());
        const auto mid = v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2);
        std::nth_element(v.begin(), mid, v.end());
        return *mid;   // 짝수 개면 위쪽 중앙값 — 반경 하한·상한 사이 값이라 충분
    }

    std::optional<spatial::Point3D> SpatioTemporalGraph::Segment::ref3d() const {
        return median3(ref.begin(), ref.end());
    }

    std::optional<spatial::Point3D> SpatioTemporalGraph::Segment::pos3d() const {
        // 출발/도착 ramp 몇 프레임이 섞여도 정지 표본이 다수라 정지 위치로 수렴.
        return median3(samples.begin(), samples.end());
    }

    SpatioTemporalGraph::Loc SpatioTemporalGraph::SettleState::lastLoc() const {
        return Loc{centroid(last_box), last3d, static_cast<float>(last_box.height)};
    }

    // ================= SpatioTemporalGraph =================

    SpatioTemporalGraph::SpatioTemporalGraph(int frame_width, int frame_height,
                                             Params params, IReIdExtractor* reid,
                                             IProfileGallery* gallery)
        : tracker_(withGateClasses(params.tracker, params.event_classes)),
          frame_width_(frame_width),
          frame_height_(frame_height),
          loiter_radius_px_(static_cast<float>(frame_width) *
              params.loiter_radius_ratio),
          loiter_dwell_ns_(toNs(params.loiter_dwell_sec)),
          settle_ns_(toNs(params.settle_sec)),
          // 음수는 uint64 변환이 정의되지 않으므로 0(=히스테리시스 끔)으로 막는다
          loiter_leave_ns_(toNs(std::max(0.0f, params.loiter_leave_sec))),
          loiter_merge_ns_(toNs(std::max(0.0f, params.loiter_merge_sec))),
          // 범위 밖은 끔(0)·전부 덮임(1)으로 자른다. F2 보류가 없으면(merge 0) 기다릴 시간이 없어 꺼진다
          occlusion_cover_min_(params.loiter_merge_sec > 0.0f ? std::clamp(params.occlusion_cover_min, 0.0f, 1.0f) : 0.0f),
          move_require_2d_(params.move_require_2d),
          // 0 이하 = 끔, 아니면 1 이상(1 미만이면 2D 반경 안의 움직임까지 "먼 이동"이 되어 F1 과 어긋난다)
          move_2d_far_k_(params.move_2d_far_k > 0.0f ? std::max(1.0f, params.move_2d_far_k) : 0.0f),
          radius_box_k_(std::max(0.0f, params.radius_box_k)),
          radius_max_px_(static_cast<float>(frame_width) * std::max(0.0f, params.radius_max_ratio)),
          radius_box_f1_only_(params.radius_box_f1_only),
          place_cache_(withSubjectClasses(params.place, params.event_classes)),
          place_majority_ns_(toNs(std::max(0.0f, params.place.majority_sec))),
          loiter_radius_rel_(params.loiter_radius_rel),
          transit_dist_rel_(params.transit_dist_rel),
          transit_dist_ratio_(params.transit_dist_ratio),
          smooth_window_ns_(toNs(params.smooth_window_sec)),
          smooth_min_samples_(std::max(1, params.smooth_min_samples)),
          exit_margin_px_(params.exit_margin_px),
          exit_edges_lr_(params.exit_edges_lr),
          event_classes_(std::move(params.event_classes)),
          fall_classes_(std::move(params.fall_classes)),
          fall_aspect_standing_(params.fall_aspect_standing),
          fall_aspect_fallen_(params.fall_aspect_fallen),
          fall_window_ns_(toNs(params.fall_window_sec)),
          fall_transit_suppress_ns_(toNs(std::max(0.0f, params.fall_transit_suppress_sec))),
          fall_transition_min_ns_(toNs(std::max(0.0f, params.fall_transition_min_sec))),
          lead_loiter_ns_(toNs(params.lead_loiter_sec)),
          lead_fall_ns_(toNs(params.lead_fall_sec)),
          lead_transit_depart_ns_(toNs(std::max(0.0f, params.lead_transit_depart_sec))),
          transit_back_max_ns_(toNs(std::max(0.0f, params.transit_back_max_sec))),
          fall_descent_min_(params.fall_descent_min),
          fall_z_consistency_(params.fall_z_consistency),
          // 음수 = 0(끔), hits 는 1 이상 (갓 생성 트랙 hits=1)
          scene_max_objects_(std::max(0, params.scene_max_objects)),
          scene_min_hits_(std::max(1, params.scene_min_hits)),
          min_seen_ns_(toNs(std::max(0.0f, params.min_seen_sec))),
          screen_suppress_(params.screen_suppress),
          screen_enter_ns_(toNs(std::max(0.0f, params.screen_enter_sec))),
          screen_release_ns_(toNs(std::max(0.0f, params.screen_release_sec))),
          screen_area_ratio_(std::max(0.0f, params.screen_area_ratio)),
          group_nms_classes_(std::move(params.group_nms_classes)),
          group_nms_iou_(params.group_nms_iou),
          reid_(reid),
          gallery_(gallery),
          reid_policy_(std::move(params.reid)),
          // 음수 간격은 uint64 변환이 정의되지 않으므로 0 으로 막는다
          reid_interval_ns_(toNs(std::max(0.0f, reid_policy_.sample_interval_sec))),
          reid_min_track_ns_(toNs(std::max(0.0f, reid_policy_.min_track_sec))) {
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
        if (params.move_2d_far_k > 0.0f && params.move_2d_far_k < 1.0f)
            spdlog::warn("graph: move_2d_far_k({}) is between 0 and 1 -> 1 (0 = off, otherwise >= 1)",
                         params.move_2d_far_k);
        if (loiter_leave_ns_ == 0)
            spdlog::info("graph: loiter_leave_sec=0 — settled segments end on the first "
                         "out-of-radius frame (no hysteresis)");
        spdlog::info("graph: episode merge window={:.1f}s (F2, 0=off), movement requires 2D={} (F1), "
                     "2D move beyond {:.1f}x radius moves even if 3D stays (0=off)",
                     loiter_merge_ns_ / 1e9, move_require_2d_, move_2d_far_k_);
        if (radius_box_k_ > 0.0f) {
            spdlog::info("graph: box-relative 2D radius k={} -> R=clamp(k*h, {:.0f}px, {:.0f}px), h = segment median box "
                         "height, scope={}",
                         radius_box_k_, loiter_radius_px_, std::max(loiter_radius_px_, radius_max_px_),
                         radius_box_f1_only_ ? "f1 (F1 / 2D fallback only; F2 2R and Transit 2D keep the fixed radius)"
                                             : "all (F1 / 2D fallback, F2 2R, Transit 2D >= 2R)");
            if (radius_max_px_ <= loiter_radius_px_)
                spdlog::warn("graph: radius_max({}px) <= loiter radius({}px) -> box-relative radius has no effect",
                             radius_max_px_, loiter_radius_px_);
        }
        {
            const auto& pp = place_cache_.params();
            std::string cls;
            for (const auto& kv : pp.classes)
                cls += (cls.empty() ? "" : ",") + std::to_string(kv.first) + (kv.second == 2 ? "f" : kv.second == 1 ? "o" : "");
            spdlog::info("graph place: enabled={} classes=[{}] (f=front only, o=on only) tau_front={} tau_behind={} "
                         "min_conf={} persist={}s majority={}s/{}",
                         pp.enabled, cls, pp.tau_front, pp.tau_behind, pp.min_conf, pp.persist_sec, pp.majority_sec,
                         pp.majority_ratio);
            std::string pon;
            for (const int c : pp.person_on_classes)
                if (pp.classes.count(c) && (pp.classes.at(c) & 1)) pon += (pon.empty() ? "" : ",") + std::to_string(c);
            spdlog::info("graph place: person ON only on [{}] (pets: any ON-allowed class)", pon);
            // 설정 sanity — 동작은 시키되 드러낸다
            if (pp.tau_front >= pp.tau_behind)
                spdlog::warn("graph place: tau_front({}) >= tau_behind({}) -> IN_FRONT and behind overlap", pp.tau_front,
                             pp.tau_behind);
            if (pp.tau_front > 1.0f)
                spdlog::warn("graph place: tau_front({}) > 1 -> a subject farther than the furniture counts as IN_FRONT",
                             pp.tau_front);
            if (pp.seat_zr_min < pp.tau_front)
                spdlog::warn("graph place: seat_zr_min({}) < tau_front({}) -> seated ON overlaps clearly-nearer IN_FRONT",
                             pp.seat_zr_min, pp.tau_front);
            if (pp.front_floor_zr_max > pp.seat_zr_min)
                spdlog::warn("graph place: front_floor_zr_max({}) > seat_zr_min({}) -> the feet-below band is judged ON "
                             "before IN_FRONT", pp.front_floor_zr_max, pp.seat_zr_min);
            if (pp.pet_top_zr_max > pp.tau_behind)
                spdlog::warn("graph place: pet_top_zr_max({}) > tau_behind({}) -> no effect above tau_behind",
                             pp.pet_top_zr_max, pp.tau_behind);
            if (pp.tau_behind < pp.seat_zr_min)
                spdlog::warn("graph place: tau_behind({}) < seat_zr_min({}) -> the seat buffer can never be ON",
                             pp.tau_behind, pp.seat_zr_min);
            if (pp.front_floor_zr_max <= pp.tau_front)
                spdlog::warn("graph place: front_floor_zr_max({}) <= tau_front({}) -> the feet-below IN_FRONT clause has "
                             "no effect", pp.front_floor_zr_max, pp.tau_front);
            if (pp.unseen_release_sec < params.tracker.max_missed_sec)
                spdlog::warn("graph place: unseen_release_sec({}) < tracker max_missed_sec({}) -> furniture is released "
                             "while its track is still alive (re-confirmed when seen again)",
                             pp.unseen_release_sec, params.tracker.max_missed_sec);
        }
        if (fall_aspect_fallen_ >= fall_aspect_standing_)
            spdlog::warn("graph: fall_aspect_fallen({}) >= fall_aspect_standing({}) "
                         "— standing/fallen bands overlap",
                         fall_aspect_fallen_, fall_aspect_standing_);
        if (scene_max_objects_ == 0)
            spdlog::info("graph: scene_max_objects=0 — events carry no companions (present)");
        else
            spdlog::info("graph: scene present ON (max={}, min_hits={})",
                         scene_max_objects_, scene_min_hits_);
        if (occlusion_cover_min_ > 0.0f) {
            spdlog::info("graph: occlusion carry-over ON — a person track lost with an open Loitering episode while "
                         ">= {:.2f} of its last box was covered by another person holds the ENDED for the merge window "
                         "({:.1f}s); a new person track settling at the episode's place continues it if the occluder is "
                         "accounted for (seen after the new track appeared, or left by the left/right edge) or the new "
                         "track is re-identified as the episode's profile",
                         occlusion_cover_min_, loiter_merge_ns_ / 1e9);
            // 설정 sanity — 동작은 시키되 드러낸다 (Params::occlusion_cover_min 의 알려진 한계)
            if (params.tracker.max_missed_sec >= params.loiter_merge_sec)
                spdlog::warn("graph: TRACKER_MAX_MISSED_SEC({}) >= GRAPH_LOITER_MERGE_SEC({}) -> occlusion carry-over never "
                             "holds: the merge window is over when the lost track is removed",
                             params.tracker.max_missed_sec, params.loiter_merge_sec);
            else if (params.tracker.max_missed_sec >= params.loiter_dwell_sec)
                spdlog::warn("graph: TRACKER_MAX_MISSED_SEC({}) >= GRAPH_LOITER_DWELL_SEC({}) -> occlusion carry-over can "
                             "miss: the new track may send its own STARTED before the lost track is removed",
                             params.tracker.max_missed_sec, params.loiter_dwell_sec);
        }
        else
            spdlog::info("graph: occlusion carry-over OFF ({}) — a lost track's Loitering episode ends at the loss",
                         params.occlusion_cover_min > 0.0f ? "loiter_merge_sec=0" : "occlusion_cover_min=0");
        if (min_seen_ns_ > 0)
            spdlog::info("graph: briefly seen tracks excluded from companions and from Loitering/Transit subjects "
                         "(observed < {:.2f}s and unresolved; Fall exempt)", min_seen_ns_ / 1e9);
        else
            spdlog::info("graph: min_seen_sec=0 — no observed-time condition on companions or subjects");
        if (screen_suppress_) {
            const auto& pp = place_cache_.params();
            const std::string size_rule =
                screen_area_ratio_ > 0.0f ? fmt::format("smaller than {:.2f} of it", screen_area_ratio_)
                                          : std::string("any size, close-ups included");
            spdlog::info("graph: screen suppress ON (default; GRAPH_SCREEN_SUPPRESS=0 = frozen behaviour) — a subject "
                         "judged on a screen (box >= {:.2f} inside a tv box, {}) in >= {} consecutive observed frames "
                         "spanning >= {:.1f}s gets no Loitering STARTED / Transit Settled (held) / Transit ExitedFrame / "
                         "Re-ID (no UnknownDetected) and is left out of companions, until not on a screen for {:.1f}s "
                         "observed within the last {:.1f}s observed; Fall is still sent, an open Loitering episode still "
                         "ends, place relations are unchanged",
                         pp.screen_contained, size_rule, kScreenEnterMinFrames, screen_enter_ns_ / 1e9,
                         screen_release_ns_ / 1e9, 2 * screen_release_ns_ / 1e9);
            // 화면 판정은 가구 위치 판정의 일부다 — 그것이 없으면 아무 트랙도 화면 속이 되지 않는다(동작은 시키되 드러낸다)
            bool screen_class = false;
            for (const int c : pp.screen_classes) screen_class = screen_class || pp.classes.count(c) > 0;
            if (!pp.enabled || !screen_class)
                spdlog::warn("graph: screen suppress has no effect: {}", !pp.enabled ? "PLACE_ENABLED=0"
                                                                                    : "no screen class (tv) in PLACE_CLASSES");
        }
        spdlog::info("graph: tracker class gate {} ({} group(s)), group NMS {} ({} classes, iou={})",
                     tracker_.classGateEnabled() ? "ON" : "OFF", params.tracker.class_groups.size(),
                     group_nms_classes_.empty() ? "OFF" : "ON", group_nms_classes_.size(), group_nms_iou_);

        if (reid_) {
            auto& rp = reid_policy_;
            rp.samples = std::max(1, rp.samples);
            rp.max_per_frame = std::max(0, rp.max_per_frame);
            if (rp.max_per_frame == 0)
                spdlog::warn("graph: reid max_per_frame=0 — Re-ID never runs");
            rp.match_top_k = std::max(1, rp.match_top_k);
            rp.observe_margin = std::max(0.0f, rp.observe_margin);
            rp.overlap_covisible_sec = std::max(0.0f, rp.overlap_covisible_sec);
            spdlog::info("graph: reid ON (classes={}, min_hits={}, min_track={}s, min_box={}x{}, "
                         "skip_border={}, samples={}, interval={}s, max_per_frame={})",
                         rp.classes.size(), rp.min_hits, static_cast<double>(reid_min_track_ns_) / 1e9,
                         rp.min_box_w, rp.min_box_h, rp.skip_border, rp.samples,
                         static_cast<double>(reid_interval_ns_) / 1e9, rp.max_per_frame);
            // IoA 는 1 을 넘지 못한다 → 1 이상은 절대 막지 않으므로 ON 으로 적지 않는다
            if (rp.overlap_ioa > 0.0f && rp.overlap_ioa < 1.0f)
                spdlog::info("graph: reid overlap gate ON (skip a sample when IoA > {}, missed tracks only if co-visible >= {}s)",
                             rp.overlap_ioa, rp.overlap_covisible_sec);
            else if (rp.overlap_ioa >= 1.0f)
                spdlog::warn("graph: reid overlap gate OFF (>= 1 never gates): overlap_ioa={}", rp.overlap_ioa);
            else
                spdlog::info("graph: reid overlap gate OFF (REID_OVERLAP_IOA=0)");
            if (gallery_) {
                spdlog::info("graph: gallery ON (match_thresh={}, top_k={}, observe_margin={} -> prototype update at >= {}, "
                             "profiles={})",
                             rp.match_thresh, rp.match_top_k, rp.observe_margin,
                             rp.match_thresh + rp.observe_margin, gallery_->size());
                // cosine 은 1 을 넘지 못하고, 정확히 1.0 도 사실상 나오지 않는다(예: 0.95 + 0.05) → 1 이상이면 경고
                if (rp.match_thresh + rp.observe_margin >= 1.0f)
                    spdlog::warn("graph: match_thresh({}) + observe_margin({}) > 1 — prototype is never updated",
                                 rp.match_thresh, rp.observe_margin);
            }
            else
                spdlog::info("graph: gallery OFF — embeddings collected, identity not resolved");
        } else {
            spdlog::info("graph: reid OFF (no extractor)");
        }
    }

    std::vector<Event> SpatioTemporalGraph::update(
        std::vector<inference::Detection>& dets, std::uint64_t ts_ns,
        const cv::Mat& frame, const IDepthQuery* depth) {
        if (!group_nms_classes_.empty()) mergeGroupDuplicates(dets);   // 한 동물 = 박스 하나
        tracker_.update(dets, ts_ns); // trackId 부여(in-place)
        // 가구 캐시: tracker 가 유지하는 대상 클래스 트랙 (이번 프레임 관측분만 반영)
        place_cache_.update(tracker_.tracks(), ts_ns);
        depth_query_ = depth;   // 이번 update 동안만 (judgeSubject 가 씀)
        struct Reset { const IDepthQuery*& q; ~Reset() { q = nullptr; } } reset{depth_query_};

        // 이벤트 판별 전에 정체성 갱신 → 같은 프레임의 이상 이벤트에 profile 이 실린다.
        // UnknownDetected 가 먼저 out 에 들어가므로 서버는 프로필을 이벤트보다 먼저 받는다.
        std::vector<Event> events;
        // 대기 중 UnknownDetected 먼저(더 이른 해석) → 이번 프레임의 새 해석 → 이상 이벤트
        if (!pending_unknown_.empty()) updatePendingUnknowns(frame, ts_ns, events);
        if (reid_ && !frame.empty()) resolveIdentities(frame, ts_ns, events);
        checkAnomalies(ts_ns, events);
        return events;
    }

    void SpatioTemporalGraph::mergeGroupDuplicates(std::vector<inference::Detection>& dets) {
        // 그룹 안의 검출만 confidence 내림차순(같으면 원래 순서 — 결정적)으로 greedy NMS. 클래스는 보지 않는다.
        std::vector<std::size_t> idx;
        for (std::size_t i = 0; i < dets.size(); ++i)
            if (group_nms_classes_.count(dets[i].class_id)) idx.push_back(i);
        if (idx.size() < 2) return;
        std::stable_sort(idx.begin(), idx.end(), [&](std::size_t a, std::size_t b) {
            return dets[a].confidence > dets[b].confidence;
        });
        std::vector<bool> drop(dets.size(), false);
        for (std::size_t i = 0; i < idx.size(); ++i) {
            if (drop[idx[i]]) continue;
            for (std::size_t j = i + 1; j < idx.size(); ++j)
                if (!drop[idx[j]] && rectIou(dets[idx[i]].box, dets[idx[j]].box) >= group_nms_iou_)
                    drop[idx[j]] = true;   // 남는 쪽 = 더 높은 confidence 의 box·class·depth
        }
        std::size_t w = 0;
        for (std::size_t r = 0; r < dets.size(); ++r) {
            if (drop[r]) { ++group_nms_dropped_; continue; }
            if (w != r) dets[w] = std::move(dets[r]);
            ++w;
        }
        dets.resize(w);
    }

    std::vector<Event> SpatioTemporalGraph::endObservation() {
        std::vector<Event> out;
        // 얼굴 사진 대기: 더 기다릴 수 없다(입력 단절·종료) → 그때까지의 최고 사진으로 (사용자 결정: 종료 시에도 보냄)
        for (auto& kv : pending_unknown_) out.push_back(releasePending(std::move(kv.second), &FaceStats::sent_cut));
        pending_unknown_.clear();
        // A 보류 Ended: 트랙은 관측 단절 전에 이미 소멸했다 → observation_cut 아님(F2 보류와 같음). 더 기다릴 수 없어 지금 낸다.
        for (auto& h : occluded_) {
            refreshCompanionIdentity(h.pend.ended);
            out.push_back(std::move(h.pend.ended));
            ++settle_stats_.occlusion_cut;
        }
        occluded_.clear();
        fresh_unknown_.clear();
        for (auto& kv : state_) {
            SettleState& ss = kv.second.settle;
            // F2 보류 Ended: 떠남은 실제로 확정됐던 것 → observation_cut 아님. 재정착을 더 기다릴 수 없어 지금 낸다.
            if (ss.pending) {
                refreshCompanionIdentity(ss.pending->ended);
                out.push_back(std::move(ss.pending->ended));
                ss.pending.reset();
                ++settle_stats_.ended_lost;
            }
            if (!ss.seg || !isSettleClass(ss.class_id)) continue;
            // makeLoiterEnd 는 Started 를 낸 구간(loiter_fired)만 닫는다 → 짝 없는 Ended 없음
            if (auto e = makeLoiterEnd(kv.first, ss.class_id, ss.last_box, *ss.seg, ss.last_seen_ns)) {
                std::get<LoiteringData>(e->payload).observation_cut = true;
                e->profile_id = ss.profile_id;
                e->profile_known = ss.profile_known;
                e->present = companions(ss.last_scene, kv.first);  // 마지막 관측 시점 (프레임 없음)
                out.push_back(std::move(*e));
            }
        }
        // 시간순(마지막 관측) — unordered_map 순회 순서를 서버에 흘리지 않는다
        std::sort(out.begin(), out.end(),
                  [](const Event& a, const Event& b) {
                          // 같은 시각이면 track_id 로 — unordered_map 순회 순서를 서버에 흘리지 않는다
                          return a.timestamp_ns != b.timestamp_ns ? a.timestamp_ns < b.timestamp_ns
                                                                  : a.track_id < b.track_id;
                      });
        state_.clear();
        tracker_.clear();
        place_cache_.clear();
        return out;
    }

    bool SpatioTemporalGraph::atBorder(const cv::Rect& b) const {
        return b.x <= exit_margin_px_ || b.y <= exit_margin_px_ ||
               b.x + b.width >= frame_width_ - exit_margin_px_ ||
               b.y + b.height >= frame_height_ - exit_margin_px_;
    }

    bool SpatioTemporalGraph::atExitEdge(const cv::Rect& b) const {
        if (!exit_edges_lr_) return atBorder(b);
        return b.x <= exit_margin_px_ || b.x + b.width >= frame_width_ - exit_margin_px_;
    }

    std::pair<float, int> SpatioTemporalGraph::maxOverlap(const Track& t) const {
        const double area = static_cast<double>(t.box.area());
        if (area <= 0.0) return {0.0f, -1};
        const auto covisible_ns = toNs(reid_policy_.overlap_covisible_sec);
        float best = 0.0f;
        int who = -1;
        for (const auto& kv : tracker_.tracks()) {
            const Track& o = kv.second;
            if (o.track_id == t.track_id || !isSettleClass(o.class_id)) continue;   // 사람·동물만 (가구 제외)
            if (o.hits < scene_min_hits_) continue;   // 1~2 프레임 오검출 깜빡임은 막지 않는다 (present 와 같은 기준)
            if (o.missed_frames > 0) {
                // 얼린 박스: 후보와 함께 보였던 트랙만. 직전 조각(후보가 생기기 전에 사라짐)은 수명이 안 겹친다.
                const std::uint64_t lo = std::max(t.first_seen_ns, o.first_seen_ns);
                const std::uint64_t hi = std::min(t.last_seen_ns, o.last_seen_ns);
                if (hi <= lo || hi - lo < covisible_ns) continue;
            }
            const float ioa = static_cast<float>((t.box & o.box).area() / area);
            if (ioa > best) {
                best = ioa;
                who = o.track_id;
            }
        }
        return {best, who};
    }

    void SpatioTemporalGraph::resolveIdentities(const cv::Mat& frame, std::uint64_t ts_ns,
                                                std::vector<Event>& out) {
        const ReIdPolicy& rp = reid_policy_;
        if (rp.max_per_frame <= 0) return;

        // ---- 1) 후보 선별 (정책 게이트) ----
        struct Cand {
            int id;
            int samples;
            int area;
            cv::Rect box;
        };
        std::vector<Cand> cands;
        struct Gated {
            int id;
            int other;
            float ioa;
        };
        std::vector<Gated> gated;
        std::vector<int> screen_skipped;   // 화면 속 주체 (Params::screen_suppress — 끄면 늘 비어 있음)
        for (const auto& kv : tracker_.tracks()) {
            const Track& t = kv.second;
            if (rp.classes.count(t.class_id) == 0) continue;
            // 관측 게이트: 미매칭 트랙의 box 는 과거 값 → 지금 프레임에서 crop 하면
            // 엉뚱한 배경/다른 사람이 잡힌다 (ghost loitering 과 같은 이유).
            if (t.missed_frames > 0) continue;
            if (t.hits < rp.min_hits) continue;
            // warm-up: 나이(ts − first_seen)가 아니라 관측 누적 시간 — 깜빡이는 정적 오검출은 미관측 구간이 나이에만 쌓인다
            if (t.seen_ns < reid_min_track_ns_) continue;
            if (t.reid_samples >= rp.samples) continue;  // 완료
            if (t.reid_last_try_ns != 0 &&
                elapsed(ts_ns, t.reid_last_try_ns) < reid_interval_ns_) continue;
            if (t.box.width < rp.min_box_w || t.box.height < rp.min_box_h) continue;
            if (rp.skip_border && atBorder(t.box)) continue;
            // 화면 속 주체: 표본을 모으지 않는다 → 해석·UnknownDetected·얼굴 채점이 없다. 상태는 직전 관측 프레임의 값
            // (화면 판정은 이 뒤 checkAnomalies 에서). 겹침 게이트처럼 시도 시각을 찍어 재시도 간격마다 한 번만 센다.
            if (screen_suppress_ && screenHeld(t.track_id)) {
                screen_skipped.push_back(t.track_id);
                continue;
            }
            if (rp.overlap_ioa > 0.0f && rp.overlap_ioa < 1.0f) {   // 1 이상은 절대 막지 않는다(IoA ≤ 1) → 계산 생략
                const auto [ioa, other] = maxOverlap(t);
                if (ioa > rp.overlap_ioa) {
                    gated.push_back({t.track_id, other, ioa});
                    continue;
                }
            }
            cands.push_back({t.track_id, t.reid_samples, t.box.area(), t.box});
        }
        // 겹침으로 건너뛴 트랙: 시도 시각을 찍어 재시도 간격을 지킨다(로그·계수도 간격마다 1번). 루프 밖 = 순회 중 수정 없음.
        // 의도된 대가: 겹침이 풀린 직후에도 다음 시도는 최대 sample_interval 만큼 늦어진다.
        for (const Gated& gt : gated) {
            tracker_.markReIdAttempt(gt.id, ts_ns);
            ++reid_stats_.overlap_skipped;
            spdlog::debug("graph: reid trk={} sample skipped - overlaps trk={} (IoA {:.2f} > {})", gt.id, gt.other,
                          gt.ioa, rp.overlap_ioa);
        }
        for (const int sid : screen_skipped) {
            tracker_.markReIdAttempt(sid, ts_ns);
            ++screen_stats_.reid_skipped;
        }
        if (cands.empty()) return;

        // ---- 2) 예산 배분: 샘플 적은 트랙 우선 → 큰 박스(품질) → id (결정적) ----
        // 새로 등장한 사람이 첫 샘플을 빨리 얻게 하고, 같은 조건이면 선명한 쪽부터.
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            if (a.samples != b.samples) return a.samples < b.samples;
            if (a.area != b.area) return a.area > b.area;
            return a.id < b.id;
        });
        const std::size_t n = std::min(cands.size(), static_cast<std::size_t>(rp.max_per_frame));

        // ---- 3) 동기 추출 + 누적 ----
        int in_frame = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const Cand& c = cands[i];
            tracker_.markReIdAttempt(c.id, ts_ns);  // 성공/실패 무관 → 실패 재시도도 간격 준수

            std::optional<inference::ReIdEmbedding> emb;
            const auto t0 = std::chrono::steady_clock::now();
            try {
                emb = reid_->extract(frame, c.box);
            } catch (const std::exception& e) {
                // CUDA/엔진 오류: 매 프레임 반복 예외를 막기 위해 Re-ID 를 끈다.
                spdlog::error("graph: reid extract threw ({}) -> Re-ID disabled", e.what());
                reid_ = nullptr;
                reid_stats_.disabled_by_error = true;
                return;
            }
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0).count();
            ++in_frame;
            ++reid_stats_.calls;
            reid_stats_.total_ms += ms;
            reid_stats_.max_ms = std::max(reid_stats_.max_ms, ms);

            if (!emb || !emb->valid()) {
                ++reid_stats_.failed;
                spdlog::debug("graph: reid trk={} extract failed ({:.2f}ms)", c.id, ms);
                continue;
            }

            // 새 샘플과 기존 평균의 일치도 — R4 매칭 임계를 정할 "같은 사람" 분포.
            const Track& before = tracker_.tracks().at(c.id);
            float cos_prev = -2.0f;  // -2 = 첫 샘플
            if (!before.reid_embedding.empty() &&
                before.reid_embedding.size() == emb->values.size()) {
                double dot = 0.0;
                for (std::size_t k = 0; k < emb->values.size(); ++k)
                    dot += static_cast<double>(emb->values[k]) * before.reid_embedding[k];
                cos_prev = static_cast<float>(dot);
            }
            if (!tracker_.attachEmbedding(c.id, emb->values)) {
                ++reid_stats_.failed;
                continue;
            }
            ++reid_stats_.ok;

            const Track& after = tracker_.tracks().at(c.id);
            spdlog::debug("graph: reid trk={} sample {}/{} norm={:.2f} cos_prev={:.3f} {:.2f}ms",
                          c.id, after.reid_samples, rp.samples, emb->raw_norm, cos_prev, ms);
            if (after.reid_samples == rp.samples) {
                ++reid_stats_.completed;
                spdlog::info("graph: reid trk={} embedding ready ({} samples)",
                             c.id, after.reid_samples);
                if (gallery_) resolveProfile(c.id, frame, ts_ns, out);
            }
        }
        reid_stats_.max_in_frame = std::max(reid_stats_.max_in_frame, in_frame);
    }

    void SpatioTemporalGraph::resolveProfile(int track_id, const cv::Mat& frame,
                                             std::uint64_t ts_ns, std::vector<Event>& out) {
        const Track& t = tracker_.tracks().at(track_id);
        const ReIdPolicy& rp = reid_policy_;

        // ---- 1) 상호 배제: 지금 화면에 동시에 보이는 다른 트랙이 쓰는 프로필은 후보 아님 ----
        // 같은 순간 두 곳에 있는 사람은 같은 사람일 수 없다. "동시에 보임" = 이번 프레임
        // 관측(missed_frames == 0). 끊겨서 사라진 이전 트랙(missed > 0)은 배제하지 않는다
        // → 파편화된 같은 사람은 다시 같은 프로필로 묶인다.
        std::set<std::string> in_use;
        for (const auto& kv : tracker_.tracks()) {
            const Track& o = kv.second;
            if (o.track_id != track_id && o.missed_frames == 0 && !o.profile_id.empty())
                in_use.insert(o.profile_id);
        }

        // ---- 2) 검색: 임계 이상 + 미점유 중 최고 점수 ----
        const auto ranked = gallery_->rank(t.reid_embedding,
                                           static_cast<std::size_t>(rp.match_top_k));
        const ProfileMatch* pick = nullptr;
        for (const auto& m : ranked) {
            if (m.score < rp.match_thresh) break;  // 내림차순 → 이후는 전부 미달
            if (in_use.count(m.profile_id)) {
                spdlog::debug("graph: reid trk={} skip {} ({:.3f}) — in use by a visible track",
                              track_id, m.profile_id, m.score);
                continue;
            }
            pick = &m;
            break;
        }

        // ---- 3a) 매칭: 트랙 해석 + (여유 있는 점수일 때만) 프로필 대표값에 반영 ----
        if (pick) {
            // 경계 매칭은 해석만 하고 대표 벡터는 그대로 — 틀린 매칭 한 번이 프로필을 다른 사람 쪽으로 옮기지 않게.
            const float observe_min = rp.match_thresh + rp.observe_margin;
            const bool update = pick->score >= observe_min;
            if (update) gallery_->observe(pick->profile_id, t.reid_embedding, ts_ns);
            else {
                // 대표 벡터는 그대로, last_seen 만 갱신 — 안 하면 경계 점수(0.80–0.85)로만 맞는 사람이 Top-N 축출
                // (last_seen 이 가장 오래된 Unknown 부터)에서 먼저 빠져 UnknownDetected 가 다시 난다.
                gallery_->touch(pick->profile_id, ts_ns);
                ++reid_stats_.observe_skipped;
            }
            tracker_.markResolved(track_id,
                                  pick->known ? TrackState::ResolvedKnown : TrackState::ResolvedUnknown,
                                  pick->profile_id);
            ++(pick->known ? reid_stats_.matched_known : reid_stats_.matched_unknown);
            spdlog::info("graph: reid trk={} -> {} ({}, score={:.3f}){}", track_id,
                         pick->profile_id, pick->known ? "known" : "seen-before", pick->score,
                         update ? std::string() : fmt::format(" prototype kept (< {:.3f})", observe_min));
            return;
        }

        // ---- 3b) 미매칭: 새 Unknown 프로필 + UnknownDetected 이벤트 ----
        const std::string pid = gallery_->addUnknown(t.reid_embedding, ts_ns);
        if (pid.empty()) {
            // 원인(차원 불일치·id 생성 실패 등)은 갤러리가 자기 로그로 남긴다
            spdlog::warn("graph: reid trk={} gallery did not add an unknown profile (see gallery log)", track_id);
            return;
        }
        tracker_.markResolved(track_id, TrackState::ResolvedUnknown, pid);
        ++reid_stats_.new_unknown;
        fresh_unknown_[track_id] = pid;   // 이 트랙을 위해 만든 프로필 — 가림 이어받기의 Re-ID 증거가 아니다

        UnknownData d;
        d.profile_id = pid;
        d.embedding = t.reid_embedding;
        // 스냅샷: 해석 시점 박스 crop. clone 으로 프레임 버퍼와 수명 분리 (큐에서 오래 살 수 있음).
        const cv::Rect roi = t.box & cv::Rect(0, 0, frame.cols, frame.rows);
        if (roi.area() > 0) d.snapshot = frame(roi).clone();
        if (!ranked.empty()) {
            d.best_score = ranked.front().score;
            d.best_profile_id = ranked.front().profile_id;
        }
        spdlog::info("graph: reid trk={} -> NEW {} (best={} {:.3f}, gallery={})", track_id, pid,
                     d.best_profile_id.empty() ? std::string("-") : d.best_profile_id,
                     d.best_score, gallery_->size());

        Event e = Event::unknown(track_id, t.class_id, t.box, ts_ns, std::move(d));
        e.profile_id = pid;
        e.profile_known = false;
        if (face_) {
            const auto sc = faceScore(frame, t.box);   // 예외면 face_ 가 꺼지고 nullopt
            if (face_ && sc && *sc >= face_policy_.good) {
                ++face_stats_.immediate;
                spdlog::info("graph: face trk={} {} score {:.2f} at resolution -> UnknownDetected now", track_id, pid, *sc);
            } else if (face_ && pending_unknown_.size() < face_policy_.max_pending) {
                PendingUnknown p;
                p.event = std::move(e);
                p.best = sc ? *sc : -1.0f;
                p.best_frame = frame.clone();
                p.started_ns = p.best_ns = ts_ns;
                p.current_id = pid;
                spdlog::info("graph: face trk={} {} score {} -> waiting up to {:.0f}s for a better face photo", track_id,
                             pid, sc ? fmt::format("{:.2f}", *sc) : std::string("none"), face_policy_.wait_sec);
                pending_unknown_[track_id] = std::move(p);
                return;
            } else if (face_) {
                ++face_stats_.sent_overflow;
                spdlog::warn("graph: face trk={} {} -> {} photo(s) already waiting, sending now", track_id, pid,
                             pending_unknown_.size());
            }
        }
        out.push_back(std::move(e));
    }

    namespace {
        // 장면 스냅샷(공유·불변)에서 id 를 바꾼 새 사본. 바뀐 게 없으면 그대로 둔다.
        void rewriteScene(std::shared_ptr<const std::vector<SceneObject>>& scene, const std::string& from,
                          const std::string& to, bool known) {
            if (!scene) return;
            bool hit = false;
            for (const auto& o : *scene) hit = hit || o.profile_id == from;
            if (!hit) return;
            auto copy = std::make_shared<std::vector<SceneObject>>(*scene);
            for (auto& o : *copy)
                if (o.profile_id == from) {
                    o.profile_id = to;
                    o.profile_known = !to.empty() && known;
                }
            scene = std::move(copy);
        }
        void rewriteId(std::string& id, bool& known, const std::string& from, const std::string& to, bool to_known) {
            if (id != from) return;
            id = to;
            known = !to.empty() && to_known;
        }
    }

    int SpatioTemporalGraph::remapProfile(const std::string& old_id, const std::string& new_id, bool known) {
        if (old_id.empty() || new_id.empty() || old_id == new_id) return 0;
        int n = 0;
        for (const auto& kv : tracker_.tracks())
            if (kv.second.profile_id == old_id) {
                tracker_.markResolved(kv.first, known ? TrackState::ResolvedKnown : TrackState::ResolvedUnknown, new_id);
                ++n;
            }
        for (auto& kv : state_) {
            SettleState& ss = kv.second.settle;
            rewriteId(ss.profile_id, ss.profile_known, old_id, new_id, known);
            rewriteId(ss.inside_profile_id, ss.inside_profile_known, old_id, new_id, known);
            if (ss.pending) {
                rewriteId(ss.pending->ended.profile_id, ss.pending->ended.profile_known, old_id, new_id, known);
                for (auto& o : ss.pending->ended.present)
                    rewriteId(o.profile_id, o.profile_known, old_id, new_id, known);
            }
            rewriteScene(ss.last_scene, old_id, new_id, known);
            rewriteScene(ss.inside_scene, old_id, new_id, known);
        }
        for (auto& h : occluded_) {   // A 보류 Ended 도 F2 보류와 같게. 가린 트랙의 정체성(Re-ID 증거 비교용)도 따라간다
            rewriteId(h.pend.ended.profile_id, h.pend.ended.profile_known, old_id, new_id, known);
            for (auto& o : h.pend.ended.present) rewriteId(o.profile_id, o.profile_known, old_id, new_id, known);
            for (auto& o : h.occluders)
                if (o.profile_id == old_id) o.profile_id = new_id;
        }
        for (auto& kv : pending_unknown_)
            if (kv.second.current_id == old_id) kv.second.current_id = new_id;   // 이벤트의 로컬 id 는 그대로
        spdlog::info("graph: profile {} -> {} ({}), {} live track(s) renamed", old_id, new_id, known ? "known" : "unknown", n);
        return n;
    }

    int SpatioTemporalGraph::forgetProfile(const std::string& id) {
        if (id.empty()) return 0;
        int n = 0;
        std::vector<int> hit;
        for (const auto& kv : tracker_.tracks())
            if (kv.second.profile_id == id) hit.push_back(kv.first);
        for (const int tid : hit) n += tracker_.resetIdentity(tid) ? 1 : 0;
        for (auto& kv : state_) {
            SettleState& ss = kv.second.settle;
            rewriteId(ss.profile_id, ss.profile_known, id, std::string(), false);
            rewriteId(ss.inside_profile_id, ss.inside_profile_known, id, std::string(), false);
            if (ss.pending) {
                rewriteId(ss.pending->ended.profile_id, ss.pending->ended.profile_known, id, std::string(), false);
                for (auto& o : ss.pending->ended.present) rewriteId(o.profile_id, o.profile_known, id, std::string(), false);
            }
            rewriteScene(ss.last_scene, id, std::string(), false);
            rewriteScene(ss.inside_scene, id, std::string(), false);
        }
        for (auto& h : occluded_) {
            rewriteId(h.pend.ended.profile_id, h.pend.ended.profile_known, id, std::string(), false);
            for (auto& o : h.pend.ended.present) rewriteId(o.profile_id, o.profile_known, id, std::string(), false);
            for (auto& o : h.occluders)
                if (o.profile_id == id) o.profile_id.clear();
        }
        std::size_t dropped = 0;
        for (auto it = pending_unknown_.begin(); it != pending_unknown_.end();) {
            if (it->second.current_id == id) {    // remap 뒤의 등록 id 로 지워져도 같은 사람
                it = pending_unknown_.erase(it);   // 지운 사람의 사진·임베딩은 보내지 않는다
                ++dropped;
            } else {
                ++it;
            }
        }
        spdlog::info("graph: profile {} removed -> {} live track(s) will be re-identified, {} waiting photo(s) dropped", id,
                     n, dropped);
        return n;
    }

    void SpatioTemporalGraph::setFaceScorer(IFaceScorer* scorer) { setFaceScorer(scorer, FacePhotoPolicy{}); }

    void SpatioTemporalGraph::setFaceScorer(IFaceScorer* scorer, FacePhotoPolicy policy) {
        face_ = scorer;
        policy.every_n = std::max(1, policy.every_n);
        policy.wait_sec = std::max(0.0f, policy.wait_sec);
        policy.max_pending = std::max<std::size_t>(1, policy.max_pending);
        policy.max_scores_per_frame = std::max(1, policy.max_scores_per_frame);
        face_policy_ = policy;
        if (face_)
            spdlog::info("graph: face photo ON (send at score >= {:.2f}, else best within {:.0f}s, score every {} frame(s), "
                         "max {} waiting)", policy.good, policy.wait_sec, policy.every_n, policy.max_pending);
        else
            spdlog::info("graph: face photo OFF -> UnknownDetected uses the body crop at resolution");
    }

    std::optional<float> SpatioTemporalGraph::faceScore(const cv::Mat& frame, const cv::Rect& box) {
        if (!face_ || frame.empty()) return std::nullopt;
        const auto t0 = std::chrono::steady_clock::now();
        std::optional<float> sc;
        try {
            sc = face_->score(frame, box);
        } catch (const std::exception& ex) {
            spdlog::error("graph: face scorer failed ({}) -> face photo OFF, waiting photos are sent now", ex.what());
            face_ = nullptr;
            face_stats_.disabled_by_error = true;
            return std::nullopt;
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        ++face_stats_.scored;
        face_stats_.total_ms += ms;
        face_stats_.max_ms = std::max(face_stats_.max_ms, ms);
        if (sc) ++face_stats_.faces;
        return sc;
    }

    void SpatioTemporalGraph::updatePendingUnknowns(const cv::Mat& frame, std::uint64_t ts_ns, std::vector<Event>& out) {
        const auto wait_ns = static_cast<std::uint64_t>(static_cast<double>(face_policy_.wait_sec) * 1e9);
        const auto& tracks = tracker_.tracks();
        ++face_frame_;
        int scored_now = 0;
        // 같은 사람이 새 트랙으로 이어졌으면(트랙 파편화 → 새 트랙이 같은 프로필로 재인식) 대기를 그 트랙으로 옮긴다.
        // 안 하면 옛 트랙 소멸로 즉시 보내져 30 s 대기가 트랙 유지 시간(2 s)으로 줄어든다(리뷰 F-3).
        std::vector<std::pair<int, int>> rekey;
        for (const auto& kv : pending_unknown_) {
            if (tracks.count(kv.first)) continue;
            for (const auto& tk : tracks) {
                if (tk.second.profile_id != kv.second.current_id || pending_unknown_.count(tk.first)) continue;
                rekey.emplace_back(kv.first, tk.first);
                break;
            }
        }
        for (const auto& rk : rekey) {
            auto node = pending_unknown_.extract(rk.first);
            spdlog::info("graph: face {} photo wait moves trk={} -> trk={} (same profile)", node.mapped().event.profile_id,
                         rk.first, rk.second);
            node.key() = rk.second;
            pending_unknown_.insert(std::move(node));
            ++face_stats_.moved;
        }
        for (auto it = pending_unknown_.begin(); it != pending_unknown_.end();) {
            PendingUnknown& p = it->second;
            const auto ti = tracks.find(it->first);
            long long FaceStats::*why = nullptr;
            if (ti == tracks.end()) {
                why = &FaceStats::sent_lost;   // 트랙 소멸 → 지금까지의 최고
            } else if (!face_) {
                why = &FaceStats::sent_cut;    // 채점기가 오류로 꺼짐 → 더 기다릴 이유 없음
            } else {
                const Track& t = ti->second;
                // 위상 = (프레임 + track_id) mod every_n → 대기 트랙들이 같은 프레임에 몰리지 않게, 그래도 넘치면 상한
                ++p.frames;
                if (!frame.empty() && t.missed_frames == 0 && scored_now < face_policy_.max_scores_per_frame &&
                    (face_frame_ + it->first) % face_policy_.every_n == 0) {
                    ++scored_now;
                    const auto sc = faceScore(frame, t.box);
                    if (spdlog::should_log(spdlog::level::debug))
                        spdlog::debug("graph: face trk={} score={} best={:.2f} box={}x{}", it->first,
                                      sc ? fmt::format("{:.3f}", *sc) : std::string("none"), p.best, t.box.width,
                                      t.box.height);
                    if (sc && *sc > p.best) {
                        const cv::Rect roi = t.box & cv::Rect(0, 0, frame.cols, frame.rows);
                        if (roi.area() > 0) {
                            cv::Mat keep = frame.clone();      // 먼저 복사(실패하면 점수도 그대로)
                            cv::Mat crop = keep(roi).clone();
                            p.best_frame = std::move(keep);
                            std::get<UnknownData>(p.event.payload).snapshot = std::move(crop);
                            p.event.box = t.box;   // 사진과 같은 프레임의 박스 (서버가 keyframe 에서 crop)
                            p.best = *sc;
                            p.best_ns = ts_ns;
                        }
                    }
                    if (sc && *sc >= face_policy_.good) why = &FaceStats::sent_good;
                }
                if (!why && !face_) why = &FaceStats::sent_cut;
                if (!why && ts_ns >= p.started_ns + wait_ns) why = &FaceStats::sent_timeout;
            }
            if (why) {
                out.push_back(releasePending(std::move(p), why));
                it = pending_unknown_.erase(it);
            } else {
                ++it;
            }
        }
    }

    Event SpatioTemporalGraph::releasePending(PendingUnknown&& p, long long FaceStats::*reason) {
        ++(face_stats_.*reason);
        if (p.best < 0.0f) ++face_stats_.sent_no_face;
        Event e = std::move(p.event);
        // 클립 [해석 − PRE, 사진 + POST] — 사진 순간이 클립 안에 들도록. 대표 프레임 = 사진 프레임(crop·box 와 같음)
        e.judged_ns = std::max(e.timestamp_ns, p.best_ns);
        e.keyframe = std::move(p.best_frame);
        const char* why = reason == &FaceStats::sent_good      ? "good face"
                          : reason == &FaceStats::sent_timeout ? "wait limit"
                          : reason == &FaceStats::sent_lost    ? "track ended"
                                                               : "observation cut";
        spdlog::info("graph: face trk={} {} -> UnknownDetected ({}, best {}, photo {:.1f}s after resolution)", e.track_id,
                     e.profile_id, why, p.best < 0.0f ? std::string("no face") : fmt::format("{:.2f}", p.best),
                     static_cast<double>(e.judged_ns - e.timestamp_ns) / 1e9);
        return e;
    }

    bool SpatioTemporalGraph::isSettleClass(int class_id) const {
        // loitering/transit 대상: 빈 집합 = 전체 허용.
        return event_classes_.empty() || event_classes_.count(class_id) > 0;
    }

    std::uint64_t SpatioTemporalGraph::transitTimeNs(std::uint64_t left_ns, std::uint64_t judged_ns) const {
        const std::uint64_t base = (left_ns != 0 && left_ns <= judged_ns) ? left_ns : judged_ns;
        const std::uint64_t floor_ns = backFrom(judged_ns, transit_back_max_ns_);   // 이보다 이르지 않게
        return std::min(judged_ns, std::max(backFrom(base, lead_transit_depart_ns_), floor_ns));
    }

    bool SpatioTemporalGraph::fallSuppressesTransit(const FallState& fs, std::uint64_t at_ns) const {
        return fall_transit_suppress_ns_ > 0 && fs.fired && elapsed(at_ns, fs.fired_ns) < fall_transit_suppress_ns_;
    }

    bool SpatioTemporalGraph::qualifiedTrack(const Track& t) const {
        return min_seen_ns_ == 0 || t.seen_ns >= min_seen_ns_ || !t.profile_id.empty();
    }

    bool SpatioTemporalGraph::screenHeld(int track_id) const {
        if (!screen_suppress_) return false;
        const auto it = state_.find(track_id);
        return it != state_.end() && screenHeld(it->second.settle);
    }

    void SpatioTemporalGraph::updateScreen(const Track& trk, SettleState::Screen& sc, bool screen_now,
                                           std::uint64_t ts_ns) {
        // 관측된 프레임만 근거로 센다(Params::screen_suppress 주석). 이번 관측의 관측 간격 = Track::seen_ns 의 증분
        // (tracker 가 관측 프레임마다 직전 처리 프레임과의 간격을 0.5 s 상한으로 더한다 — 미관측 공백은 빠진다).
        const std::uint64_t dt = elapsed(trk.seen_ns, sc.last_seen_ns);
        sc.last_seen_ns = trk.seen_ns;
        if (!sc.on) {
            // 들어감: 연속 화면 판정 프레임 ≥ kScreenEnterMinFrames 이고 그 구간의 관측 시간 ≥ enter. 화면 아님이면 처음부터.
            if (!screen_now) {
                sc.run_frames = 0;
                sc.run_obs_ns = 0;
                return;
            }
            if (sc.run_frames > 0) sc.run_obs_ns += dt;   // 첫 판정 프레임의 간격은 넣지 않는다 (구간 = 첫 판정 → 지금)
            ++sc.run_frames;
            if (screen_enter_ns_ > 0 && (sc.run_frames < kScreenEnterMinFrames || sc.run_obs_ns < screen_enter_ns_))
                return;
            sc.on = true;
            sc.on_since_ns = ts_ns;
            sc.window.clear();
            sc.win_ns = sc.win_screen_ns = 0;
            ++screen_stats_.entered;
            spdlog::info("graph screen: trk={} class={} on a screen ({} consecutive frames, {:.1f}s observed) -> "
                         "Loitering STARTED / Transit held, Re-ID skipped, left out of companions (Fall still sent)",
                         trk.track_id, trk.class_id, sc.run_frames, sc.run_obs_ns / 1e9);
            return;
        }
        // 풀림: 최근 관측 2 × release 창 안의 화면 아님 관측 시간 ≥ release 인 화면 아님 프레임. release 0 = 첫 화면 아님.
        bool release = false;
        if (screen_release_ns_ == 0) {
            release = !screen_now;
        } else {
            sc.window.emplace_back(dt, screen_now);
            sc.win_ns += dt;
            if (screen_now) sc.win_screen_ns += dt;
            while (sc.window.size() > 1 && sc.win_ns - sc.window.front().first >= 2 * screen_release_ns_) {
                sc.win_ns -= sc.window.front().first;
                if (sc.window.front().second) sc.win_screen_ns -= sc.window.front().first;
                sc.window.pop_front();
            }
            release = !screen_now && sc.win_ns - sc.win_screen_ns >= screen_release_ns_;
        }
        if (!release) return;
        const std::uint64_t off_obs = sc.win_ns - sc.win_screen_ns;
        sc.on = false;
        sc.run_frames = 0;
        sc.run_obs_ns = 0;
        sc.window.clear();
        sc.win_ns = sc.win_screen_ns = 0;
        ++screen_stats_.left;
        spdlog::info("graph screen: trk={} class={} off the screen (not on a screen for {:.1f}s observed, was on for "
                     "{:.1f}s) -> events as usual", trk.track_id, trk.class_id, off_obs / 1e9,
                     elapsed(ts_ns, sc.on_since_ns) / 1e9);
    }

    SpatioTemporalGraph::ExportedIdentity SpatioTemporalGraph::exportedIdentity(const Track& t) const {
        // Re-ID 비대상 클래스로 관측된 프레임이면 빈 값 (proto: "비대상 클래스면 빈 값").
        // YOLO 클래스 흔들림(사람 → 개)에 사람 프로필이 개 박스로 나가던 것 [실측-MX450 dog1 e2e].
        if (reid_policy_.classes.count(t.class_id) == 0) return {};
        return {t.profile_id, t.state == TrackState::ResolvedKnown};
    }

    SpatioTemporalGraph::ScenePtr SpatioTemporalGraph::snapshotScene() const {
        auto scene = std::make_shared<std::vector<SceneObject>>();
        if (scene_max_objects_ == 0) return scene;  // present 끔 — 빈 장면
        for (const auto& kv : tracker_.tracks()) {
            const Track& t = kv.second;
            // 관측 게이트: 미매칭 트랙은 box 가 마지막 값으로 고정된 유령 (ghost loitering 과 같은 이유)
            if (t.missed_frames > 0) continue;
            if (!isSettleClass(t.class_id)) continue;   // 가구 등 정적 객체 제외
            if (t.hits < scene_min_hits_) continue;     // 1~2 프레임 오검출 깜빡임
            if (!qualifiedTrack(t)) continue;           // 잠깐 보인 트랙(관측 누적 < min_seen_sec, 미해석)
            if (screen_suppress_ && screenHeld(t.track_id)) continue;   // 화면 속 주체 (직전 관측 프레임의 상태)
            ExportedIdentity id = exportedIdentity(t);   // 주체와 같은 규칙
            scene->push_back(SceneObject{t.track_id, t.class_id, t.box, std::move(id.profile_id), id.known});
        }
        // 결정적 순서(unordered_map 순회 순서를 서버에 흘리지 않음) + 상한에 걸릴 때 검색에 쓸모 있는
        // 대상부터 남기기: 등록 프로필 → unknown-N → 미해석, 같은 묶음 안에서 track_id 오름차순.
        auto rank = [](const SceneObject& o) {
            return o.profile_known ? 0 : (!o.profile_id.empty() ? 1 : 2);
        };
        std::sort(scene->begin(), scene->end(), [&](const SceneObject& a, const SceneObject& b) {
            const int ra = rank(a), rb = rank(b);
            return ra != rb ? ra < rb : a.track_id < b.track_id;
        });
        return scene;
    }

    std::vector<SceneObject> SpatioTemporalGraph::companions(const ScenePtr& scene,
                                                             int exclude_track_id) const {
        std::vector<SceneObject> out;
        if (!scene) return out;
        for (const auto& o : *scene) {
            if (static_cast<int>(out.size()) >= scene_max_objects_) break;
            if (o.track_id != exclude_track_id) out.push_back(o);
        }
        return out;
    }

    void SpatioTemporalGraph::refreshCompanionIdentity(Event& ended) const {
        const auto& tracks = tracker_.tracks();
        for (auto& o : ended.present) {
            // 스냅샷의 클래스가 Re-ID 비대상이면 그대로 (사람 프로필을 개 박스에 붙이지 않는다 — exportedIdentity 와 같은 규칙)
            if (reid_policy_.classes.count(o.class_id) == 0) continue;
            const auto it = tracks.find(o.track_id);
            if (it == tracks.end()) continue;                     // 트랙 소멸 → 스냅샷 값 유지
            ExportedIdentity now = exportedIdentity(it->second);
            if (now.profile_id.empty()) continue;                 // 아직 미해석(또는 지금 비대상 클래스) → 스냅샷 값 유지
            // 주체와 같은 프로필: 주체 트랙이 사라진 뒤 그 이름으로 해석된 것 — 스냅샷에서 함께 보였으니 같은 사람이 아니다
            if (now.profile_id == ended.profile_id) continue;
            o.profile_id = std::move(now.profile_id);
            o.profile_known = now.known;
        }
    }

    void SpatioTemporalGraph::checkAnomalies(std::uint64_t ts_ns,
                                             std::vector<Event>& out) {
        const auto& tracks = tracker_.tracks();
        // 이번 프레임 장면 (Re-ID 갱신 후라 이번 프레임에 해석된 정체성도 실린다). 프레임당 1회.
        const ScenePtr scene = snapshotScene();

        // ---- 0) F2 보류 Ended 시간 초과 → 낸다 (관측 여부와 무관: 가려진 트랙도 제때 닫힘) ----
        // 이번 프레임의 다른 이벤트보다 먼저: 시각상 이미 지난 일이다.
        if (loiter_merge_ns_ > 0) {
            std::vector<Event> expired;
            for (auto& kv : state_) {
                auto& pend = kv.second.settle.pending;
                if (pend && elapsed(ts_ns, pend->opened_ns) >= loiter_merge_ns_) {
                    refreshCompanionIdentity(pend->ended);
                    expired.push_back(std::move(pend->ended));
                    pend.reset();
                    ++settle_stats_.ended_expired;
                }
            }
            // A 보류도 같은 창에서 닫힌다: 새 트랙이 그 자리에 정착하지 않았다 → ENDED 를 원래 시각(마지막 반경 내 관측)으로.
            for (auto it = occluded_.begin(); it != occluded_.end();) {
                if (elapsed(ts_ns, it->pend.opened_ns) < loiter_merge_ns_) {
                    ++it;
                    continue;
                }
                spdlog::info("graph: occlusion hold of Loitering episode {} expired (trk {} lost {:.1f}s ago, cover "
                             "{:.2f} by trk {}): no new person track took it over at its place -> ENDED",
                             it->pend.episode_seq, it->track_id, elapsed(ts_ns, it->last_seen_ns) / 1e9, it->cover,
                             it->cover_by);
                refreshCompanionIdentity(it->pend.ended);
                expired.push_back(std::move(it->pend.ended));
                ++settle_stats_.occlusion_expired;
                it = occluded_.erase(it);
            }
            std::sort(expired.begin(), expired.end(),
                      [](const Event& a, const Event& b) {
                          // 같은 시각이면 track_id 로 — unordered_map 순회 순서를 서버에 흘리지 않는다
                          return a.timestamp_ns != b.timestamp_ns ? a.timestamp_ns < b.timestamp_ns
                                                                  : a.track_id < b.track_id;
                      });
            for (auto& e : expired) out.push_back(std::move(e));
        }

        // ---- 0.5) A: 가려진 채 소멸한 트랙의 ENDED 를 보류로 (아래 2) 의 소멸 처리보다 먼저 정한다) ----
        holdOccludedLosses(ts_ns);
        trackOccluders(ts_ns);
        for (auto it = fresh_unknown_.begin(); it != fresh_unknown_.end();)
            it = tracks.find(it->first) == tracks.end() ? fresh_unknown_.erase(it) : std::next(it);

        // ---- 1) 트랙별 판정 + arbitration ----
        // track_id 오름차순으로 본다 — unordered_map 순회 순서가 결과를 정하지 않게. 같은 프레임에 새 트랙 둘이 한 A 보류의
        // 후보가 되면 먼저 판정된 쪽이 이어받으므로(adoptOccluded) 순서가 곧 결과다: 낮은 track_id 가 이어받는다.
        // 같은 프레임 이벤트의 트랙 간 순서도 이 순서로 고정된다.
        std::vector<const Track*> ordered;
        ordered.reserve(tracks.size());
        for (const auto& kv : tracks) ordered.push_back(&kv.second);
        std::sort(ordered.begin(), ordered.end(),
                  [](const Track* a, const Track* b) { return a->track_id < b->track_id; });
        for (const Track* tp : ordered) {
            const Track& trk = *tp;
            const int id = trk.track_id;

            // 대상 클래스: loitering/transit 은 사람/반려동물(event_classes),
            // fall 은 person(fall_classes). 정적 가구는 둘 다 아님 → 상태도 안 만듦.
            const bool want_settle = isSettleClass(trk.class_id);
            const bool want_fall = fall_classes_.count(trk.class_id) > 0;
            if (!want_settle && !want_fall) continue;

            // 관측 게이트: 이번 프레임 미매칭 트랙은 box 가 고정된 유령 —
            // 판정에서 제외(ghost loitering 방지). 상태는 보존(재관측 시 이어감).
            if (trk.missed_frames > 0) continue;

            EventState& st = state_[id];
            SettleState& ss = st.settle;
            ss.class_id = trk.class_id;
            ss.qualified = ss.qualified || qualifiedTrack(trk);   // 주체 자격 — 한번 얻으면 유지
            const auto s3 = smoothPosition(trk, ss.pos_hist, ts_ns);
            // 가구 기준 위치: 이번 프레임 판정 → 기록 (이벤트별 시점의 다수결은 이 기록에서)
            std::vector<int> place_abstain;   // 깊이가 없어 ON 을 못 정한 가구 (착석 완충 자리)
            bool on_screen = false;           // 화면 속 판정(relation 3) — 화면 억제를 켰을 때만 본다
            std::vector<PlaceVote> place_votes =
                judgeSubject(trk, ts_ns, &place_abstain, screen_suppress_ ? &on_screen : nullptr);
            if (screen_suppress_) updateScreen(trk, ss.screen, on_screen, ts_ns);   // 아래 판정들이 이 프레임 상태를 본다
            const bool place_has_depth = depth_query_ != nullptr;   // 깊이 없는 프레임은 IN_FRONT 다수결에서 기권
            // 기록은 다수결 창 + 낙하 전이(fall_window) 만큼 — Fall 창은 낙하 시작 전 1 s
            st.place.push(ts_ns, place_votes, place_has_depth, place_abstain,
                          place_majority_ns_ + fall_window_ns_ + 1'000'000'000ULL);

            // Arbitration: Fall > Transit > Loitering. 낮은 쪽도 평가는 한다 —
            // 상태 갱신은 매 관측마다 필요하고, 밀린 후보는 내부 fired 로 소비된다.
            std::optional<Event> chosen;
            std::optional<Event> loiter_end;   // arbitration 밖 (SettleResult 주석)
            std::optional<Event> flushed_end;  // F2 보류가 닫힘 — 이미 완성된 Ended
            if (want_fall) {
                if (auto e = checkFall(trk, st.fall, ts_ns)) chosen = std::move(e);
                // 화면 속 주체도 Fall 은 그대로 낸다(면제 — Params::screen_suppress 주석). 기록만 남긴다.
                if (chosen && screenHeld(ss)) {
                    spdlog::info("graph screen: trk={} Fall sent while on a screen (Fall is exempt)", id);
                    ++screen_stats_.fall_on_screen;
                }
            }
            if (want_settle) {
                SettleResult r = checkSettle(trk, ss, ts_ns, s3);
                // Fall 직후(아직 누워 있음)의 Settled 는 넘어지며 옮겨 간 자리에 멈춘 것 → 내지 않는다.
                // 출발점 A 는 checkSettle 이 이미 소비했다(다음 Transit 은 이 자리에서 시작).
                if (r.transit && fallSuppressesTransit(st.fall, ts_ns)) {
                    spdlog::debug("graph: trk={} Transit Settled suppressed: {:.1f}s after its Fall, not up yet", id,
                                  elapsed(ts_ns, st.fall.fired_ns) / 1e9);
                    ++settle_stats_.transit_after_fall;
                    r.transit.reset();
                }
                if (r.transit && !chosen) chosen = std::move(r.transit);
                if (r.loitering && !chosen) chosen = std::move(r.loitering);
                loiter_end = std::move(r.loiter_end);
                flushed_end = std::move(r.flushed_end);
                if (r.pending_opened && ss.pending) {
                    // 보류 Ended 에는 마지막 반경 내 관측 시점의 정체성·장면 (시각·박스와 같은 프레임)
                    ss.pending->ended.profile_id = ss.inside_profile_id;
                    ss.pending->ended.profile_known = ss.inside_profile_known;
                    // 클래스도 같은 시점 값 (떠나는 동안 YOLO 가 cat↔dog 로 흔들려도 체류 중 클래스로)
                    if (ss.inside_class_id >= 0) ss.pending->ended.class_id = ss.inside_class_id;
                    ss.pending->ended.present = companions(ss.inside_scene, id);
                }
            }
            // 내보내는 정체성: 동반(SceneObject)과 같은 규칙 — 이번 프레임 클래스가 Re-ID 대상일 때만
            const ExportedIdentity ident = exportedIdentity(trk);
            // A: 이 트랙이 이어받지 않기로 정해진 보류의 ENDED — 더 이른 일이라 이 트랙의 이벤트(자기 STARTED)보다 먼저.
            for (auto& e : occlusion_closed_) {
                refreshCompanionIdentity(e);
                out.push_back(std::move(e));
            }
            occlusion_closed_.clear();
            // Ended 를 먼저: 같은 프레임 이벤트가 있으면 "체류 종료 → 다음 일" 순서가 시간과 맞다.
            if (flushed_end) {
                refreshCompanionIdentity(*flushed_end);
                out.push_back(std::move(*flushed_end));
            }
            if (loiter_end) {
                loiter_end->profile_id = ident.profile_id;
                loiter_end->profile_known = ident.known;
                loiter_end->present = companions(scene, id);
                out.push_back(std::move(*loiter_end));
            }
            if (chosen) {
                chosen->profile_id = ident.profile_id;
                chosen->profile_known = ident.known;
                chosen->present = companions(scene, id);
                // 가구 기준 위치 — 타입별 시점 (Event::places 주석). Fall 은 낙하가 시작되기 전 1 s.
                if (chosen->type == EventType::Fall) {
                    // 낙하가 시작되기 전(마지막 직립 표본 = 판정 시각 − transition) 1 s — 넘어지는 중의 프레임은 빼고
                    const auto& fd = std::get<FallData>(chosen->payload);
                    const auto tr_ns = static_cast<std::uint64_t>(std::max(0.0f, fd.transition_sec) * 1e9f);
                    chosen->places = placesAt(st.place, ts_ns > tr_ns ? ts_ns - tr_ns : 0, true);
                } else {
                    chosen->places = placesAt(st.place, ts_ns, true);   // Loitering STARTED · Transit Settled
                }
                out.push_back(std::move(*chosen));
            }

            // 마지막 관측 (트랙 소멸 시 ExitedFrame 의 B). 정체성도 같은 시점·같은 규칙(내보낼 값)
            ss.profile_id = ident.profile_id;
            ss.profile_known = ident.known;
            ss.last_scene = scene;
            ss.last_box = trk.box;
            ss.last_seen_ns = ts_ns;
            ss.last3d = trk.has_position ? std::optional<spatial::Point3D>(trk.position)
                                         : std::nullopt;
            // 이번 관측이 구간 반경 안이었다면 "마지막 반경 내 관측" 의 장면·정체성 갱신 (F2 보류 Ended 용)
            if (ss.seg && ss.seg->last_inside_ns == ts_ns) {
                ss.seg->place_tally.add(place_votes, place_has_depth, place_abstain);   // Ended 의 체류 구간 다수결
                ss.inside_scene = scene;
                ss.inside_class_id = trk.class_id;
                ss.inside_profile_id = ident.profile_id;
                ss.inside_profile_known = ident.known;
            }
            // A: 열린 episode 가 있는 동안, 이번 관측의 박스를 덮은 사람 트랙들 (소멸하면 마지막 관측의 값이 남는다)
            if (occlusion_cover_min_ > 0.0f) recordCover(trk, ss);
        }

        // ---- 2) 소멸 트랙: ExitedFrame 판정 후 상태 정리 ----
        // tracker 가 max_missed_sec 초과로 지운 시점에 판정하므로 발행이 그만큼 늦다. 시각은 지난 관측으로 찍어 정확:
        // ExitedFrame = 마지막 관측(last_seen_ns), Loitering ENDED = 마지막 반경 내 관측(last_inside_ns).
        for (auto it = state_.begin(); it != state_.end();) {
            if (tracks.find(it->first) == tracks.end()) {
                // 체류 중 소멸(이탈·가림·미검출 무관) → 열린 episode 를 닫는다.
                // 시각·박스·정체성·클래스·장면은 마지막 반경 내 관측 기준(F2 보류 Ended 와 같은 규칙).
                SettleState& ss = it->second.settle;
                // F2 보류 Ended 먼저 (더 이른 일). 트랙이 사라져 같은 트랙 재정착은 더 없다.
                if (ss.pending) {
                    refreshCompanionIdentity(ss.pending->ended);
                    out.push_back(std::move(ss.pending->ended));
                    ss.pending.reset();
                    ++settle_stats_.ended_lost;
                }
                if (auto e = makeLossEnded(it->first, ss)) {
                    // 동반의 정체성만 지금 값으로 (박스·클래스·목록은 스냅샷 그대로). 주체는 그 시점 값 유지.
                    refreshCompanionIdentity(*e);
                    out.push_back(std::move(*e));
                }
                if (auto e = checkExit(it->first, it->second.settle)) {
                    // Fall 직후 누운 채 사라진 트랙(가로로 긴 박스가 좌·우 변에 닿음)은 "나갔다"가 아니다. 기준 = 마지막 관측.
                    if (fallSuppressesTransit(it->second.fall, it->second.settle.last_seen_ns)) {
                        spdlog::debug("graph: trk={} Transit ExitedFrame suppressed: lost {:.1f}s after its Fall, not up yet",
                                      it->first,
                                      elapsed(it->second.settle.last_seen_ns, it->second.fall.fired_ns) / 1e9);
                        ++settle_stats_.transit_after_fall;
                    } else if (screenHeld(it->second.settle)) {
                        // 마지막 관측이 화면 속 주체 — 화면(tv) 가장자리로 나간 것이지 방을 나간 것이 아니다
                        spdlog::info("graph screen: trk={} Transit ExitedFrame dropped (on a screen at its last observation)",
                                     it->first);
                        ++screen_stats_.exited_dropped;
                    } else {
                        e->present = companions(it->second.settle.last_scene, it->first);
                        out.push_back(std::move(*e));
                    }
                }
                it = state_.erase(it);
            }
            else {
                ++it;
            }
        }
    }

    std::optional<spatial::Point3D> SpatioTemporalGraph::smoothPosition(
        const Track& trk, std::deque<PosSample>& hist, std::uint64_t ts_ns) const {
        // window 밖 표본 제거 (ts 역전 시 언더플로 방어 — checkFall 과 동일 규칙)
        while (!hist.empty()) {
            const std::uint64_t t0 = hist.front().ts_ns;
            if (ts_ns > t0 && ts_ns - t0 > smooth_window_ns_) hist.pop_front();
            else break;
        }
        if (trk.has_position) hist.push_back(PosSample{ts_ns, trk.position});

        if (hist.size() < static_cast<std::size_t>(smooth_min_samples_))
            return std::nullopt;
        std::vector<spatial::Point3D> v;
        v.reserve(hist.size());
        for (const auto& s : hist) v.push_back(s.p);
        return median3(v.begin(), v.end());
    }

    float SpatioTemporalGraph::radiusPx(float h) const {
        if (radius_box_k_ <= 0.0f) return loiter_radius_px_;
        return std::clamp(radius_box_k_ * h, loiter_radius_px_, std::max(loiter_radius_px_, radius_max_px_));
    }

    float SpatioTemporalGraph::sharedRadiusPx(float h) const {
        return radius_box_f1_only_ ? loiter_radius_px_ : radiusPx(h);
    }

    float SpatioTemporalGraph::transitRatio2d(const Loc& a, const Loc& b, TransitEnd end) const {
        // ExitedFrame: 경계 접촉 + 소멸이 이동의 증거라 반경으로 문턱을 올리지 않는다(기존 문턱 그대로).
        // f1_only: Transit 은 고정 문턱(끔과 같음).
        if (radius_box_k_ <= 0.0f || radius_box_f1_only_ || end == TransitEnd::ExitedFrame) return transit_dist_ratio_;
        return std::max(transit_dist_ratio_, 2.0f * radiusPx(std::max(a.h, b.h)) / static_cast<float>(frame_width_));
    }

    std::optional<TransitData> SpatioTemporalGraph::makeTransit(
        const Loc& a, const Loc& b, TransitEnd end) const {
        TransitData d;
        d.end = end;
        // §5-2: metric_3d = (A 3D) ∧ (B 3D). 하나라도 없으면 2D — 섞지 않는다.
        if (a.p3 && b.p3) {
            const float dist = dist3(*a.p3, *b.p3);
            spdlog::debug("graph: transit cand 3D dist={:.3f} (thr {:.3f})",
                          dist, transit_dist_rel_);
            if (dist < transit_dist_rel_) return std::nullopt;
            // F1: 화면상 이동도 2D Transit 거리를 넘어야 한다 (z 만 흘러서 생긴 제자리 Transit 차단).
            // 보고 좌표(from/to)는 그대로 3D. 프레임 이탈(ExitedFrame)은 면제: 화면 경계에 닿고 트랙이 사라진 것
            // 자체가 실제 이동의 증거이고, 정착 자리에서 가까운 경계로 나가면 2D 거리가 짧아도 진짜 이탈이다
            // (F1 이전 3D 판정과 같게 — 회귀 방지).
            if (move_require_2d_ && end != TransitEnd::ExitedFrame) {
                const float ratio2d = dist2(a.px, b.px) / static_cast<float>(frame_width_);
                const float thr2d = transitRatio2d(a, b, end);   // ②: 같은 자리(≤ 2R)는 Transit 아님
                if (ratio2d < thr2d) {
                    ++settle_stats_.transit_2d_rejected;
                    spdlog::debug("graph: transit cand rejected: 2D dist={:.3f}W < {:.3f}W (z-only)", ratio2d,
                                  thr2d);
                    return std::nullopt;
                }
            }
            d.from = toCv(*a.p3);
            d.to = toCv(*b.p3);
            d.metric_3d = true;
        }
        else {
            const float ratio = dist2(a.px, b.px) / static_cast<float>(frame_width_);
            const float thr = transitRatio2d(a, b, end);
            spdlog::debug("graph: transit cand 2D dist={:.3f}W (thr {:.3f}W)",
                          ratio, thr);
            if (ratio < thr) return std::nullopt;
            d.from = cv::Point3f(a.px.x, a.px.y, 0.0f);
            d.to = cv::Point3f(b.px.x, b.px.y, 0.0f);
            d.metric_3d = false;
        }
        return d;
    }

    SpatioTemporalGraph::SettleResult SpatioTemporalGraph::checkSettle(
        const Track& trk, SettleState& ss, std::uint64_t ts_ns,
        const std::optional<spatial::Point3D>& s3) {
        SettleResult r;
        const cv::Point2f c = centroid(trk.box);

        if (!ss.seg) {
            // 새 트랙: 입장 구간 시작 (first_segment = true 기본값)
            ss.seg = Segment::begin(c, ts_ns);
            ss.seg->last_inside_box = trk.box;
            ss.seg->add(s3);
            ss.seg->addHeight(trk.box.height);
            return r;
        }
        Segment& seg = *ss.seg;

        // 이동 판정: 3D 우선(현재 평활 3D·구간 기준점 모두 있음), 아니면 2D 폴백.
        // 한 거리 계산에 2D/3D 혼합 금지.
        const auto ref = seg.ref3d();
        const bool use3d = s3 && ref;
        const float disp2d = dist2(c, seg.anchor);
        const float disp = use3d ? dist3(*s3, *ref) : disp2d;
        // ②: 끔이면 고정 반경(median 계산도 생략)
        const float radius2d = radius_box_k_ > 0.0f ? radiusPx(seg.hRef()) : loiter_radius_px_;
        const float radius = use3d ? loiter_radius_rel_ : radius2d;
        // 줄 앞부분(trk..dwell)은 tools/frag_stats/frag_from_debug_log.py 가 읽는 형식 — 바꾸지 말 것
        // (d2 의 분모 = 이 구간의 2D 반경 R(h). ② 끔이면 고정 반경)
        spdlog::debug("graph: trk={} {} disp={:.3f} r={:.3f} Z={:.3f} dwell={:.1f}s d2={:.1f}/{:.1f}px",
                      trk.track_id, use3d ? "3D" : "2D", disp, radius,
                      s3 ? s3->z : -1.0f, elapsed(ts_ns, seg.since_ns) / 1e9, disp2d, radius2d);

        bool moved = disp > radius;
        // F1: 3D 로 반경 밖이어도 화면상(2D) 이동이 2D 반경 안이면 이동이 아니다 (Z drift 만으로는 떠나지 않음).
        // 2D 폴백 판정은 이미 2D 라 그대로.
        if (moved && use3d && move_require_2d_ && disp2d <= radius2d) {
            moved = false;
            ++settle_stats_.z_only_moves;
        }
        // F1 의 반대: 2D 로 반경 × k 를 넘게 움직였으면 3D 와 무관하게 이동이고, 정착 구간이어도 떠남 대기 없이 바로 끝
        // (Z 가 작으면 옆 이동이 3D 에서 작게 잡히고, 떠남 대기 1 s 가 짧게 걸어 나간 0.1–0.5 s 를 흡수했다).
        // 정착 구간은 이 조건이 연속 2 관측에서 성립해야 한다(박스가 한 프레임 튄 것은 무시). 정착 전 구간은 첫 프레임에
        // 바로(정착 전에는 원래 반경 밖 한 프레임에 리셋된다).
        const bool far_now = move_2d_far_k_ > 0.0f && disp2d > move_2d_far_k_ * radius2d;
        seg.far2d_run = far_now ? seg.far2d_run + 1 : 0;
        const bool far2d = far_now && (!seg.settled || seg.far2d_run >= 2);
        if (far_now && !far2d) {
            // 정착 구간의 첫 먼 프레임: 이 규칙으로는 아무 일도 하지 않는다. 기존 판정으로 반경 밖이면 아래에서 떠남
            // 대기로 간다. 반경 안(3D 로는 그대로)이면 구간을 유지하되 이 관측은 표본·마지막 반경 내 위치에 넣지 않는다
            // (튄 박스가 구간 좌표·Ended 박스를 끌고 가지 않게). 다음 관측도 멀면 그때 끝난다.
            ++settle_stats_.far_2d_single;
            if (!moved) return r;
        }
        if (far2d && !moved) {
            moved = true;
            ++settle_stats_.far_2d_moves;
        }

        if (moved) {
            // 정착 구간은 반경 밖이 loiter_leave 이상 이어져야 "떠남"으로 본다(2D 로 멀리 간 경우는 바로).
            // 대기 중엔 구간을 유지하되 표본은 넣지 않는다(반경 밖 위치가 구간
            // 좌표 A/B 와 Ended anchor 를 끌고 가지 않게). 정착 전 구간은 즉시 종료(기존).
            // 2D 로 멀리 간 것은 연속 2 관측이어야 여기 온다(한 프레임 튐은 위에서 걸러짐). 두 프레임 튄 경우에도
            // F2(같은 자리 10 s 안 재정착 = 같은 episode)가 잇는다.
            if (far2d && seg.settled && loiter_leave_ns_ > 0) ++settle_stats_.far_2d_leaves;
            if (!far2d && seg.settled && loiter_leave_ns_ > 0) {
                if (!seg.outside_since_ns) seg.outside_since_ns = ts_ns;
                if (elapsed(ts_ns, *seg.outside_since_ns) < loiter_leave_ns_) return r;
            }

            // 구간 종료. 열린 episode 가 있으면 닫는다.
            if (seg.loiter_fired && loiter_merge_ns_ > 0) {
                // F2: 바로 내지 않고 보류 — loiter_merge 안에 같은 자리로 돌아오면 같은 episode 로 잇는다.
                // Ended 의 시각·박스 = 마지막 반경 내 관측 (정체성·장면은 호출자가 같은 시점 값으로 채움).
                if (ss.pending) {   // 방어: 보류는 트랙당 1개 (정상 흐름에선 새 구간 정착 때 이미 정리됨)
                    r.flushed_end = std::move(ss.pending->ended);
                    ss.pending.reset();
                    ++settle_stats_.ended_elsewhere;
                }
                if (auto e = makeLoiterEnd(trk.track_id, trk.class_id, seg.last_inside_box, seg,
                                           seg.last_inside_ns)) {
                    ss.pending = PendingEnd{std::move(*e), seg.episode_anchor, seg.episode_seq, seg.since_ns, ts_ns,
                                            seg.place_tally, seg.hRef()};
                    r.pending_opened = true;
                }
            }
            else {
                r.loiter_end = makeLoiterEnd(trk.track_id, trk.class_id, trk.box, seg, ts_ns);
            }
            // 정착했던 구간(또는 입장 구간)이면 Transit 출발점 A 로 보존.
            // 정착 없이 지나간 구간(이동 중 매 프레임 리셋)은 A 를 덮어쓰지 않는다.
            if (seg.settled || ss.first_segment) {
                ss.origin = seg.loc();
                ss.origin_left_ns = seg.last_inside_ns;   // 출발 = 이 구간의 마지막 반경 내 관측 (Transit 시각의 기준)
            }
            ss.first_segment = false;
            seg = Segment::begin(c, ts_ns);
            seg.last_inside_box = trk.box;
            seg.add(s3);
            seg.addHeight(trk.box.height);
            return r;
        }

        // 반경 내 = 정착 유지 (떠남 대기 중이었다면 취소).
        seg.outside_since_ns.reset();
        seg.last_inside_ns = ts_ns;
        seg.last_inside_box = trk.box;
        seg.add(s3);
        seg.addHeight(trk.box.height);
        const std::uint64_t dwell_ns = elapsed(ts_ns, seg.since_ns);

        // 정착 확정 → B 확정 → A→B Transit 판정. A 는 판정 후 소비(성립 여부 무관):
        // 다음 Transit 은 이 B 를 떠날 때 새 A 로 시작.
        if (!seg.settled && dwell_ns >= settle_ns_) {
            seg.settled = true;
            // F2: 보류 Ended 가 있으면 먼저 정리. 같은 자리 재정착이면 episode 를 잇고 Transit 도 없다
            // (같은 자리 = 2D 반경 ×2 안 < 2D Transit 거리라 F1 에서도 Transit 이 아니지만 명시적으로 막는다).
            const bool merged = resolvePending(ss, seg, r);
            if (merged) {
                ss.origin.reset();
                ss.origin_left_ns = 0;
            }
            seg.transit_open = static_cast<bool>(ss.origin);
        }
        // A: 가려진 채 소멸한 트랙의 보류 episode 를 이 (새) 트랙이 이어받는가. 조건 = 이 구간이 정착했고(또는 Started
        // 시점), 아직 자기 episode 가 없고(자기 F2 보류도 없음), 주체 자격(min_seen_sec)이 있음 → 자격이 늦게 생기거나 옛
        // 트랙이 늦게 지워져도 같은 구간에서 조건이 맞는 프레임에 이어받는다. Transit · Started 판정보다 먼저:
        // 이어받으면 이 정착은 "같은 자리에 계속 있음"이라 Transit 이 없고(F2 와 같음) 새 Started 도 없다.
        // 판정은 늦어도 이 트랙의 STARTED 가 판정될 프레임(dwell)에 끝난다 — 그 프레임까지 근거가 없으면 이어받지 않고 보류를
        // 닫는다(가린 사람의 행방 · Re-ID 증거: Params::occlusion_cover_min 주석). STARTED 의 시각·프레임은 달라지지 않는다.
        // 화면 속 주체는 이어받지 않는다(가려졌던 사람이 아니다) — 보류는 그대로 남아 다른 트랙·시간 초과로 닫힌다.
        if (!occluded_.empty() && !seg.loiter_fired && !ss.pending && ss.qualified && !screenHeld(ss) &&
            (seg.settled || dwell_ns >= loiter_dwell_ns_) &&
            adoptOccluded(trk, seg, ts_ns, dwell_ns >= loiter_dwell_ns_)) {
            ss.origin.reset();
            ss.origin_left_ns = 0;
            seg.transit_open = false;
        }
        // 화면 속 주체(Params::screen_suppress): 자격과 같은 방식으로 미룬다 — 같은 구간에서 풀리면 그때 판정, 구간이 먼저
        // 끝나면 없음(출발점 A 는 이 구간으로 바뀐다).
        if (screenHeld(ss) && seg.transit_open && ss.origin && ss.qualified && !seg.screen_transit_held) {
            seg.screen_transit_held = true;
            ++screen_stats_.transit_held;
            spdlog::info("graph screen: trk={} Transit Settled held (on a screen; sent in this segment if released)",
                         trk.track_id);
        }
        // Transit Settled 판정: 정착 프레임에, 주체 자격(min_seen_sec)이 없으면 같은 구간에서 자격이 생기는 프레임에.
        if (seg.transit_open && ss.origin && ss.qualified && !screenHeld(ss)) {
            // 시각 = 출발(A 구간의 마지막 반경 내 관측) − lead_transit_depart, 판정 − transit_back_max 보다 이르지 않게.
            // 같은 구간 STARTED(구간 시작 − 0.5 s)보다 앞선다(출발 ≤ 이 구간 시작). box·keyframe·장면은 판정 프레임.
            if (auto d = makeTransit(*ss.origin, seg.loc(), TransitEnd::Settled)) {
                r.transit = Event::transit(trk.track_id, trk.class_id, trk.box, transitTimeNs(ss.origin_left_ns, ts_ns), *d);
                r.transit->judged_ns = ts_ns;
            }
            ss.origin.reset();
            ss.origin_left_ns = 0;
            seg.transit_open = false;
        }

        // settle_sec ≥ loiter_dwell_sec 설정이면 정착 전에 Started 시점이 온다 → 그 전에 보류부터 정리
        if (!seg.loiter_fired && dwell_ns >= loiter_dwell_ns_ && ss.pending) resolvePending(ss, seg, r);

        // 주체 자격이 없으면 dwell 이 찼어도 내지 않는다(episode 도 열지 않음) — 자격이 생기는 프레임에 낸다.
        // 이 프레임에 같은 트랙의 Transit Settled 가 나가면 Started 는 arbitration(Transit > Loitering)에 밀려 버려진다 →
        // 소비하지 않고 다음 관측 프레임에 낸다. 자격(min_seen_sec)으로 미뤄진 Settled 와 Started 는 같은 프레임에 풀리고
        // (둘 다 ss.qualified), settle_sec == loiter_dwell_sec 설정도 같은 프레임이다. 예전엔 Started 없이 Ended 만 나갔다.
        // 화면 속 주체도 같은 방식으로 미룬다(episode 를 열지 않음 → ENDED 도 없음). 풀리면 같은 구간에서 그 프레임에 낸다.
        if (screenHeld(ss) && !seg.loiter_fired && dwell_ns >= loiter_dwell_ns_ && ss.qualified && !r.transit &&
            !seg.screen_loiter_held) {
            seg.screen_loiter_held = true;
            ++screen_stats_.loiter_held;
            spdlog::info("graph screen: trk={} Loitering STARTED held (on a screen, dwell {:.1f}s; sent in this segment if "
                         "released)", trk.track_id, dwell_ns / 1e9);
        }
        if (!seg.loiter_fired && dwell_ns >= loiter_dwell_ns_ && ss.qualified && !r.transit && !screenHeld(ss)) {
            seg.loiter_fired = true; // 구간당 1회(밀려도 소비)
            // episode 는 arbitration 에 밀려 Started 가 안 나가도 열린다 → Ended 는 나간다.
            // 서버는 Started 없는 Ended 를 받을 수 있음(드묾: 같은 프레임 Fall).
            seg.episode_seq = next_episode_seq_++;
            seg.episode_anchor = seg.anchor;
            LoiteringData d;
            d.phase = LoiterPhase::Started;
            d.episode_seq = seg.episode_seq;
            d.episode_start_ns = seg.since_ns;
            d.dwell_sec = static_cast<float>(dwell_ns) / 1e9f;
            if (const auto p = seg.pos3d()) {
                d.anchor = toCv(*p);
                d.metric_3d = true;
            }
            else {
                d.anchor = cv::Point3f(seg.anchor.x, seg.anchor.y, 0.0f);
                d.metric_3d = false;
            }
            // 시각 = 판정 − (dwell + lead_loiter): 머물기 시작한 때보다 여유만큼 앞(고정 간격 — 판정 프레임 기준).
            // box·장면·대표 프레임은 판정 프레임(judged_ns). episode_start_ns 는 실제 구간 시작 그대로.
            // 순서 역전(감수, 12-03): GRAPH_LOITER_MERGE_SEC=0 이거나 loiter_leave_sec < lead_loiter 이면 같은 트랙이 다시
            // 앉을 때 이 STARTED 가 직전 구간 ENDED 보다 wall_time 상 앞설 수 있다(새 구간 시작 ≈ 떠남 확정 − lead).
            r.loitering = Event::loitering(trk.track_id, trk.class_id, trk.box,
                                           backFrom(ts_ns, loiter_dwell_ns_ + lead_loiter_ns_), d);
            r.loitering->judged_ns = ts_ns;
        }
        return r;
    }

    std::vector<PlaceVote> SpatioTemporalGraph::judgeSubject(const Track& trk, std::uint64_t ts_ns,
                                                             std::vector<int>* abstain_on, bool* on_screen) {
        if (!place_cache_.params().enabled) return {};
        const auto furniture = place_cache_.stable();   // 가려진 가구는 캐시가 유지 (update 의 가려짐 규칙)
        if (furniture.empty()) return {};
        const bool dbg = spdlog::should_log(spdlog::level::debug);
        std::vector<PlaceJudge> diag;   // 계측용으로 항상 모은다 (겹친 쌍만 들어가 작다)
        const auto t0 = std::chrono::steady_clock::now();
        auto votes = judgePlaces(trk.box, trk.class_id, furniture, depth_query_, place_cache_, &diag, abstain_on);
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        ++place_stats_.judged;
        place_stats_.total_us += us;
        place_stats_.max_us = std::max(place_stats_.max_us, us);
        static const char* kRel[] = {"ON", "IN_FRONT", "behind", "screen"};
        for (const auto& j : diag) {
            ++place_stats_.pairs;
            if (j.relation == 0) ++place_stats_.on;
            else if (j.relation == 1) ++place_stats_.in_front;
            else if (j.relation == 2) ++place_stats_.behind;
            else if (j.relation == 3) ++place_stats_.screen;
            // 억제용 화면 판정 (켰을 때만): place.cpp 의 relation 3 과 같은 식(포함 비율·넓이)이되 넓이 상한은
            // Params::screen_area_ratio (0 = 없음 — 클로즈업). relation 은 그대로 둔다 → place 결과·계측은 바뀌지 않는다.
            // 판정 목록(diag)에는 overlap_front 이상 겹친 쌍이 모두 있다(screen_contained 이상이면 늘 포함).
            if (on_screen && !*on_screen && j.overlap >= place_cache_.params().screen_contained) {
                const auto* f = place_cache_.find(j.key);
                if (f && place_cache_.params().screen_classes.count(f->classId()) &&
                    (screen_area_ratio_ <= 0.0f ||
                     static_cast<float>(trk.box.area()) < screen_area_ratio_ * static_cast<float>(f->rect().area())))
                    *on_screen = true;
            }
            if (!dbg) continue;
            const auto* e = place_cache_.find(j.key);
            // 앞부분(… -> REL)은 tools/frag_stats/place_stats.py·tools/place_check 가 읽는 형식 — 뒤에만 덧붙일 것
            spdlog::debug("graph: place trk={} furn={}({}) ov={:.2f} gap={:.2f} zr={:.2f} -> {} cv={:.2f} fc={:.2f}",
                          trk.track_id, j.key, e ? cocoName(e->classId()) : "?", j.overlap, j.foot_gap, j.zr,
                          j.relation >= 0 ? kRel[j.relation] : "none", j.cover, e ? e->conf : 0.0f);
        }
        return votes;
    }

    std::vector<PlaceObject> SpatioTemporalGraph::placesAt(const PlaceHistory& h, std::uint64_t ts_ns,
                                                           bool include_now) const {
        const auto& pp = place_cache_.params();
        if (!pp.enabled) return {};
        const std::uint64_t from = ts_ns > place_majority_ns_ ? ts_ns - place_majority_ns_ : 0;
        return toPlaceObjects(h.majority(from, ts_ns, include_now, pp.majority_ratio, pp.min_window_frames), place_cache_,
                              pp.max_per_event);
    }

    std::vector<PlaceObject> SpatioTemporalGraph::placesOf(const PlaceTally& t) const {
        const auto& pp = place_cache_.params();
        if (!pp.enabled) return {};
        return toPlaceObjects(t.majority(pp.majority_ratio, pp.min_window_frames), place_cache_, pp.max_per_event);
    }

    bool SpatioTemporalGraph::resolvePending(SettleState& ss, Segment& seg, SettleResult& r) {
        if (!ss.pending) return false;
        PendingEnd& p = *ss.pending;
        const float d = dist2(seg.anchor, p.anchor);
        const float limit = 2.0f * sharedRadiusPx(std::max(seg.hRef(), p.h_ref));   // ②: 끔·f1_only 면 2 × 고정 반경
        if (d <= limit) {
            // 같은 자리 재정착 → 같은 episode 를 이어 간다: 새 Started 없음, Ended 는 나중에 한 번(총 체류).
            // since_ns 를 물려받아 Ended dwell = episode 시작 ~ 마지막 반경 내 관측 (잠깐 떠난 시간 포함).
            continueEpisode(seg, p);
            spdlog::debug("graph: episode {} continues (re-settled {:.1f}px from its anchor, limit {:.1f}px)",
                          p.episode_seq, d, limit);
            ss.pending.reset();
            ++settle_stats_.merged;
            return true;
        }
        // 다른 자리에 정착 → 그 episode 는 끝난 것. 보류했던 Ended 를 지금 낸다 (새 Started 보다 먼저).
        r.flushed_end = std::move(p.ended);
        ss.pending.reset();
        ++settle_stats_.ended_elsewhere;
        return false;
    }

    void SpatioTemporalGraph::continueEpisode(Segment& seg, const PendingEnd& p) {
        seg.loiter_fired = true;
        seg.episode_seq = p.episode_seq;
        seg.since_ns = p.since_ns;
        seg.episode_anchor = p.anchor;   // 다음 떠남·재정착도 최초 자리와 비교
        seg.place_tally.merge(p.place_tally);   // Ended 는 이어 붙인 전체 체류의 다수결
    }

    void SpatioTemporalGraph::recordCover(const Track& trk, SettleState& ss) const {
        ss.last_cover.clear();
        // 열린 episode(정착 구간이 열려 있거나 F2 보류 중)가 있는 사람 트랙만 — 그 밖에는 쓸 일이 없다
        if (trk.class_id != kPersonClass || !((ss.seg && ss.seg->loiter_fired) || ss.pending)) return;
        const float area = static_cast<float>(trk.box.area());
        if (area <= 0.0f) return;
        for (const auto& kv : tracker_.tracks()) {
            const Track& o = kv.second;
            // 관측된 사람 트랙만: 미매칭 트랙의 박스는 마지막 값으로 고정된 유령이다
            if (o.track_id == trk.track_id || o.missed_frames > 0 || o.class_id != kPersonClass) continue;
            const float inter = static_cast<float>((trk.box & o.box).area());
            if (inter <= 0.0f) continue;
            ss.last_cover.push_back(SettleState::Cover{o.track_id, inter / area, qualifiedTrack(o)});
        }
    }

    std::vector<SpatioTemporalGraph::SettleState::Cover> SpatioTemporalGraph::lastCovers(const SettleState& ss) const {
        std::vector<SettleState::Cover> out;
        const auto& tracks = tracker_.tracks();
        for (const auto& c : ss.last_cover) {
            if (c.fraction < occlusion_cover_min_) continue;
            // 자격: 그 프레임에 있었거나, 지금(소멸 판정 = 마지막 관측 + max_missed) 있다. 막 생긴 트랙이 가렸어도 그 뒤 계속
            // 보였으면 실제 사람이다. 그 사이 자격 없이 사라진 트랙(깜빡이는 오검출)은 세지 않는다.
            bool ok = c.qualified;
            if (!ok) {
                const auto it = tracks.find(c.by);
                if (it != tracks.end()) {
                    ok = qualifiedTrack(it->second);
                } else {
                    const auto st = state_.find(c.by);   // 같은 프레임에 함께 소멸 — 상태는 아직 있다
                    ok = st != state_.end() && st->second.settle.qualified;
                }
            }
            if (ok) out.push_back(c);
        }
        std::sort(out.begin(), out.end(), [](const SettleState::Cover& a, const SettleState::Cover& b) {
            return a.fraction != b.fraction ? a.fraction > b.fraction : a.by < b.by;
        });
        return out;
    }

    bool SpatioTemporalGraph::lossExitsFrame(int track_id, const EventState& st) const {
        const SettleStats keep = settle_stats_;   // checkExit(makeTransit)가 세는 계측은 실제 소멸 처리(2)에서만 남긴다
        const bool exits = checkExit(track_id, st.settle).has_value() &&
                           !fallSuppressesTransit(st.fall, st.settle.last_seen_ns);
        settle_stats_ = keep;
        return exits;
    }

    std::optional<Event> SpatioTemporalGraph::makeLossEnded(int track_id, const SettleState& ss) const {
        if (!ss.seg || !isSettleClass(ss.class_id)) return std::nullopt;
        // 시각·박스·장면 = 마지막 반경 내 관측 (F2 보류 Ended 와 같은 규칙). 마지막 관측(last_seen)으로 찍으면
        // 자리를 떠나 걸어 나간 경우 Ended 가 화면 이탈 시각이 되어 "머문 끝"보다 늦다.
        auto e = makeLoiterEnd(track_id, ss.class_id, ss.seg->last_inside_box, *ss.seg, ss.seg->last_inside_ns);
        if (!e) return std::nullopt;
        // 정체성·클래스도 같은 시점 값. 반경 내 기록이 없을 때만(inside_scene 없음) 지금 값으로 폴백 —
        // 반경 내에서 미해석(빈 값)이었다면 F2 경로처럼 빈 값 유지(떠난 뒤 해석된 이름을 머문 구간에 붙이지 않음).
        const bool have_inside = static_cast<bool>(ss.inside_scene);
        e->profile_id = have_inside ? ss.inside_profile_id : ss.profile_id;
        e->profile_known = have_inside ? ss.inside_profile_known : ss.profile_known;
        if (have_inside && ss.inside_class_id >= 0) e->class_id = ss.inside_class_id;
        e->present = companions(have_inside ? ss.inside_scene : ss.last_scene, track_id);
        return e;
    }

    void SpatioTemporalGraph::holdOccludedLosses(std::uint64_t ts_ns) {
        if (occlusion_cover_min_ <= 0.0f || loiter_merge_ns_ == 0) return;
        const auto& tracks = tracker_.tracks();
        std::vector<int> lost;   // track_id 순 — unordered_map 순회 순서가 보류 목록 순서를 정하지 않게
        for (const auto& kv : state_)
            if (tracks.find(kv.first) == tracks.end()) lost.push_back(kv.first);
        std::sort(lost.begin(), lost.end());
        for (const int id : lost) {
            EventState& st = state_[id];
            SettleState& ss = st.settle;
            // 열린 episode: 정착 구간이 열려 있거나(open), 떠남이 확정돼 F2 보류 중(아직 ENDED 가 안 나감).
            const bool open = ss.seg && ss.seg->loiter_fired && isSettleClass(ss.class_id);
            if (!open && !ss.pending) continue;
            const int ep_class = open ? (ss.inside_scene && ss.inside_class_id >= 0 ? ss.inside_class_id : ss.class_id)
                                      : ss.pending->ended.class_id;
            if (ep_class != kPersonClass) continue;
            const auto covers = lastCovers(ss);   // 자격 있음 + 덮임 ≥ occlusion_cover_min, 덮임 큰 순
            if (covers.empty()) continue;
            const float cover = covers.front().fraction;
            const int by = covers.front().by;
            // 보류 시간의 기준: 열린 구간 = 마지막 관측, F2 보류 = 그 보류가 열린 때(떠남 확정) → 늦는 상한이 F2 와 같다.
            const std::uint64_t opened_ns = open ? ss.last_seen_ns : ss.pending->opened_ns;
            if (elapsed(ts_ns, opened_ns) >= loiter_merge_ns_) continue;   // 기다릴 시간이 남지 않음
            // 좌·우 변으로 나가며 사라졌다(아래 2) 가 ExitedFrame 을 낸다) → 떠난 증거가 있으니 보류하지 않는다.
            if (lossExitsFrame(id, st)) continue;

            OccludedHold h;
            if (open) {
                auto e = makeLossEnded(id, ss);
                if (!e) continue;
                const Segment& seg = *ss.seg;
                h.pend = PendingEnd{std::move(*e), seg.episode_anchor, seg.episode_seq, seg.since_ns, opened_ns,
                                    seg.place_tally, seg.hRef()};
                ss.seg->loiter_fired = false;   // 이 episode 는 보류로 옮겼다 → 2) 의 소멸 처리는 Ended 를 내지 않는다
            } else {
                h.pend = std::move(*ss.pending);
                ss.pending.reset();
            }
            h.track_id = id;
            h.last_seen_ns = ss.last_seen_ns;
            h.cover = cover;
            h.cover_by = by;
            // 가린 트랙들: 가려진 트랙의 마지막 관측 프레임에 보였다. 그 뒤의 행방은 trackOccluders 가 채운다(이 프레임 포함).
            for (const auto& c : covers) {
                OccludedHold::Occluder o;
                o.track_id = c.by;
                o.last_seen_ns = ss.last_seen_ns;
                h.occluders.push_back(std::move(o));
            }
            spdlog::debug("graph: Loitering episode {} held: trk {} lost with {:.2f} of its last box covered by trk {} "
                          "({}; ENDED waits up to {:.1f}s more for a new person track at its place)",
                          h.pend.episode_seq, id, cover, by, open ? "segment open" : "leave pending",
                          (loiter_merge_ns_ - elapsed(ts_ns, opened_ns)) / 1e9);
            occluded_.push_back(std::move(h));
            ++settle_stats_.occlusion_held;
        }
    }

    void SpatioTemporalGraph::trackOccluders(std::uint64_t ts_ns) {
        const auto& tracks = tracker_.tracks();
        for (auto& h : occluded_) {
            for (auto& o : h.occluders) {
                if (o.gone) continue;
                // 마지막 관측: 지난 프레임까지는 트랙 상태의 값(보류가 생기기 전 — 가려진 트랙의 마지막 관측과 소멸 판정 사이 — 의
                // 관측도 여기 들어 있다), 이번 프레임은 트랙별 판정(1) 전이라 tracker 에서 본다. 미관측(얼린 박스)은 본 것이 아니다.
                const auto st = state_.find(o.track_id);
                if (st != state_.end()) o.last_seen_ns = std::max(o.last_seen_ns, st->second.settle.last_seen_ns);
                const auto it = tracks.find(o.track_id);
                if (it != tracks.end()) {
                    if (it->second.missed_frames == 0) o.last_seen_ns = ts_ns;
                    o.profile_id = it->second.profile_id;
                    continue;
                }
                // 이번 프레임에 소멸(상태는 2) 에서 지워지기 전) → 여기서 굳힌다: 좌·우 변으로 나갔는가, 제자리에서 사라졌는가
                o.gone = true;
                if (st == state_.end()) continue;   // 방어: 상태 없음 = 나갔다고 볼 근거 없음
                o.exited = lossExitsFrame(o.track_id, st->second);
            }
        }
    }

    SpatioTemporalGraph::OcclusionVerdict SpatioTemporalGraph::occlusionVerdict(const OccludedHold& h, const Track& trk,
                                                                                const char*& why) const {
        // ---- (a′) Re-ID 증거: episode 의 프로필이면 이어받고, 다른 기존 프로필이면 막는다. 새로 만든 unknown 은 증거 아님 ----
        const std::string& episode_id = h.pend.ended.profile_id;
        const std::string& id = trk.profile_id;
        if (!id.empty()) {
            if (id == episode_id) {
                why = "re-identified as the episode's profile";
                return OcclusionVerdict::Carry;
            }
            const auto fresh = fresh_unknown_.find(trk.track_id);
            if (fresh == fresh_unknown_.end() || fresh->second != id) {   // 기존 프로필로 해석됨
                for (const auto& o : h.occluders)
                    if (o.profile_id == id) {
                        why = "re-identified as the occluder's profile";
                        return OcclusionVerdict::Refuse;
                    }
                if (!episode_id.empty()) {
                    why = "re-identified as another existing profile";
                    return OcclusionVerdict::Refuse;
                }
            }
        }
        // ---- (c) 소거: 가린 트랙이 모두 설명되는가 (새 트랙이 생긴 뒤에도 관측됨, 또는 좌·우 변으로 나감) ----
        bool vanished = false, unknown = false;
        for (const auto& o : h.occluders) {
            if (o.exited || o.last_seen_ns >= trk.first_seen_ns) continue;
            (o.gone ? vanished : unknown) = true;   // 제자리에서 사라짐 / 아직 미관측인 채 살아 있음(행방 미정)
        }
        if (!vanished && !unknown) {
            why = "occluder accounted for";
            return OcclusionVerdict::Carry;
        }
        why = vanished ? "the occluder vanished in place and the new track is not re-identified as the episode's profile"
                       : "the occluder has not been seen since the new track appeared";
        return OcclusionVerdict::Wait;
    }

    bool SpatioTemporalGraph::adoptOccluded(const Track& trk, Segment& seg, std::uint64_t ts_ns, bool final) {
        if (trk.class_id != kPersonClass) return false;
        // 후보 = 이 트랙이 "새 트랙"이고 이 구간이 그 자리인 보류. 가까운 자리부터, 같으면 오래된 episode 부터 본다
        // (보류 목록의 순서가 결과를 정하지 않게).
        struct Candidate {
            float d, limit;
            std::uint64_t episode_seq;
        };
        std::vector<Candidate> cands;
        for (const OccludedHold& h : occluded_) {
            // 새 트랙만: 옛 트랙의 마지막 관측 뒤에 생김. 가린 트랙과 그때 화면에 있던 트랙은 여기서 빠진다
            // (가린 트랙은 그 프레임에 관측됐으므로 항상 더 일찍 생겼다).
            if (trk.first_seen_ns <= h.last_seen_ns || trk.track_id == h.track_id) continue;
            // 같은 자리 = F2 와 같은 식: episode 의 최초 자리에서 2D 반경 ×2 안 (②: 끔·f1_only 면 2 × 고정 반경)
            const float d = dist2(seg.anchor, h.pend.anchor);
            const float limit = 2.0f * sharedRadiusPx(std::max(seg.hRef(), h.pend.h_ref));
            if (d <= limit) cands.push_back(Candidate{d, limit, h.pend.episode_seq});
        }
        std::sort(cands.begin(), cands.end(), [](const Candidate& a, const Candidate& b) {
            return a.d != b.d ? a.d < b.d : a.episode_seq < b.episode_seq;
        });
        for (const Candidate& c : cands) {
            const auto it = std::find_if(occluded_.begin(), occluded_.end(), [&c](const OccludedHold& h) {
                return h.pend.episode_seq == c.episode_seq;
            });
            if (it == occluded_.end()) continue;
            const char* why = "";
            const OcclusionVerdict v = occlusionVerdict(*it, trk, why);
            // 가장 가까운 자리가 아직 정해지지 않았다 → 기다린다(먼 쪽을 먼저 가져가지 않는다). 마지막 프레임이면 아래에서 닫는다.
            if (v == OcclusionVerdict::Wait && !final) return false;
            if (v == OcclusionVerdict::Carry) {
                continueEpisode(seg, it->pend);
                // 이어받은 뒤의 정체성은 이 트랙 자신의 값이다(미해석이면 빈 값 — episode 의 이름을 붙이지 않는다).
                spdlog::info("graph: Loitering episode {} carried over: trk {} -> trk {} (cover {:.2f} by trk {}, gap {:.2f}s "
                             "since its last observation, new track born +{:.2f}s, settled {:.1f}px from the episode "
                             "anchor, limit {:.1f}px; {})",
                             it->pend.episode_seq, it->track_id, trk.track_id, it->cover, it->cover_by,
                             elapsed(ts_ns, it->last_seen_ns) / 1e9, elapsed(trk.first_seen_ns, it->last_seen_ns) / 1e9,
                             c.d, c.limit, why);
                occluded_.erase(it);
                ++settle_stats_.occlusion_carried;
                return true;
            }
            // 이어받지 않는다: 보류를 닫고 ENDED 를 원래 시각(마지막 반경 내 관측)으로 낸다. 이 트랙은 자기 STARTED 를 낸다.
            spdlog::info("graph: Loitering episode {} not carried over: trk {} -> trk {} refused (cover {:.2f} by trk {}, "
                         "gap {:.2f}s since its last observation, new track born +{:.2f}s, settled {:.1f}px from the "
                         "episode anchor; {}) -> ENDED",
                         it->pend.episode_seq, it->track_id, trk.track_id, it->cover, it->cover_by,
                         elapsed(ts_ns, it->last_seen_ns) / 1e9, elapsed(trk.first_seen_ns, it->last_seen_ns) / 1e9, c.d,
                         why);
            occlusion_closed_.push_back(std::move(it->pend.ended));
            occluded_.erase(it);
            ++settle_stats_.occlusion_refused;
        }
        return false;
    }

    std::optional<Event> SpatioTemporalGraph::checkExit(int track_id,
                                                        const SettleState& ss) const {
        if (!ss.seg || !isSettleClass(ss.class_id)) return std::nullopt;

        // 프레임 이탈 = 마지막 관측 box 가 경계 접촉 (+ 트랙 소멸 = 호출 시점).
        // 경계가 아닌 곳에서 사라짐(가림/미검출/문 안으로)은 Transit 아님.
        // 경계 = 기본은 좌·우 변만(exit_edges_lr): 위·아래 변에만 닿은 소멸은 경계 밖 소멸과 같다.
        if (!atExitEdge(ss.last_box)) return std::nullopt;
        // 잠깐 보인 트랙(끝내 자격 없음)은 이탈의 주체가 아니다 — 0.1 s 짜리 조각 트랙이 "나갔다"가 되지 않게.
        if (!ss.qualified) return std::nullopt;

        // A: 마지막 구간이 정착 상태였거나 입장 구간이면 그 구간 자체,
        //    아니면(이동 중 이탈) 보존된 A.
        std::optional<Loc> a;
        std::uint64_t left_ns = 0;   // 출발 = A 구간의 마지막 반경 내 관측
        if (ss.seg->settled || ss.first_segment) {
            a = ss.seg->loc();
            left_ns = ss.seg->last_inside_ns;
        } else {
            a = ss.origin;
            left_ns = ss.origin_left_ns;
        }
        if (!a) return std::nullopt;

        auto d = makeTransit(*a, ss.lastLoc(), TransitEnd::ExitedFrame);
        if (!d) return std::nullopt;
        // 시각 = 출발 − lead_transit_depart (나가는 움직임의 시작부터 보이게), 마지막 관측 − transit_back_max 보다 이르지 않게.
        // judged_ns = 마지막 관측: 클립 끝 = 그 + POST, 지금(소멸 판정) 프레임은 주체가 없어 keyframe 을 싣지 않는다.
        // 순서(감수): 같은 트랙의 트랙 소멸 Loitering ENDED(마지막 반경 내 관측 = 출발)보다 wall_time 상 lead 만큼 앞선다.
        Event e = Event::transit(track_id, ss.class_id, ss.last_box, transitTimeNs(left_ns, ss.last_seen_ns), *d);
        e.judged_ns = ss.last_seen_ns;
        e.profile_id = ss.profile_id;
        e.profile_known = ss.profile_known;
        return e;
    }

    std::optional<Event> SpatioTemporalGraph::makeLoiterEnd(
        int track_id, int class_id, const cv::Rect& box,
        const Segment& seg, std::uint64_t ts_ns) const {
        if (!seg.loiter_fired) return std::nullopt;
        LoiteringData d;
        d.phase = LoiterPhase::Ended;
        d.episode_seq = seg.episode_seq;
        d.episode_start_ns = seg.since_ns;
        // 총 체류 = 마지막 반경 내 관측까지. 떠남 대기(loiter_leave) 시간은 빼야
        // "머문 시간"이 히스테리시스 설정값만큼 부풀지 않는다.
        d.dwell_sec = static_cast<float>(elapsed(seg.last_inside_ns, seg.since_ns)) / 1e9f;
        // anchor 는 Started 와 같은 규칙(구간 평활 3D median, 없으면 2D 기준점).
        // 구간 전체 표본이라 Started 때보다 정지 위치에 더 수렴한 값이다.
        if (const auto p = seg.pos3d()) {
            d.anchor = toCv(*p);
            d.metric_3d = true;
        }
        else {
            d.anchor = cv::Point3f(seg.anchor.x, seg.anchor.y, 0.0f);
            d.metric_3d = false;
        }
        Event e = Event::loitering(track_id, class_id, box, ts_ns, d);
        e.places = placesOf(seg.place_tally);   // 체류 구간 다수결 (마지막 반경 내까지 — 반경 밖은 누계에 안 들어감)
        return e;
    }

    namespace {
        // 진단 로그용: 박스가 닿은 프레임 변(2px 안). 없으면 "none".
        std::string touchedEdges(const cv::Rect& b, int frame_w, int frame_h) {
            constexpr int kEdgePx = 2;
            std::string edges;
            if (b.x <= kEdgePx) edges += 'L';
            if (b.y <= kEdgePx) edges += 'T';
            if (b.x + b.width >= frame_w - kEdgePx) edges += 'R';
            if (b.y + b.height >= frame_h - kEdgePx) edges += 'B';
            return edges.empty() ? std::string("none") : edges;
        }
    }

    // 너무 빠른 전이로 거절한 Fall 의 통계·진단 로그. 통계는 직립 표본당 한 번(같은 표본은 누워 있는 내내 매 프레임 다시
    // 거절된다), info 로그는 거기에 더해 트랙당 1 s 에 한 줄(직립↔넘어짐을 오가는 흔들림이 로그를 채우지 않게 — 나머지는 debug).
    void SpatioTemporalGraph::logFallRejected(const Track& trk, FallState& fs, const FallSample& upright,
                                              std::uint64_t ts_ns, std::uint64_t gate_ns, float aspect,
                                              float descent) {
        if (fs.reject_logged && fs.rejected_upright_ns == upright.ts_ns) return;   // 이 직립 표본은 이미 셈
        fs.rejected_upright_ns = upright.ts_ns;
        ++settle_stats_.fall_too_fast;
        const bool quiet = fs.reject_logged && ts_ns >= fs.reject_logged_ns &&
                           ts_ns - fs.reject_logged_ns < 1'000'000'000ULL;
        const auto n_upright = std::count_if(fs.hist.begin(), fs.hist.end(), [&](const FallSample& h) {
            return h.aspect >= fall_aspect_standing_;
        });
        spdlog::log(quiet ? spdlog::level::debug : spdlog::level::info,
                    "graph: Fall rejected trk={} transition={:.2f}s < {:.2f}s aspect {:.2f} -> {:.2f} descent={:.3f} "
                    "box={}x{}+{}+{} of {}x{} edges={} upright={}/{}",
                    trk.track_id, static_cast<float>(gate_ns) / 1e9f, static_cast<float>(fall_transition_min_ns_) / 1e9f,
                    upright.aspect, aspect, descent, trk.box.width, trk.box.height, trk.box.x, trk.box.y, frame_width_,
                    frame_height_, touchedEdges(trk.box, frame_width_, frame_height_), n_upright, fs.hist.size());
        if (!quiet) fs.reject_logged_ns = ts_ns;
        fs.reject_logged = true;
    }

    std::optional<Event> SpatioTemporalGraph::checkFall(
        const Track& trk, FallState& fs, std::uint64_t ts_ns) {
        if (trk.box.width <= 0 || trk.box.height <= 0) return std::nullopt;

        const float aspect = static_cast<float>(trk.box.height) /
                             static_cast<float>(trk.box.width);
        const float cy = trk.box.y + trk.box.height * 0.5f;

        // window 밖 표본 제거. ts 역전(join nearest) 시 언더플로 방어:
        // 현재보다 미래 시각 표본은 오래된 것으로 보지 않고 남긴다.
        while (!fs.hist.empty()) {
            const std::uint64_t t0 = fs.hist.front().ts_ns;
            if (ts_ns > t0 && ts_ns - t0 > fall_window_ns_) fs.hist.pop_front();
            else break;
        }

        std::optional<Event> ev;

        if (fs.fired) {
            // 같은 낙하로 재발생 금지. 다시 서면(aspect 회복) 에피소드 종료.
            if (aspect >= fall_aspect_standing_) fs.fired = false;
        }
        else if (aspect <= fall_aspect_fallen_) {
            // window 안에서 "서 있던" 가장 최근 표본 → transition 최소로 측정.
            // first_fallen_ns = 그 직립 표본 뒤 첫 넘어짐 표본의 시각(hist 에 없으면 이번 프레임). 전이 최소 시간은 이 값으로
            // 잰다 — 누워 있는 동안 늘지 않아야 빠른 전이가 몇 프레임 뒤에 따라 나가지 않는다(Params::fall_transition_min_sec).
            std::uint64_t first_fallen_ns = ts_ns;
            for (auto it = fs.hist.rbegin(); it != fs.hist.rend(); ++it) {
                if (it->aspect < fall_aspect_standing_) {
                    if (it->aspect <= fall_aspect_fallen_) first_fallen_ns = it->ts_ns;
                    continue;
                }

                const float descent = (cy - it->cy) /
                                      static_cast<float>(frame_height_);
                if (descent < fall_descent_min_) break; // 최근 직립 표본 기준 미달 → 낙하 아님

                // 전이 최소 시간: 직립 → 첫 넘어짐이 너무 빠르면 박스 흔들림 → Fall 아님. fired 는 세우지 않는다(다시 서서
                // 보통 속도로 넘어지면 나간다). ts 역전(first_fallen < 직립)은 0 으로 본다.
                const std::uint64_t gate_ns = first_fallen_ns >= it->ts_ns ? first_fallen_ns - it->ts_ns : 0;
                if (fall_transition_min_ns_ > 0 && gate_ns < fall_transition_min_ns_) {
                    logFallRejected(trk, fs, *it, ts_ns, gate_ns, aspect, descent);
                    break;
                }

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
                // 시각 = 판정 − (window + lead_fall): 판정 window 의 시작보다 여유만큼 앞(고정 간격 — transition_sec 와
                // 무관해 마커 위치가 늘 같다). box 는 판정 프레임.
                ev = Event::fall(trk.track_id, trk.class_id, trk.box, backFrom(ts_ns, fall_window_ns_ + lead_fall_ns_), d);
                ev->judged_ns = ts_ns;
                fs.fired = true;
                fs.fired_ns = ts_ns;
                {
                    // 진단: 판정 근거 한 줄(동작과 무관). 가까이 선 사람의 잘린 박스가 종횡비를 뒤집는 경우를 로그로 가려낸다.
                    // edges = 판정 박스가 닿은 프레임 변(2px 안), upright = window 안의 직립 표본 수 / 전체 표본 수.
                    const std::string edges = touchedEdges(trk.box, frame_width_, frame_height_);
                    const auto upright = std::count_if(fs.hist.begin(), fs.hist.end(), [&](const FallSample& h) {
                        return h.aspect >= fall_aspect_standing_;
                    });
                    spdlog::info("graph: Fall judged trk={} aspect {:.2f} -> {:.2f} descent={:.3f} transition={:.2f}s "
                                 "Z {:.2f} -> {:.2f} depth_confirmed={} box={}x{}+{}+{} of {}x{} edges={} upright={}/{}",
                                 trk.track_id, d.aspect_before, d.aspect_after, d.descent_ratio, d.transition_sec,
                                 it->has_position ? it->position.z : -1.0f, trk.has_position ? trk.position.z : -1.0f,
                                 d.depth_confirmed, trk.box.width, trk.box.height, trk.box.x, trk.box.y, frame_width_,
                                 frame_height_, edges, upright, fs.hist.size());
                }
                break;
            }
        }

        fs.hist.push_back(FallSample{ts_ns, aspect, cy,
                                          trk.has_position, trk.position});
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

    Event Event::unknown(int track_id, int class_id, cv::Rect box,
                         std::uint64_t ts_ns, UnknownData d) {
        Event e;
        e.type = EventType::UnknownDetected;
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
            os << "track " << e.track_id << " (class " << e.class_id;
            // 정체성이 해석된 트랙이면 태그에 실어 "누가" 검색이 되게 한다 (REQ-03 연결)
            if (!e.profile_id.empty())
                os << ", " << (e.profile_known ? "profile " : "unknown profile ") << e.profile_id;
            os << ")";
            return os.str();
        }
    }

    std::string describe(const Event& e) {
        std::ostringstream os;
        os << track_prefix(e) << std::fixed << std::setprecision(1);

        switch (e.type) {
        case EventType::Loitering: {
            const auto& d = std::get<LoiteringData>(e.payload);
            // Started 문장은 기존과 동일(서버 임베딩 분포 유지). Ended 는 떠남을 문장으로 구분.
            // 관측 단절로 닫힌 Ended 는 "떠났다"가 아니다 → 검색("언제 나갔어?")에서 떠남으로 잡히지 않게 구분.
            if (d.phase == LoiterPhase::Ended && d.observation_cut)
                os << " was loitering " << d.dwell_sec << "s+ when camera input stopped, at ";
            else if (d.phase == LoiterPhase::Ended)
                os << " left after loitering " << d.dwell_sec << "s at ";
            else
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
        case EventType::UnknownDetected: {
            const auto& d = std::get<UnknownData>(e.payload);
            os << " first seen: new unregistered person";
            if (!d.best_profile_id.empty())
                os << " (closest " << d.best_profile_id << " " << std::setprecision(2)
                   << d.best_score << ")";
            break;
        }
        }
        os << describePlaces(e.places);   // " on couch" / " in front of tv" (비면 아무것도 안 붙음)

        return os.str();
    }
}