#include "graph/object_tracker.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

namespace edge::graph {
    namespace {
        float iou(const cv::Rect& a, const cv::Rect& b) {
            const int x1 = std::max(a.x, b.x);
            const int y1 = std::max(a.y, b.y);
            const int x2 = std::min(a.x + a.width,  b.x + b.width);
            const int y2 = std::min(a.y + a.height, b.y + b.height);

            const int iw = x2 - x1;
            const int ih = y2 - y1;
            if (iw <= 0 || ih <= 0) return 0.0f;  // 안 겹침

            const float inter = static_cast<float>(iw) * static_cast<float>(ih);
            const float area_a =
                static_cast<float>(a.width) * static_cast<float>(a.height);
            const float area_b =
                static_cast<float>(b.width) * static_cast<float>(b.height);
            const float uni = area_a + area_b - inter;
            if (uni <= 0.0f) return 0.0f;  // 빈 박스 방어

            return inter / uni;
        }

        cv::Point2f center(const cv::Rect& r) {
            return {static_cast<float>(r.x) + 0.5f * static_cast<float>(r.width),
                    static_cast<float>(r.y) + 0.5f * static_cast<float>(r.height)};
        }
    }

    ObjectTracker::ObjectTracker(Params params) : params_(std::move(params)) {}

    int ObjectTracker::classGroup(int class_id) const {
        if (params_.class_groups.empty()) return 0;              // 게이트 끔 — 전부 같은 그룹
        for (std::size_t i = 0; i < params_.class_groups.size(); ++i)
            if (params_.class_groups[i].count(class_id)) return static_cast<int>(i);
        if (params_.gate_classes.count(class_id))                // 그룹에 없는 대상 클래스 = 단독
            return 1000 + class_id;
        return -1;                                               // 비대상(가구 등) = '기타' 한 그룹
    }

    void ObjectTracker::update(std::vector<inference::Detection>& dets,
                               std::uint64_t ts_ns) {
        // 활성 트랙 id 를 정렬해 고정 순서로 다룬다.
        // (unordered_map 순회는 비결정적 → 매칭 결과 재현성 확보)
        std::vector<int> track_ids;
        track_ids.reserve(tracks_.size());
        for (const auto& kv : tracks_) track_ids.push_back(kv.first);
        std::sort(track_ids.begin(), track_ids.end());

        const int n_tracks = static_cast<int>(track_ids.size());
        const int n_dets   = static_cast<int>(dets.size());

        std::vector<bool> track_used(n_tracks, false);
        std::vector<bool> det_used(n_dets, false);

        // ---- 1) 임계 이상 IoU 쌍 후보 수집 ----
        struct Pair { float iou; int ti; int di; };
        std::vector<Pair> candidates;
        candidates.reserve(static_cast<std::size_t>(n_tracks) * n_dets);

        // 검출 그룹은 한 번만 계산 (게이트 꺼짐 = 전부 0)
        std::vector<int> det_group(n_dets);
        for (int di = 0; di < n_dets; ++di) det_group[di] = classGroup(dets[di].class_id);

        for (int ti = 0; ti < n_tracks; ++ti) {
            const Track& trk = tracks_.at(track_ids[ti]);
            const int trk_group = classGroup(trk.class_id);
            for (int di = 0; di < n_dets; ++di) {
                if (det_group[di] != trk_group) continue;   // 클래스 게이트 (Params::class_groups)
                const float v = iou(trk.box, dets[di].box);
                if (v >= params_.iou_thresh) {
                    candidates.push_back({v, ti, di});
                }
            }
        }

        // ---- 2) IoU 내림차순 greedy 매칭 ----
        std::sort(candidates.begin(), candidates.end(),
                  [](const Pair& l, const Pair& r) { return l.iou > r.iou; });

        // 측정 전용 (log_class_switch): 판정에는 쓰지 않는다
        const bool measure = params_.log_class_switch;
        std::vector<SwitchRec> switches;
        // 측정 전용 (log_boxes): 매칭 IoU 기록. 판정에는 쓰지 않는다
        const bool boxes = params_.log_boxes;
        std::vector<float> match_iou;
        if (boxes) match_iou.assign(n_tracks, -1.0f);

        // 관측 누적(Track::seen_ns)에 더할 간격 = 직전 처리 프레임과의 간격. 첫 프레임·ts 역전은 0.
        // 상한 0.5 s: 입력 정지·긴 프레임 공백을 관측 시간으로 세지 않는다(2 fps 미만이면 프레임당 0.5 s 만 쌓임).
        constexpr std::uint64_t kSeenStepMaxNs = 500'000'000ULL;
        const std::uint64_t seen_dt_ns = (prev_frame_ts_ns_ != 0 && ts_ns > prev_frame_ts_ns_)
                                             ? std::min(ts_ns - prev_frame_ts_ns_, kSeenStepMaxNs)
                                             : 0;

        for (const Pair& c : candidates) {
            if (track_used[c.ti] || det_used[c.di]) continue;  // 이미 점유
            track_used[c.ti] = true;
            det_used[c.di]   = true;
            if (boxes) match_iou[c.ti] = c.iou;

            Track& trk = tracks_.at(track_ids[c.ti]);
            inference::Detection& det = dets[c.di];

            if (measure && trk.class_id != det.class_id)
                switches.push_back({c.di, trk.track_id, trk.class_id, det.class_id, c.iou,
                                    trk.box, det.box, trk.hits, trk.profile_id});

            trk.box           = det.box;
            trk.class_id      = det.class_id;
            trk.confidence    = det.confidence;
            trk.position      = det.position;
            trk.has_position  = det.has_position;
            trk.last_seen_ns  = ts_ns;
            trk.seen_ns      += seen_dt_ns;   // 미관측 뒤 다시 잡힌 프레임도 프레임 간격만 (공백은 안 더함)
            trk.hits         += 1;
            trk.missed_frames = 0;

            det.track_id = trk.track_id;  // 결과 전달(in-place)
        }

        // ---- 3) 미매칭 detection → 새 트랙 ----
        const int first_new_id = next_id_;   // 이 값 이상 = 이번 프레임에 생긴 트랙 (측정 로그용)
        for (int di = 0; di < n_dets; ++di) {
            if (det_used[di]) continue;
            inference::Detection& det = dets[di];

            Track trk;
            trk.track_id      = next_id_++;
            trk.state         = TrackState::Pending;
            trk.box           = det.box;
            trk.class_id      = det.class_id;
            trk.confidence    = det.confidence;
            trk.position      = det.position;
            trk.has_position  = det.has_position;
            trk.first_seen_ns = ts_ns;
            trk.last_seen_ns  = ts_ns;
            trk.seen_ns       = 0;
            trk.hits          = 1;
            trk.missed_frames = 0;

            det.track_id = trk.track_id;
            tracks_.emplace(trk.track_id, std::move(trk));
        }

        // 측정 전용: prune 전에 쓴다 (새 트랙의 "가장 가까운 미매칭 트랙" 후보에 곧 지워질 트랙도 들어가게)
        if (boxes) logBoxes(track_ids, track_used, match_iou, dets, first_new_id, ts_ns);

        // ---- 4) 미매칭 트랙 → missed++ , 마지막 매칭에서 max_missed_sec 를 넘으면 prune ----
        // track_ids 는 루프 시작 시점 스냅샷이라, 3) 에서 새로 만든 트랙은
        // 여기 포함되지 않음(방금 생성된 트랙을 곧장 missed 처리하지 않음).
        // 시간 기준: 처리율(프레임 간격)과 무관하게 같은 시간 동안 트랙을 유지한다.
        const auto max_missed_ns =
            static_cast<std::uint64_t>(std::max(0.0f, params_.max_missed_sec) * 1e9f);
        for (int ti = 0; ti < n_tracks; ++ti) {
            if (track_used[ti]) continue;
            Track& trk = tracks_.at(track_ids[ti]);
            trk.missed_frames += 1;
            if (ts_ns > trk.last_seen_ns && ts_ns - trk.last_seen_ns > max_missed_ns) {
                if (boxes && boxLogged(trk.class_id) && takeBoxLine())
                    spdlog::info("trkbox: prune ts={} id={} c={} last={},{},{},{} hits={} age={} seen={} since={}",
                                 ts_ns / 1'000'000ULL, trk.track_id, trk.class_id, trk.box.x, trk.box.y,
                                 trk.box.width, trk.box.height, trk.hits,
                                 (trk.last_seen_ns - trk.first_seen_ns) / 1'000'000ULL,
                                 trk.seen_ns / 1'000'000ULL,
                                 (ts_ns - trk.last_seen_ns) / 1'000'000ULL);
                tracks_.erase(track_ids[ti]);
            }
        }

        if (measure) {
            ++switch_stats_.frames;
            countCrossClassOverlaps(dets);
            if (!switches.empty()) logClassSwitches(switches, dets, first_new_id, ts_ns);
        }

        prev_frame_ts_ns_ = ts_ns;   // update 의 유일한 종료 지점 (중간 return 없음)
    }

    void ObjectTracker::clear() {
        if (params_.log_boxes && !tracks_.empty() && takeBoxLine())
            spdlog::info("trkbox: clear n={}", tracks_.size());   // 관측 단절 — prune 줄 없이 전부 사라짐
        tracks_.clear();
        prev_frame_ts_ns_ = 0;   // 단절 뒤 첫 프레임의 간격은 0 (단절 구간을 관측 시간에 넣지 않음)
    }

    bool ObjectTracker::takeBoxLine() {
        const long long cap = std::max(0, params_.log_boxes_max);
        if (box_lines_ < cap) {
            ++box_lines_;
            return true;
        }
        if (!box_capped_) {
            box_capped_ = true;
            spdlog::warn("tracker: box log capped at {} lines (TRACKER_LOG_BOXES_MAX)", cap);
        }
        return false;
    }

    void ObjectTracker::logBoxes(const std::vector<int>& track_ids, const std::vector<bool>& track_used,
                                 const std::vector<float>& match_iou,
                                 const std::vector<inference::Detection>& dets, int first_new_id,
                                 std::uint64_t ts_ns) {
        const unsigned long long ms = ts_ns / 1'000'000ULL;
        // 매칭된 기존 트랙 (id 순 — track_ids 가 정렬돼 있음)
        for (std::size_t ti = 0; ti < track_ids.size(); ++ti) {
            if (!track_used[ti]) continue;
            const Track& trk = tracks_.at(track_ids[ti]);
            if (!boxLogged(trk.class_id) || !takeBoxLine()) continue;
            spdlog::info("trkbox: ts={} id={} c={} b={},{},{},{} cf={:.2f} h={} iou={:.2f}", ms, trk.track_id,
                         trk.class_id, trk.box.x, trk.box.y, trk.box.width, trk.box.height, trk.confidence,
                         trk.hits, match_iou[ti]);
        }
        // 이번 프레임에 생긴 트랙: 왜 기존 트랙에 못 붙었나의 단서
        //  near = 같은 그룹의 미매칭(이번에 못 찾은) 기존 트랙 중 중심 거리 / 그 트랙 박스 높이 가 최소인 것
        //         (iou = 그 트랙의 멈춘 박스와의 IoU, dt = 그 트랙을 마지막으로 본 뒤 지난 ms)
        //  dup  = 같은 그룹의 매칭된 기존 트랙 중 IoU 최대 — 같은 사람에게 박스가 하나 더 생긴 경우
        for (const auto& det : dets) {
            if (det.track_id < first_new_id || !boxLogged(det.class_id)) continue;
            const int g = classGroup(det.class_id);
            const cv::Point2f c = center(det.box);
            int nb = -1, dup = -1;
            float near_cd = 0.0f, near_iou = 0.0f, dup_iou = 0.0f;
            unsigned long long near_dt = 0;
            for (std::size_t ti = 0; ti < track_ids.size(); ++ti) {
                const Track& trk = tracks_.at(track_ids[ti]);
                if (classGroup(trk.class_id) != g) continue;
                if (track_used[ti]) {
                    const float v = iou(trk.box, det.box);
                    if (v > dup_iou) {
                        dup = trk.track_id;
                        dup_iou = v;
                    }
                    continue;
                }
                const cv::Point2f tc = center(trk.box);
                const float cd = std::hypot(tc.x - c.x, tc.y - c.y) /
                                 static_cast<float>(std::max(1, trk.box.height));
                if (nb < 0 || cd < near_cd) {
                    nb = trk.track_id;
                    near_cd = cd;
                    near_iou = iou(trk.box, det.box);
                    near_dt = ts_ns > trk.last_seen_ns ? (ts_ns - trk.last_seen_ns) / 1'000'000ULL : 0;
                }
            }
            if (!takeBoxLine()) continue;
            spdlog::info("trkbox: spawn ts={} id={} c={} b={},{},{},{} cf={:.2f} near={} near_iou={:.2f} "
                         "near_cd={:.2f} near_dt={} dup={} dup_iou={:.2f}",
                         ms, det.track_id, det.class_id, det.box.x, det.box.y, det.box.width, det.box.height,
                         det.confidence, nb < 0 ? std::string("-") : std::to_string(nb), near_iou, near_cd,
                         near_dt, dup < 0 ? std::string("-") : std::to_string(dup), dup_iou);
        }
    }

    void ObjectTracker::countCrossClassOverlaps(const std::vector<inference::Detection>& dets) {
        // 클래스별 NMS 라 같은 물체에 person·dog 박스가 동시에 남을 수 있다 → 그 빈도.
        long long pairs = 0;
        for (std::size_t i = 0; i < dets.size(); ++i) {
            for (std::size_t j = i + 1; j < dets.size(); ++j) {
                if (dets[i].class_id == dets[j].class_id) continue;
                if (iou(dets[i].box, dets[j].box) < kDupIou) continue;
                ++pairs;
                const auto key = std::minmax(dets[i].class_id, dets[j].class_id);
                ++switch_stats_.dup_by_class[{key.first, key.second}];
            }
        }
        if (pairs > 0) {
            ++switch_stats_.dup_frames;
            switch_stats_.dup_pairs += pairs;
        }
    }

    void ObjectTracker::logClassSwitches(const std::vector<SwitchRec>& recs,
                                         const std::vector<inference::Detection>& dets,
                                         int first_new_id, std::uint64_t ts_ns) {
        auto rect = [](const cv::Rect& r) {
            return fmt::format("[{},{},{},{}]", r.x, r.y, r.width, r.height);
        };
        for (const SwitchRec& s : recs) {
            const long long n = ++switch_stats_.switches;
            ++switch_stats_.switch_by_class[{s.prev_class, s.new_class}];

            const int max_lines = std::max(0, params_.log_class_switch_max);
            if (n > max_lines) {
                if (n == max_lines + 1)
                    spdlog::warn("tracker: class switch line log capped at {} (totals every 1000)", max_lines);
                else if (n % 1000 == 0)
                    spdlog::info("tracker: class switches so far {} (frames {}, tracks {})",
                                 n, switch_stats_.frames, next_id_);
                continue;
            }

            // 이전 클래스의 다른 검출이 같은 프레임에 남아 있나 — 이전 box(원래 물체 자리)·새 box(지금 물체) 와의 IoU.
            //  nms-dup   : 새 box 와 거의 같은 이전 클래스 검출 → 같은 물체에 두 라벨, 트랙이 다른 라벨을 집음
            //  id-switch?: 이전 box 근처에 이전 클래스 검출이 남음 → 원래 물체는 그대로, 트랙이 옆 물체로 넘어감
            //  relabel?  : 이전 클래스 검출이 근처에 없음 → 같은 물체의 오분류(또는 원래 물체가 가려짐)
            int best = -1;
            float best_prev = 0.0f, best_new = 0.0f;
            for (int di = 0; di < static_cast<int>(dets.size()); ++di) {
                if (di == s.det_index || dets[di].class_id != s.prev_class) continue;
                const float ip = iou(s.prev_box, dets[di].box);
                const float in = iou(s.new_box, dets[di].box);
                if (best < 0 || std::max(ip, in) > std::max(best_prev, best_new)) {
                    best = di;
                    best_prev = ip;
                    best_new = in;
                }
            }
            std::string other = "none";
            const char* verdict = "relabel?";
            if (best >= 0) {
                const int tid = dets[best].track_id;
                other = fmt::format("iou_prev={:.2f} iou_new={:.2f} -> trk {}{}", best_prev, best_new,
                                    tid, tid >= first_new_id ? "(new)" : "");
                if (best_new >= kDupIou) verdict = "nms-dup";
                else if (best_prev >= params_.iou_thresh) verdict = "id-switch?";
            }
            spdlog::info("tracker: class switch #{} trk={} {}->{} iou={:.2f} hits={} profile={} "
                         "prev={} new={} ts_ms={} | prev-class det: {} | {}",
                         n, s.track_id, s.prev_class, s.new_class, s.iou, s.hits,
                         s.profile_id.empty() ? "-" : s.profile_id, rect(s.prev_box), rect(s.new_box),
                         ts_ns / 1'000'000ULL, other, verdict);
        }
    }

    bool ObjectTracker::markReIdAttempt(int track_id, std::uint64_t ts_ns) {
        const auto it = tracks_.find(track_id);
        if (it == tracks_.end()) return false;
        it->second.reid_last_try_ns = ts_ns;
        return true;
    }

    bool ObjectTracker::attachEmbedding(int track_id, const std::vector<float>& unit_vec) {
        const auto it = tracks_.find(track_id);
        if (it == tracks_.end() || unit_vec.empty()) return false;
        Track& trk = it->second;

        if (trk.reid_sum.empty()) {
            trk.reid_sum.assign(unit_vec.size(), 0.0f);
        } else if (trk.reid_sum.size() != unit_vec.size()) {
            return false;  // 다른 모델 출력이 섞이는 것 방지
        }

        // 단위 벡터의 합 → 정규화 = 평균 방향 (mean of normalized features).
        // 각 샘플이 같은 가중치를 갖고, 순서와 무관하다.
        double sq = 0.0;
        for (std::size_t i = 0; i < unit_vec.size(); ++i) {
            trk.reid_sum[i] += unit_vec[i];
            sq += static_cast<double>(trk.reid_sum[i]) * trk.reid_sum[i];
        }
        trk.reid_samples += 1;

        // 합의 norm 이 0 근처 = 서로 정반대 샘플(사실상 불가). 그 경우 마지막 샘플을 쓴다.
        const double n = std::sqrt(sq);
        trk.reid_embedding.resize(unit_vec.size());
        if (n > 1e-6) {
            const float inv = static_cast<float>(1.0 / n);
            for (std::size_t i = 0; i < unit_vec.size(); ++i)
                trk.reid_embedding[i] = trk.reid_sum[i] * inv;
        } else {
            trk.reid_embedding = unit_vec;
        }
        return true;
    }

    bool ObjectTracker::markResolved(int track_id, TrackState state, const std::string& profile_id) {
        const auto it = tracks_.find(track_id);
        if (it == tracks_.end()) return false;
        it->second.state = state;
        it->second.profile_id = profile_id;
        return true;
    }

    bool ObjectTracker::resetIdentity(int track_id) {
        const auto it = tracks_.find(track_id);
        if (it == tracks_.end()) return false;
        Track& t = it->second;
        t.state = TrackState::Pending;
        t.profile_id.clear();
        t.reid_sum.clear();
        t.reid_embedding.clear();
        t.reid_samples = 0;
        t.reid_last_try_ns = 0;
        return true;
    }
}