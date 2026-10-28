#include "graph/object_tracker.hpp"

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
    }

    ObjectTracker::ObjectTracker(Params params) : params_(params) {}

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

        for (int ti = 0; ti < n_tracks; ++ti) {
            const Track& trk = tracks_.at(track_ids[ti]);
            for (int di = 0; di < n_dets; ++di) {
                const float v = iou(trk.box, dets[di].box);
                if (v >= params_.iou_thresh) {
                    candidates.push_back({v, ti, di});
                }
            }
        }

        // ---- 2) IoU 내림차순 greedy 매칭 ----
        std::sort(candidates.begin(), candidates.end(),
                  [](const Pair& l, const Pair& r) { return l.iou > r.iou; });

        for (const Pair& c : candidates) {
            if (track_used[c.ti] || det_used[c.di]) continue;  // 이미 점유
            track_used[c.ti] = true;
            det_used[c.di]   = true;

            Track& trk = tracks_.at(track_ids[c.ti]);
            inference::Detection& det = dets[c.di];

            trk.box           = det.box;
            trk.class_id      = det.class_id;
            trk.confidence    = det.confidence;
            trk.position      = det.position;
            trk.has_position  = det.has_position;
            trk.last_seen_ns  = ts_ns;
            trk.hits         += 1;
            trk.missed_frames = 0;

            det.track_id = trk.track_id;  // 결과 전달(in-place)
        }

        // ---- 3) 미매칭 detection → 새 트랙 ----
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
            trk.hits          = 1;
            trk.missed_frames = 0;

            det.track_id = trk.track_id;
            tracks_.emplace(trk.track_id, std::move(trk));
        }

        // ---- 4) 미매칭 트랙 → missed++ , 임계 초과 prune ----
        // track_ids 는 루프 시작 시점 스냅샷이라, 3) 에서 새로 만든 트랙은
        // 여기 포함되지 않음(방금 생성된 트랙을 곧장 missed 처리하지 않음).
        for (int ti = 0; ti < n_tracks; ++ti) {
            if (track_used[ti]) continue;
            Track& trk = tracks_.at(track_ids[ti]);
            trk.missed_frames += 1;
            if (trk.missed_frames > params_.max_missed) {
                tracks_.erase(track_ids[ti]);
            }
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
}