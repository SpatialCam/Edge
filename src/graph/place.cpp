#include "graph/place.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>

namespace edge::graph {
    namespace {
        constexpr std::uint64_t toNs(float sec) {
            return sec <= 0.0f ? 0ULL : static_cast<std::uint64_t>(static_cast<double>(sec) * 1e9);
        }

        float rectIoU(const cv::Rect2f& a, const cv::Rect2f& b) {
            const float inter = (a & b).area();
            const float uni = a.area() + b.area() - inter;
            return uni > 0.0f ? inter / uni : 0.0f;
        }

        int groupOf(const PlaceParams& p, int cls) {
            for (std::size_t i = 0; i < p.same_object_groups.size(); ++i)
                if (p.same_object_groups[i].count(cls)) return static_cast<int>(i);
            return -1;
        }

        // 같은 물체로 볼 수 있는 라벨인가 (같은 클래스이거나 같은 그룹 — couch·bed)
        bool sameKind(const PlaceParams& p, int a, int b) {
            if (a == b) return true;
            const int ga = groupOf(p, a);
            return ga >= 0 && ga == groupOf(p, b);
        }

        // 클래스별 conf 하한 = max(전역 하한, 클래스 하한) — 전역을 올리면 tv 도 따라 오른다
        float minConf(const PlaceParams& p, int cls) {
            const auto it = p.class_min_conf.find(cls);
            return it != p.class_min_conf.end() ? std::max(p.min_conf, it->second) : p.min_conf;
        }

        std::uint64_t since(std::uint64_t now, std::uint64_t then) { return now > then ? now - then : 0; }

    }

    // ================= PlaceCache =================

    int PlaceCache::Entry::classId() const {
        int best = -1;
        long long n = -1;
        for (const auto& kv : class_votes)
            if (kv.second > n) { best = kv.first; n = kv.second; }   // 같으면 작은 id (map 순서 — 결정적)
        return best;
    }

    cv::Rect PlaceCache::Entry::rect() const {
        return cv::Rect(static_cast<int>(std::lround(box.x)), static_cast<int>(std::lround(box.y)),
                        static_cast<int>(std::lround(box.width)), static_cast<int>(std::lround(box.height)));
    }

    PlaceCache::PlaceCache(PlaceParams p) : p_(std::move(p)) {}

    bool PlaceCache::allowed(int class_id, PlaceRelation r) const {
        const auto it = p_.classes.find(class_id);
        if (it == p_.classes.end()) return false;
        return (it->second & (r == PlaceRelation::On ? 1 : 2)) != 0;
    }

    void PlaceCache::update(const std::unordered_map<int, Track>& tracks, std::uint64_t ts_ns) {
        if (!p_.enabled) return;
        // track_id 순으로 (unordered_map 순서가 key 배정을 바꾸지 않게 — 결정적)
        std::vector<const Track*> obs;
        std::vector<cv::Rect> subjects;   // 이번 프레임 관측된 주체 (가구를 가리는 쪽)
        for (const auto& kv : tracks) {
            const Track& t = kv.second;
            if (t.missed_frames > 0) continue;
            if (p_.subject_classes.count(t.class_id)) subjects.push_back(t.box);
            if (!p_.classes.count(t.class_id)) continue;
            if (t.confidence < minConf(p_, t.class_id)) continue;
            obs.push_back(&t);
        }
        std::sort(obs.begin(), obs.end(), [](const Track* a, const Track* b) { return a->track_id < b->track_id; });

        std::set<int> touched;   // 이번 프레임 관측된 key (한 key 에 이중 라벨이면 한 번만 센다)
        for (const Track* tp : obs) {
            const Track& t = *tp;
            const cv::Rect2f b(t.box);
            int key = -1;
            if (auto tk = track_key_.find(t.track_id); tk != track_key_.end() && entries_.count(tk->second))
                key = tk->second;
            if (key < 0) {
                // 같은 물체로 이을 항목: 같은 종류(클래스·그룹)이고 IoU ≥ same_object_iou,
                // 또는 인정된 항목이면 포함률(교집합 / 작은 쪽) ≥ same_object_contain (앉은 사람이 가려 일부만 검출)
                float best = 0.0f;
                for (const auto& kv : entries_) {
                    const Entry& e = kv.second;
                    if (!sameKind(p_, e.classId(), t.class_id)) continue;
                    const float iou = rectIoU(e.box, b);
                    float score = iou >= p_.same_object_iou ? iou : 0.0f;
                    if (e.ever_stable) {
                        const float inter = (e.box & b).area();
                        const float small = std::min(e.box.area(), b.area());
                        if (small > 0.0f && inter / small >= p_.same_object_contain) score = std::max(score, inter / small);
                    }
                    if (score > best) {
                        best = score;
                        key = kv.first;
                    }
                }
                if (key < 0) {
                    key = next_key_++;
                    Entry e;
                    e.key = key;
                    e.box = b;
                    e.first_ns = ts_ns;
                    entries_.emplace(key, e);
                }
                track_key_[t.track_id] = key;
            }
            Entry& e = entries_.at(key);
            // 인정된 가구가 훨씬 작게, 원래 박스 안쪽으로만 잡히면 가려진 일부 검출 → 박스는 그대로 둔다
            // (앉은 사람이 소파를 가림. 평균에 넣으면 박스가 줄어 주체와의 겹침이 사라진다)
            bool partial = false;
            if (e.ever_stable && e.seen > 0) {
                const float inter = (e.box & b).area();
                partial = b.area() < 0.7f * e.box.area() && b.area() > 0.0f && inter / b.area() >= p_.same_object_contain;
            }
            if (!touched.count(key)) {   // 이중 라벨이면 프레임당 한 번만 반영
                if (!partial) {
                    const float a = p_.box_ema;
                    e.box = e.seen == 0 ? b
                                        : cv::Rect2f(e.box.x + a * (b.x - e.box.x), e.box.y + a * (b.y - e.box.y),
                                                     e.box.width + a * (b.width - e.box.width),
                                                     e.box.height + a * (b.height - e.box.height));
                }
                ++e.seen;
                touched.insert(key);
            }
            ++e.class_votes[t.class_id];
            e.last_ns = ts_ns;
        }
        // 프레임 누계·인정·가려짐·정리
        std::set<int> erased;
        for (auto it = entries_.begin(); it != entries_.end();) {
            Entry& e = it->second;
            const bool seen_now = touched.count(e.key) > 0;
            if (since(ts_ns, e.last_ns) <= toNs(p_.keep_sec)) ++e.total;
            if (!e.ever_stable && seen_now && since(ts_ns, e.first_ns) >= toNs(p_.persist_sec) && e.total > 0 &&
                static_cast<float>(e.seen) / static_cast<float>(e.total) >= p_.persist_ratio)
                e.ever_stable = true;
            if (e.ever_stable && !seen_now) {
                // 안 보이는 인정 항목: 관측된 주체가 겹쳐 있으면 가려진 것 — 유지
                const cv::Rect r = e.rect();
                for (const auto& s : subjects) {
                    if (s.area() > 0 && static_cast<float>((s & r).area()) / static_cast<float>(s.area()) >= p_.overlap_front) {
                        e.last_occluded_ns = ts_ns;
                        break;
                    }
                }
                const std::uint64_t last_evidence = std::max(e.last_ns, e.last_occluded_ns);
                if (since(ts_ns, last_evidence) > toNs(p_.unseen_release_sec)) e.ever_stable = false;   // 없어짐
            }
            // 인정 안 된(또는 풀린) 항목은 keep_sec 넘게 안 보이면 지운다
            if (!e.ever_stable && since(ts_ns, e.last_ns) > toNs(p_.keep_sec)) {
                erased.insert(it->first);
                it = entries_.erase(it);
            } else {
                ++it;
            }
        }
        // 사라진 트랙·지운 항목을 가리키는 매핑 정리 (key=-1 좀비 방지)
        for (auto it = track_key_.begin(); it != track_key_.end();) {
            if (!tracks.count(it->first) || erased.count(it->second)) it = track_key_.erase(it);
            else ++it;
        }
    }

    std::vector<const PlaceCache::Entry*> PlaceCache::stable() const {
        std::vector<const Entry*> out;
        if (!p_.enabled) return out;
        for (const auto& kv : entries_)
            if (kv.second.ever_stable) out.push_back(&kv.second);
        return out;
    }

    const PlaceCache::Entry* PlaceCache::find(int key) const {
        const auto it = entries_.find(key);
        return it != entries_.end() ? &it->second : nullptr;
    }

    void PlaceCache::clear() {
        entries_.clear();
        track_key_.clear();
    }

    // ================= 판정 =================

    std::vector<PlaceVote> judgePlaces(const cv::Rect& subject, int subject_class,
                                       const std::vector<const PlaceCache::Entry*>& furniture,
                                       const IDepthQuery* depth, const PlaceCache& cache,
                                       std::vector<PlaceJudge>* diag) {
        std::vector<PlaceVote> out;
        const PlaceParams& p = cache.params();
        const float s_area = static_cast<float>(subject.area());
        if (s_area <= 0.0f) return out;
        std::optional<float> inv_s;
        bool inv_s_done = false;
        for (const PlaceCache::Entry* e : furniture) {
            const int cls = e->classId();
            const cv::Rect f = e->rect();
            if (f.area() <= 0) continue;
            const float inter = static_cast<float>((subject & f).area());
            PlaceJudge j;
            j.key = e->key;
            j.overlap = inter / s_area;
            j.foot_gap = static_cast<float>((f.y + f.height) - (subject.y + subject.height)) / static_cast<float>(f.height);
            if (j.overlap < p.overlap_front) continue;   // 겹치지 않음 → 관계 없음 (진단도 생략)

            // 화면 속 사람·창 너머 사람: tv 안에 거의 다 들어가고 tv 보다 충분히 작다
            if (p.screen_classes.count(cls) && j.overlap >= p.screen_contained &&
                s_area < p.screen_area_ratio * static_cast<float>(f.area())) {
                j.relation = 3;
                if (diag) diag->push_back(j);
                continue;
            }
            // 깊이비 (둘 다 있을 때만)
            if (depth) {
                if (!inv_s_done) {
                    inv_s = depth->boxInvDepth(subject);
                    inv_s_done = true;
                }
                const auto inv_f = depth->regionInvDepth(f, subject);
                if (inv_s && inv_f && *inv_s > 0.0f && *inv_f > 0.0f) j.zr = *inv_f / *inv_s;   // z_s/z_f
            }
            const bool has_z = j.zr > 0.0f;
            // ON 판정 — 가구·주체에 따라:
            //  반려동물 + 아래가 빈 가구(식탁·의자·벤치) = "윗면에 올라섬": 아래끝이 가구 위쪽(on_max_bottom_frac) 안이고
            //   몸 폭의 절반 이상이 가구 위. 면적 겹침은 낮아도 된다(식탁 위 고양이는 몸이 박스 위로 나옴). 밑에 들어간
            //   반려동물(아래끝이 아래쪽)은 제외.
            //  그 밖 = 면적 겹침 ≥ overlap_on 이고 발끝이 가구 안쪽(foot_gap ≥ foot_gap_on),
            //   또는 앉는 가구에서 착석 완충(발을 바닥에 댐: foot_gap ≥ seat_gap_min, 깊이가 가구와 비슷).
            bool on2d;
            const bool pet = p.pet_classes.count(subject_class) > 0;
            if (pet && p.open_below_classes.count(cls)) {
                const int s_bottom = subject.y + subject.height;
                const float x_frac = static_cast<float>(std::max(
                                         0, std::min(subject.x + subject.width, f.x + f.width) - std::max(subject.x, f.x))) /
                                     static_cast<float>(std::max(1, subject.width));
                on2d = s_bottom >= f.y && s_bottom <= f.y + p.on_max_bottom_frac * f.height && x_frac >= 0.5f;
            } else {
                on2d = j.overlap >= p.overlap_on && j.foot_gap >= p.foot_gap_on;
                if (!on2d && !pet && p.seat_classes.count(cls) && has_z && j.overlap >= p.overlap_on &&
                    j.foot_gap >= p.seat_gap_min && j.zr >= p.tau_front)
                    on2d = true;   // 착석 완충 (깊이로 "앞에 섬" 과 구분)
            }
            if (has_z && j.zr > p.tau_behind) {
                j.relation = 2;   // 뒤 — 보고하지 않음
            } else if (cache.allowed(cls, PlaceRelation::On) && on2d && (!has_z || j.zr >= p.tau_front)) {
                j.relation = 0;
            } else if (cache.allowed(cls, PlaceRelation::InFront) && has_z &&
                       ((j.zr < p.tau_front) || (j.foot_gap <= 0.0f && j.zr < p.front_floor_zr_max))) {
                j.relation = 1;   // 깊이 없으면 앞 판정 보류
            }
            if (diag) diag->push_back(j);
            if (j.relation == 0) out.push_back(PlaceVote{e->key, PlaceRelation::On});
            else if (j.relation == 1) out.push_back(PlaceVote{e->key, PlaceRelation::InFront});
        }
        std::sort(out.begin(), out.end());
        return out;
    }

    // ================= 시간 안정화 =================

    namespace {
        // ON 은 모든 프레임이 분모, IN_FRONT 는 깊이가 있던 프레임만 분모(깊이 없는 프레임은 기권)
        std::vector<PlaceVote> pickMajority(const std::map<PlaceVote, long long>& counts, long long frames,
                                            long long depth_frames, float ratio, int min_frames) {
            std::vector<std::pair<long long, PlaceVote>> v;
            for (const auto& kv : counts) {
                const long long denom = kv.first.relation == PlaceRelation::InFront ? depth_frames : frames;
                if (denom < std::max(1, min_frames)) continue;
                if (static_cast<float>(kv.second) >= ratio * static_cast<float>(denom)) v.emplace_back(kv.second, kv.first);
            }
            // 많이 나온 순, 같으면 키·관계 순 (결정적)
            std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) {
                return a.first != b.first ? a.first > b.first : a.second < b.second;
            });
            std::vector<PlaceVote> out;
            for (const auto& x : v) out.push_back(x.second);
            return out;
        }
    }

    void PlaceHistory::push(std::uint64_t ts_ns, std::vector<PlaceVote> votes, bool has_depth, std::uint64_t keep_ns) {
        recent.push_back(Frame{ts_ns, std::move(votes), has_depth});
        while (!recent.empty() && ts_ns > recent.front().ts_ns && ts_ns - recent.front().ts_ns > keep_ns)
            recent.pop_front();
    }

    std::vector<PlaceVote> PlaceHistory::majority(std::uint64_t from_ns, std::uint64_t to_ns, bool include_to,
                                                  float ratio, int min_frames) const {
        std::map<PlaceVote, long long> counts;
        long long frames = 0, depth_frames = 0;
        for (const auto& f : recent) {
            if (f.ts_ns < from_ns || f.ts_ns > to_ns || (!include_to && f.ts_ns == to_ns)) continue;
            ++frames;
            if (f.has_depth) ++depth_frames;
            for (const auto& v : f.votes) ++counts[v];
        }
        return pickMajority(counts, frames, depth_frames, ratio, min_frames);
    }

    void PlaceTally::add(const std::vector<PlaceVote>& votes, bool has_depth) {
        ++frames;
        if (has_depth) ++depth_frames;
        for (const auto& v : votes) ++counts[v];
    }

    void PlaceTally::merge(const PlaceTally& o) {
        frames += o.frames;
        depth_frames += o.depth_frames;
        for (const auto& kv : o.counts) counts[kv.first] += kv.second;
    }

    std::vector<PlaceVote> PlaceTally::majority(float ratio, int min_frames) const {
        return pickMajority(counts, frames, depth_frames, ratio, min_frames);
    }

    std::vector<PlaceObject> toPlaceObjects(const std::vector<PlaceVote>& votes, const PlaceCache& cache, int max) {
        std::vector<PlaceObject> out;
        std::set<int> used;   // 같은 가구에 ON·IN_FRONT 가 둘 다 다수면 많은 쪽 하나만
        for (const auto& v : votes) {
            if (static_cast<int>(out.size()) >= max) break;
            if (used.count(v.key)) continue;
            const PlaceCache::Entry* e = cache.find(v.key);
            if (!e) continue;
            used.insert(v.key);
            // 같은 물체가 두 항목으로 갈라진 경우(이을 수 없었던 부분 검출): 같은 종류이고 작은 쪽의 대부분이 겹치면 하나만
            const cv::Rect r = e->rect();
            bool dup = false;
            for (const auto& o : out) {
                const float small = static_cast<float>(std::min(o.box.area(), r.area()));
                if (sameKind(cache.params(), o.class_id, e->classId()) && small > 0.0f &&
                    static_cast<float>((o.box & r).area()) / small >= cache.params().same_object_contain) {
                    dup = true;
                    break;
                }
            }
            if (!dup) out.push_back(PlaceObject{e->classId(), r, v.relation});
        }
        return out;
    }

    const char* cocoName(int class_id) {
        switch (class_id) {
        case 13: return "bench";
        case 56: return "chair";
        case 57: return "couch";
        case 59: return "bed";
        case 60: return "dining table";
        case 61: return "toilet";
        case 62: return "tv";
        case 68: return "microwave";
        case 69: return "oven";
        case 71: return "sink";
        case 72: return "refrigerator";
        default: return "object";
        }
    }

    std::string describePlaces(const std::vector<PlaceObject>& places) {
        std::string s;
        for (const auto& p : places) {
            s += p.relation == PlaceRelation::On ? " on " : " in front of ";
            s += cocoName(p.class_id);
        }
        return s;
    }

}
