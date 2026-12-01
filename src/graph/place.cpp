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

        float minConf(const PlaceParams& p, int cls) {
            const auto it = p.class_min_conf.find(cls);
            return it != p.class_min_conf.end() ? it->second : p.min_conf;
        }

        // 긴 체류(분 단위)의 구간 누계가 사라진 가구 키를 가리킬 수 있어 정보는 오래 남긴다
        constexpr std::uint64_t kForgetNs = 3600ULL * 1000000000ULL;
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
        std::set<int> touched;   // 이번 프레임 관측된 key (한 key 에 이중 라벨이면 한 번만 센다)
        for (const auto& kv : tracks) {
            const Track& t = kv.second;
            if (t.missed_frames > 0 || !p_.classes.count(t.class_id)) continue;
            if (t.confidence < minConf(p_, t.class_id)) continue;
            const cv::Rect2f b(t.box);
            auto tk = track_key_.find(t.track_id);
            int key = tk != track_key_.end() ? tk->second : -1;
            if (key < 0) {
                // 같은 물체 그룹(couch·bed) 의 기존 항목과 크게 겹치면 그 항목으로 합친다
                const int g = groupOf(p_, t.class_id);
                if (g >= 0) {
                    for (auto& e : entries_) {
                        if (groupOf(p_, e.second.classId()) == g && rectIoU(e.second.box, b) >= p_.same_object_iou &&
                            ts_ns - e.second.last_ns <= toNs(p_.keep_sec)) {
                            key = e.first;
                            break;
                        }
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
            Entry& e = entries_[key];
            if (!touched.count(key)) {   // 이중 라벨이면 프레임당 한 번만 반영
                const float a = p_.box_ema;
                e.box = e.seen == 0 ? b
                                    : cv::Rect2f(e.box.x + a * (b.x - e.box.x), e.box.y + a * (b.y - e.box.y),
                                                 e.box.width + a * (b.width - e.box.width),
                                                 e.box.height + a * (b.height - e.box.height));
                ++e.seen;
                touched.insert(key);
            }
            ++e.class_votes[t.class_id];
            e.last_ns = ts_ns;
            e.conf = t.confidence;
        }
        // 프레임 수 누계(관측률 분모) — 아직 유지 중인 항목만
        for (auto it = entries_.begin(); it != entries_.end();) {
            Entry& e = it->second;
            if (ts_ns - e.last_ns <= toNs(p_.keep_sec)) ++e.total;
            if (ts_ns > e.last_ns && ts_ns - e.last_ns > kForgetNs) it = entries_.erase(it);
            else ++it;
        }
        // 사라진 트랙 매핑 정리 (key 정보는 entries_ 에 남는다)
        for (auto it = track_key_.begin(); it != track_key_.end();) {
            if (!tracks.count(it->first)) it = track_key_.erase(it);
            else ++it;
        }
    }

    std::vector<const PlaceCache::Entry*> PlaceCache::stable(std::uint64_t ts_ns) const {
        std::vector<const Entry*> out;
        if (!p_.enabled) return out;
        for (const auto& kv : entries_) {
            const Entry& e = kv.second;
            if (ts_ns < e.last_ns || ts_ns - e.last_ns > toNs(p_.keep_sec)) continue;   // 오래 안 보임
            if (e.last_ns - e.first_ns < toNs(p_.persist_sec)) continue;                // 아직 짧음
            if (e.total <= 0 || static_cast<float>(e.seen) / static_cast<float>(e.total) < p_.persist_ratio) continue;
            out.push_back(&e);
        }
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

    std::vector<PlaceVote> judgePlaces(const cv::Rect& subject, const std::vector<const PlaceCache::Entry*>& furniture,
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
            if (has_z && j.zr > p.tau_behind) {
                j.relation = 2;   // 뒤 — 보고하지 않음
            } else if (cache.allowed(cls, PlaceRelation::On) && j.overlap >= p.overlap_on && j.foot_gap >= p.foot_gap_on &&
                       (!has_z || j.zr >= p.tau_front)) {
                j.relation = 0;
            } else if (cache.allowed(cls, PlaceRelation::InFront) && has_z &&
                       ((j.zr < p.tau_front) || (j.foot_gap <= 0.0f && j.zr < 1.0f))) {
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

    void PlaceHistory::push(std::uint64_t ts_ns, std::vector<PlaceVote> votes, std::uint64_t keep_ns) {
        recent.emplace_back(ts_ns, std::move(votes));
        while (!recent.empty() && ts_ns > recent.front().first && ts_ns - recent.front().first > keep_ns)
            recent.pop_front();
    }

    namespace {
        std::vector<PlaceVote> pickMajority(const std::map<PlaceVote, long long>& counts, long long frames, float ratio) {
            std::vector<std::pair<long long, PlaceVote>> v;
            if (frames <= 0) return {};
            for (const auto& kv : counts)
                if (static_cast<float>(kv.second) >= ratio * static_cast<float>(frames)) v.emplace_back(kv.second, kv.first);
            // 많이 나온 순, 같으면 키·관계 순 (결정적)
            std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) {
                return a.first != b.first ? a.first > b.first : a.second < b.second;
            });
            std::vector<PlaceVote> out;
            for (const auto& x : v) out.push_back(x.second);
            return out;
        }
    }

    std::vector<PlaceVote> PlaceHistory::majority(std::uint64_t from_ns, std::uint64_t to_ns, bool include_to,
                                                  float ratio) const {
        std::map<PlaceVote, long long> counts;
        long long frames = 0;
        for (const auto& [ts, votes] : recent) {
            if (ts < from_ns || ts > to_ns || (!include_to && ts == to_ns)) continue;
            ++frames;
            for (const auto& v : votes) ++counts[v];
        }
        return pickMajority(counts, frames, ratio);
    }

    void PlaceTally::add(const std::vector<PlaceVote>& votes) {
        ++frames;
        for (const auto& v : votes) ++counts[v];
    }

    void PlaceTally::merge(const PlaceTally& o) {
        frames += o.frames;
        for (const auto& kv : o.counts) counts[kv.first] += kv.second;
    }

    std::vector<PlaceVote> PlaceTally::majority(float ratio) const { return pickMajority(counts, frames, ratio); }

    std::vector<PlaceObject> toPlaceObjects(const std::vector<PlaceVote>& votes, const PlaceCache& cache, int max) {
        std::vector<PlaceObject> out;
        std::set<int> used;   // 같은 가구에 ON·IN_FRONT 가 둘 다 다수면 많은 쪽 하나만
        for (const auto& v : votes) {
            if (static_cast<int>(out.size()) >= max) break;
            if (used.count(v.key)) continue;
            const PlaceCache::Entry* e = cache.find(v.key);
            if (!e) continue;
            used.insert(v.key);
            out.push_back(PlaceObject{e->classId(), e->rect(), v.relation});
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
