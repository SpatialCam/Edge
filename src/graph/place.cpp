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
        // 주체가 이 가구를 가리고 있나: 주체 박스의 overlap_front 이상, 또는 가구 넓이의 occluded_furniture_frac 이상
        auto covered = [&](const cv::Rect& r) {
            for (const auto& sb : subjects) {
                const float inter = static_cast<float>((sb & r).area());
                if ((sb.area() > 0 && inter / static_cast<float>(sb.area()) >= p_.overlap_front) ||
                    (r.area() > 0 && inter / static_cast<float>(r.area()) >= p_.occluded_furniture_frac))
                    return true;
            }
            return false;
        };

        std::set<int> touched;   // 이번 프레임 관측된 key (한 key 에 이중 라벨이면 한 번만 센다)
        for (const Track* tp : obs) {
            const Track& t = *tp;
            const cv::Rect2f b(t.box);
            int key = -1;
            if (auto tk = track_key_.find(t.track_id); tk != track_key_.end() && entries_.count(tk->second))
                key = tk->second;
            if (key < 0) {
                // 같은 물체로 이을 항목 (같은 종류 — 클래스·그룹):
                //  IoU ≥ same_object_iou (인정 전·인정·풀린 항목 모두 — 풀린 항목은 옛 key 를 이어받아 다시 인정받는다)
                //  인정된 항목은 포함률(교집합 / 새 박스) ≥ same_object_contain 도 — 새 박스가 작을 때만(앉은 사람이 가려
                //  일부만 검출). 큰 새 검출이 작은 항목을 먹지 않게 방향을 정한다.
                float best = 0.0f;
                for (const auto& kv : entries_) {
                    const Entry& e = kv.second;
                    if (!sameKind(p_, e.classId(), t.class_id)) continue;
                    if (!e.ever_stable && !e.released && since(ts_ns, e.last_ns) > toNs(p_.keep_sec)) continue;
                    const float iou = rectIoU(e.box, b);
                    float score = iou >= p_.same_object_iou ? iou : 0.0f;
                    if (e.ever_stable && b.area() > 0.0f && b.area() <= e.box.area()) {
                        const float contain = (e.box & b).area() / b.area();
                        if (contain >= p_.same_object_contain) score = std::max(score, contain);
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
            // 풀린 항목이 다시 나타남(새 트랙으로 이어졌든, 같은 트랙이 unseen_release_sec 보다 오래 놓쳤다 돌아왔든)
            // — key 는 잇되 지속·관측률로 다시 인정
            if (e.released) {
                e.released = false;
                e.first_ns = ts_ns;
                e.seen = e.total = 0;
                e.box = b;
            }
            // 인정된 가구가 훨씬 작게, 원래 박스 안쪽으로만 잡히고 주체가 그 가구를 가리고 있으면 = 가려진 일부 검출
            // → 박스는 그대로 둔다(평균에 넣으면 박스가 줄어 주체와의 겹침이 사라진다). 가리는 주체가 없으면 실제 변화로
            // 보고 받아들인다.
            bool partial = false;
            if (e.ever_stable && e.seen > 0 && b.area() > 0.0f) {
                const float inter = (e.box & b).area();
                partial = b.area() < 0.7f * e.box.area() && inter / b.area() >= p_.same_object_contain && covered(e.rect());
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
            e.conf = t.confidence;
            e.last_ns = ts_ns;
        }
        // 프레임 누계·인정·가려짐·정리
        std::set<int> erased;
        for (auto it = entries_.begin(); it != entries_.end();) {
            Entry& e = it->second;
            const bool seen_now = touched.count(e.key) > 0;
            if (since(ts_ns, e.last_ns) <= toNs(p_.keep_sec)) ++e.total;
            if (!e.ever_stable && !e.released && seen_now && since(ts_ns, e.first_ns) >= toNs(p_.persist_sec) &&
                e.total > 0 && static_cast<float>(e.seen) / static_cast<float>(e.total) >= p_.persist_ratio)
                e.ever_stable = true;
            if (e.ever_stable && !seen_now) {
                if (covered(e.rect())) e.last_occluded_ns = ts_ns;   // 가려짐 — 유지
                const std::uint64_t last_evidence = std::max(e.last_ns, e.last_occluded_ns);
                if (since(ts_ns, last_evidence) > toNs(p_.unseen_release_sec)) {   // 없어짐 → 인정 해제 (key 는 남김)
                    e.ever_stable = false;
                    e.released = true;
                }
            }
            // 정리: 인정 전 항목은 keep_sec, 풀린 항목은 released_forget_sec 넘게 안 보이면 지운다
            const bool drop = e.released ? since(ts_ns, e.last_ns) > toNs(p_.released_forget_sec)
                                         : (!e.ever_stable && since(ts_ns, e.last_ns) > toNs(p_.keep_sec));
            if (drop) {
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
                                       std::vector<PlaceJudge>* diag, std::vector<int>* abstain_on) {
        std::vector<PlaceVote> out;
        const PlaceParams& p = cache.params();
        const float s_area = static_cast<float>(subject.area());
        if (s_area <= 0.0f) return out;
        const bool pet = p.pet_classes.count(subject_class) > 0;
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
            j.cover = inter / static_cast<float>(f.area());
            j.foot_gap = static_cast<float>((f.y + f.height) - (subject.y + subject.height)) / static_cast<float>(f.height);
            // 반려동물 + 아래가 빈 가구: 윗면에 올라선 고양이는 몸 대부분이 가구 박스 위로 나와 면적 겹침이 낮다
            //  → 겹침 문턱 전에 "윗면" 후보로 본다 (아래끝이 윗변 근처 ~ 클래스별 좌석 높이, 몸 폭 절반 이상이 가구 위)
            bool pet_top = false;
            if (pet && p.open_below_classes.count(cls)) {
                const auto fr = p.on_max_bottom_frac_by_class.find(cls);
                const float frac = fr != p.on_max_bottom_frac_by_class.end() ? fr->second : p.on_max_bottom_frac;
                const int s_bottom = subject.y + subject.height;
                const float x_frac = static_cast<float>(std::max(
                                         0, std::min(subject.x + subject.width, f.x + f.width) - std::max(subject.x, f.x))) /
                                     static_cast<float>(std::max(1, subject.width));
                pet_top = s_bottom >= f.y - p.pet_top_rise * f.height && s_bottom <= f.y + frac * f.height &&
                          x_frac >= 0.5f;
            }
            // 의자·벤치를 주체가 거의 다 덮음: 주체가 훨씬 크면 주체 기준 겹침이 overlap_front 보다 작을 수 있다
            const bool cover_cand = !pet && p.seat_cover_classes.count(cls) && j.cover >= p.seat_cover_min;
            if (j.overlap < p.overlap_front && !pet_top && !cover_cand) continue;   // 겹치지 않음 → 관계 없음 (진단도 생략)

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
            // ON. 깊이가 없어 ON 을 정할 수 없는 자리는 기권(abstain) — 그 프레임은 이 가구의 ON 다수결 분모에서 빠진다.
            // 기권은 마지막에 ON 이 아닐 때만 (같은 프레임이 ON 이면서 기권이면 분모만 줄어 ON 이 사라진다).
            bool on = false;
            bool abstain = false;
            if (pet && p.open_below_classes.count(cls)) {
                // 윗면 규칙만 (밑에 들어감·뒤에서 아랫몸이 가려짐 제외). 깊이가 없으면 "윗면" 과 "뒤에서 아랫몸이
                // 가려짐" 을 가를 수 없어 기권, 있으면 너무 멀 때(> pet_top_zr_max) 뒤.
                if (pet_top && !has_z) abstain = true;
                else on = pet_top && j.zr >= p.tau_front && j.zr <= p.pet_top_zr_max;
            } else {
                on = j.overlap >= p.overlap_on && j.foot_gap >= p.foot_gap_on && (!has_z || j.zr >= p.tau_front);
                // 착석 완충: 앉는 가구에서 발을 바닥에 댐(아래끝이 가구 아래끝 근처~조금 아래). 깊이가 가구와 비슷하거나
                // 멀면(seat_zr_min 이상) 앉음 = ON, 가까우면 아래 "앞" 절. 깊이가 없으면 ON 을 정할 수 없어 기권.
                if (!on && !pet && p.seat_classes.count(cls) && j.overlap >= p.overlap_on &&
                    j.foot_gap >= p.seat_gap_min && j.foot_gap < p.foot_gap_on) {
                    if (has_z) on = j.zr >= p.seat_zr_min;
                    else abstain = true;
                }
                // 의자·벤치 덮음 기준 착석 (깊이 없이도 — 의자를 다 가리면 가구 깊이를 못 잰다)
                if (!on && cover_cand && j.foot_gap >= p.seat_cover_gap_min && (!has_z || j.zr >= p.tau_front))
                    on = true;
            }
            if (!pet && !p.person_on_classes.count(cls)) {   // 사람에게 ON 을 내지 않는 가구 (식탁·가전 등)
                on = false;
                abstain = false;
            }
            if (abstain && !on && abstain_on) abstain_on->push_back(e->key);
            // 판정 공백대(의도): 아래 어느 절에도 안 걸리면 관계 없음으로 둔다.
            //  - 발끝이 가구 아래끝 바로 위(0 < gap < foot_gap_on) + 깊이비 [tau_front, seat_zr_min): ON 의 발 조건도,
            //    "발 아래 + 가까움" 의 앞 조건도 아님 — 가구 앞에 붙었는지 앉았는지 모호한 자리라 말하지 않는다.
            //  - 발끝이 가구 아래끝보다 한참 아래(gap < seat_gap_min) + 깊이비 ≥ seat_zr_min: 화면상 아래에 있는데 가구보다
            //    가깝지 않음 — 기하가 서로 맞지 않는 경우(원근·검출 오차)라 말하지 않는다.
            if (has_z && j.zr > p.tau_behind) {
                j.relation = 2;   // 뒤 — 보고하지 않음
            } else if (cache.allowed(cls, PlaceRelation::On) && on) {
                j.relation = 0;
            } else if (cache.allowed(cls, PlaceRelation::InFront) && has_z && j.overlap >= p.overlap_front &&
                       ((j.zr < p.tau_front) || (j.foot_gap <= 0.0f && j.zr < p.front_floor_zr_max))) {
                j.relation = 1;   // 깊이 없으면 앞 판정 보류
            }
            if (diag) diag->push_back(j);
            if (j.relation == 0) out.push_back(PlaceVote{e->key, PlaceRelation::On});
            else if (j.relation == 1) out.push_back(PlaceVote{e->key, PlaceRelation::InFront});
        }
        std::sort(out.begin(), out.end());
        if (abstain_on) std::sort(abstain_on->begin(), abstain_on->end());
        return out;
    }

    // ================= 시간 안정화 =================

    namespace {
        // ON 은 모든 프레임이 분모(그 key 의 ON 기권 프레임은 빼고), IN_FRONT 는 깊이가 있던 프레임만 분모
        std::vector<PlaceVote> pickMajority(const std::map<PlaceVote, long long>& counts, long long frames,
                                            long long depth_frames, const std::map<int, long long>& abstain_on,
                                            float ratio, int min_frames) {
            std::vector<std::pair<long long, PlaceVote>> v;
            for (const auto& kv : counts) {
                long long denom = depth_frames;
                if (kv.first.relation == PlaceRelation::On) {
                    const auto ab = abstain_on.find(kv.first.key);
                    denom = frames - (ab != abstain_on.end() ? ab->second : 0);
                }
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

    void PlaceHistory::push(std::uint64_t ts_ns, std::vector<PlaceVote> votes, bool has_depth,
                            std::vector<int> abstain_on, std::uint64_t keep_ns) {
        recent.push_back(Frame{ts_ns, std::move(votes), has_depth, std::move(abstain_on)});
        while (!recent.empty() && ts_ns > recent.front().ts_ns && ts_ns - recent.front().ts_ns > keep_ns)
            recent.pop_front();
    }

    std::vector<PlaceVote> PlaceHistory::majority(std::uint64_t from_ns, std::uint64_t to_ns, bool include_to,
                                                  float ratio, int min_frames) const {
        std::map<PlaceVote, long long> counts;
        std::map<int, long long> abstain;
        long long frames = 0, depth_frames = 0;
        for (const auto& f : recent) {
            if (f.ts_ns < from_ns || f.ts_ns > to_ns || (!include_to && f.ts_ns == to_ns)) continue;
            ++frames;
            if (f.has_depth) ++depth_frames;
            for (const auto& v : f.votes) ++counts[v];
            for (const int k : f.abstain_on) ++abstain[k];
        }
        return pickMajority(counts, frames, depth_frames, abstain, ratio, min_frames);
    }

    void PlaceTally::add(const std::vector<PlaceVote>& votes, bool has_depth, const std::vector<int>& abstain) {
        ++frames;
        if (has_depth) ++depth_frames;
        for (const auto& v : votes) ++counts[v];
        for (const int k : abstain) ++abstain_on[k];
    }

    void PlaceTally::merge(const PlaceTally& o) {
        frames += o.frames;
        depth_frames += o.depth_frames;
        for (const auto& kv : o.counts) counts[kv.first] += kv.second;
        for (const auto& kv : o.abstain_on) abstain_on[kv.first] += kv.second;
    }

    std::vector<PlaceVote> PlaceTally::majority(float ratio, int min_frames) const {
        return pickMajority(counts, frames, depth_frames, abstain_on, ratio, min_frames);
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
