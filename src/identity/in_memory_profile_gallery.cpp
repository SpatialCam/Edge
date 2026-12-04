#include "identity/in_memory_profile_gallery.hpp"
#include "identity/unknown_id.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>

namespace edge::identity {
    namespace {
        void normalizeInto(const std::vector<float>& src, std::vector<float>& dst) {
            double sq = 0.0;
            for (const float v : src) sq += static_cast<double>(v) * v;
            dst.resize(src.size());
            const double n = std::sqrt(sq);
            const float inv = n > 1e-12 ? static_cast<float>(1.0 / n) : 0.0f;
            for (std::size_t i = 0; i < src.size(); ++i) dst[i] = src[i] * inv;
        }

        float dot(const std::vector<float>& a, const std::vector<float>& b) {
            double s = 0.0;
            for (std::size_t i = 0; i < a.size(); ++i) s += static_cast<double>(a[i]) * b[i];
            return static_cast<float>(s);
        }
    }

    InMemoryProfileGallery::InMemoryProfileGallery() : InMemoryProfileGallery(Params{}) {}

    InMemoryProfileGallery::InMemoryProfileGallery(Params params) : params_(params) {
        params_.prototype_window = std::max(1, params_.prototype_window);
        params_.max_subs = std::max<std::size_t>(1, params_.max_subs);
    }

    bool InMemoryProfileGallery::acceptDim(const std::vector<float>& v) {
        if (v.empty()) return false;
        if (dim_ == 0) dim_ = v.size();
        return v.size() == dim_;
    }

    void InMemoryProfileGallery::accumulate(Sub& s, const std::vector<float>& v) const {
        if (s.sum.empty()) s.sum.assign(v.size(), 0.0f);
        // window 개까지는 단순 합(= 평균 방향), 그 뒤엔 지수 감쇠.
        const float decay = (s.observations >= params_.prototype_window)
            ? 1.0f - 1.0f / static_cast<float>(params_.prototype_window) : 1.0f;
        for (std::size_t i = 0; i < v.size(); ++i) s.sum[i] = s.sum[i] * decay + v[i];
        s.observations += 1;
        normalizeInto(s.sum, s.prototype);
    }

    void InMemoryProfileGallery::observeInto(Profile& p, const std::vector<float>& v, std::uint64_t ts_ns) const {
        if (p.subs.empty()) p.subs.emplace_back();
        Sub* best = &p.subs.front();
        float best_score = -2.0f;
        for (auto& s : p.subs) {
            if (s.prototype.empty()) continue;
            const float sc = dot(v, s.prototype);
            if (sc > best_score) { best_score = sc; best = &s; }
        }
        accumulate(*best, v);
        best->last_matched_ns = std::max(best->last_matched_ns, ts_ns);
        p.observations += 1;
    }

    void InMemoryProfileGallery::trimSubs(Profile& p) const {
        while (p.subs.size() > params_.max_subs) {
            // 가장 오래 매칭 안 된 것(같으면 관측이 적은 것)부터 버림
            auto drop = std::min_element(p.subs.begin(), p.subs.end(), [](const Sub& a, const Sub& b) {
                return a.last_matched_ns != b.last_matched_ns ? a.last_matched_ns < b.last_matched_ns
                                                              : a.observations < b.observations;
            });
            spdlog::debug("gallery: {} drops a sub-prototype ({} obs) over the cap {}", p.id, drop->observations,
                          params_.max_subs);
            p.observations = std::max(0, p.observations - drop->observations);
            p.subs.erase(drop);
        }
    }

    std::vector<graph::ProfileMatch> InMemoryProfileGallery::rank(
        const std::vector<float>& unit_vec, std::size_t k) const {
        std::vector<graph::ProfileMatch> out;
        if (k == 0 || unit_vec.empty() || unit_vec.size() != dim_) return out;
        out.reserve(profiles_.size());
        for (const auto& p : profiles_) {
            float best = -1.0f;   // 하위 벡터 중 최고 점수
            for (const auto& s : p.subs)
                if (!s.prototype.empty()) best = std::max(best, dot(unit_vec, s.prototype));
            out.push_back({p.id, best, p.known});
        }
        // 점수 내림차순, 동점이면 id (결정적)
        std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
            return a.score != b.score ? a.score > b.score : a.profile_id < b.profile_id;
        });
        if (out.size() > k) out.resize(k);
        return out;
    }

    std::string InMemoryProfileGallery::addUnknown(const std::vector<float>& unit_vec,
                                                   std::uint64_t ts_ns) {
        if (!acceptDim(unit_vec)) {
            spdlog::warn("gallery: embedding dim {} does not match gallery dim {} -> not adding", unit_vec.size(), dim_);
            return {};
        }
        // id: 64비트 무작위. 갤러리 안의 id 와 겹치면 다시 뽑는다(최대 kMaxIdRegenerations 번).
        std::string id;
        for (int attempt = 0; attempt <= kMaxIdRegenerations; ++attempt) {
            std::string cand;
            try {
                cand = formatUnknownId(id_gen_ ? id_gen_() : randomUnknownBits());
            } catch (const std::exception& e) {
                // getrandom 실패 뒤 std::random_device 도 예외(난수원 없음) → Unknown 을 만들지 않는다
                spdlog::error("gallery: random source failed ({}) -> not adding an unknown profile", e.what());
                return {};
            }
            if (!hasId(cand)) {
                id = std::move(cand);
                break;
            }
            ++id_collisions_;
            if (attempt < kMaxIdRegenerations)
                spdlog::warn("gallery: generated id {} already exists -> regenerating ({}/{})", cand, attempt + 1,
                             kMaxIdRegenerations);
            else
                spdlog::warn("gallery: generated id {} already exists (regenerations used up)", cand);
        }
        if (id.empty()) {   // 계속 겹침 = 난수원 고장 → Unknown 을 만들지 않음 (graph 는 빈 id 를 거부로 처리)
            spdlog::error("gallery: could not generate a unique unknown id after {} regenerations -> not adding",
                          kMaxIdRegenerations);
            return {};
        }
        Profile p;
        p.id = std::move(id);
        p.known = false;
        p.first_seen_ns = p.last_seen_ns = ts_ns;
        observeInto(p, unit_vec, ts_ns);
        profiles_.push_back(std::move(p));
        const std::string issued = profiles_.back().id;
        evictUnknownIfNeeded();
        return issued;
    }

    bool InMemoryProfileGallery::observe(const std::string& profile_id,
                                         const std::vector<float>& unit_vec,
                                         std::uint64_t ts_ns) {
        if (!acceptDim(unit_vec)) return false;
        for (auto& p : profiles_) {
            if (p.id != profile_id) continue;
            observeInto(p, unit_vec, ts_ns);
            p.last_seen_ns = std::max(p.last_seen_ns, ts_ns);
            return true;
        }
        return false;
    }

    bool InMemoryProfileGallery::touch(const std::string& profile_id, std::uint64_t ts_ns) {
        for (auto& p : profiles_) {
            if (p.id != profile_id) continue;
            p.last_seen_ns = std::max(p.last_seen_ns, ts_ns);
            return true;
        }
        return false;
    }

    bool InMemoryProfileGallery::upsertKnown(const std::string& id, const std::string& label,
                                             const std::vector<float>& unit_vec,
                                             std::uint64_t ts_ns) {
        if (id.empty() || !acceptDim(unit_vec)) return false;
        for (auto& p : profiles_) {
            if (p.id != id) continue;
            // 승격/갱신: 관측 이력은 유지하고 등록 벡터를 한 번 더 반영
            p.known = true;
            p.label = label;
            observeInto(p, unit_vec, ts_ns);
            if (ts_ns) p.last_seen_ns = std::max(p.last_seen_ns, ts_ns);
            return true;
        }
        Profile p;
        p.id = id;
        p.known = true;
        p.label = label;
        p.first_seen_ns = p.last_seen_ns = ts_ns;
        observeInto(p, unit_vec, ts_ns);
        profiles_.push_back(std::move(p));
        return true;
    }

    bool InMemoryProfileGallery::absorb(const std::string& target_id, const std::string& source_id) {
        if (target_id == source_id) return false;
        auto t = std::find_if(profiles_.begin(), profiles_.end(), [&](const Profile& p) { return p.id == target_id; });
        auto s = std::find_if(profiles_.begin(), profiles_.end(), [&](const Profile& p) { return p.id == source_id; });
        if (t == profiles_.end() || s == profiles_.end()) return false;
        for (auto& sub : s->subs) t->subs.push_back(std::move(sub));
        t->observations += s->observations;
        // 둘 중 하나라도 Known 이면 Known 으로 남긴다(Known 이 Top-N 축출 대상이 되지 않게). 이름은 target 것을 우선,
        // 없으면 source 것.
        if (s->known) {
            if (!t->known || t->label.empty()) t->label = s->label;
            t->known = true;
        }
        t->last_seen_ns = std::max(t->last_seen_ns, s->last_seen_ns);
        if (s->first_seen_ns && (!t->first_seen_ns || s->first_seen_ns < t->first_seen_ns))
            t->first_seen_ns = s->first_seen_ns;
        trimSubs(*t);
        spdlog::info("gallery: {} absorbed {} -> {} sub-prototype(s)", target_id, source_id, t->subs.size());
        profiles_.erase(s);   // t 는 이 뒤로 쓰지 않음(erase 가 무효화할 수 있음)
        return true;
    }

    bool InMemoryProfileGallery::hasId(const std::string& id) const {
        return std::any_of(profiles_.begin(), profiles_.end(), [&](const Profile& p) { return p.id == id; });
    }

    void InMemoryProfileGallery::evictUnknownIfNeeded() {
        std::size_t unknowns = 0;
        for (const auto& p : profiles_) unknowns += p.known ? 0 : 1;
        while (unknowns > params_.max_unknown) {
            auto oldest = profiles_.end();
            for (auto it = profiles_.begin(); it != profiles_.end(); ++it) {
                if (it->known) continue;
                if (oldest == profiles_.end() || it->last_seen_ns < oldest->last_seen_ns) oldest = it;
            }
            if (oldest == profiles_.end()) break;
            spdlog::debug("gallery: evict {} (last_seen={})", oldest->id, oldest->last_seen_ns);
            profiles_.erase(oldest);
            --unknowns;
        }
    }

    bool InMemoryProfileGallery::remove(const std::string& id) {
        const auto it = std::find_if(profiles_.begin(), profiles_.end(), [&](const Profile& p) { return p.id == id; });
        if (it == profiles_.end()) return false;
        // 지운 벡터 메모리를 0 으로 덮고 놓는다(생체 정보 — 파일은 호출자가 바로 다시 써서 사라진다)
        for (auto& s : it->subs) {
            std::fill(s.sum.begin(), s.sum.end(), 0.0f);
            std::fill(s.prototype.begin(), s.prototype.end(), 0.0f);
        }
        spdlog::info("gallery: removed {} ({} sub-prototype(s))", id, it->subs.size());
        profiles_.erase(it);
        return true;
    }

    bool InMemoryProfileGallery::adopt(const std::string& source_id, const std::string& new_id, const std::string& label) {
        if (source_id.empty() || new_id.empty() || (source_id != new_id && hasId(new_id))) return false;
        for (auto& p : profiles_) {
            if (p.id != source_id) continue;
            p.id = new_id;
            p.known = true;
            p.label = label;
            p.from_server = true;
            return true;
        }
        return false;
    }

    bool InMemoryProfileGallery::markServer(const std::string& id, const std::string& label) {
        for (auto& p : profiles_) {
            if (p.id != id) continue;
            p.known = true;
            p.label = label;
            p.from_server = true;
            return true;
        }
        return false;
    }

    bool InMemoryProfileGallery::setRebuildVersion(const std::string& id, std::int64_t version) {
        for (auto& p : profiles_) {
            if (p.id != id) continue;
            p.rebuild_version = version;
            return true;
        }
        return false;
    }

    bool InMemoryProfileGallery::restore(Profile p) {
        if (p.id.empty() || p.subs.empty() || p.subs.size() > params_.max_subs) return false;
        for (const auto& s : p.subs)
            if (s.sum.empty() || !acceptDim(s.sum)) return false;
        for (const auto& q : profiles_)
            if (q.id == p.id) return false;
        int total = 0;
        for (auto& s : p.subs) {
            normalizeInto(s.sum, s.prototype);
            s.observations = std::max(1, s.observations);
            s.last_matched_ns = 0;
            total += s.observations;
        }
        p.observations = total;
        profiles_.push_back(std::move(p));
        return true;
    }
}