#include "identity/profile_sync_apply.hpp"
#include "identity/in_memory_profile_gallery.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>

namespace edge::identity {
    namespace {
        bool isUnit(const std::vector<float>& v) {
            double sq = 0.0;
            for (const float x : v) {
                if (!std::isfinite(x)) return false;
                sq += static_cast<double>(x) * x;
            }
            return sq > 0.81 && sq < 1.21;   // L2 정규화(±10%) — 아니면 서버 값이 이상한 것
        }

        const InMemoryProfileGallery::Profile* find(const InMemoryProfileGallery& g, const std::string& id) {
            for (const auto& p : g.profiles())
                if (p.id == id) return &p;
            return nullptr;
        }

        // merged_from 으로 쓸 수 있는 것: 로컬 unknown 만(Known·서버 출처·파일 편집 Known 은 안 됨)
        bool isLocalUnknown(const InMemoryProfileGallery& g, const std::string& id) {
            const auto* p = find(g, id);
            return p && !p->known && !p->from_server;
        }

        void applyUpsert(InMemoryProfileGallery& g, const SyncUpsert& u, std::size_t expected_dim, SyncApplyResult& r) {
            if (u.profile_id.empty()) return;
            ++r.upserts;
            std::vector<std::string> local;   // 로컬 unknown 인 merged_from (중복·자기 자신 제외)
            for (const auto& m : u.merged_from) {
                if (m.empty() || m == u.profile_id || std::find(local.begin(), local.end(), m) != local.end()) continue;
                if (isLocalUnknown(g, m)) local.push_back(m);
                else {
                    ++r.ignored_merged;   // 없음(축출·병합됨) 또는 로컬 unknown 이 아님 → 무시
                    if (g.has(m))
                        spdlog::warn("profile sync: {} lists {} in merged_from but it is not a local unknown -> ignored",
                                     u.profile_id, m);
                }
            }
            std::size_t next = 0;
            if (const auto* cur = find(g, u.profile_id)) {
                if (!cur->known || !cur->from_server || cur->label != u.display_name) {
                    if (cur->known && !cur->from_server)
                        spdlog::warn("profile sync: server id {} matches a hand-edited known profile -> now server-owned",
                                     u.profile_id);
                    g.markServer(u.profile_id, u.display_name);
                    r.changed = true;
                }
            } else if (!local.empty()) {
                g.adopt(local[0], u.profile_id, u.display_name);
                r.remaps.emplace_back(local[0], u.profile_id);
                next = 1;
                r.changed = true;
            } else {
                const std::size_t want = g.dim() ? g.dim() : expected_dim;
                if (!u.embedding.empty() && want && u.embedding.size() == want && isUnit(u.embedding)) {
                    g.upsertKnown(u.profile_id, u.display_name, u.embedding);
                    g.markServer(u.profile_id, u.display_name);
                    ++r.created_from_embedding;
                    r.changed = true;
                } else {
                    ++r.unmatched;
                    spdlog::warn("profile sync: {} has no local unknown and no usable embedding (dim {} vs {}) -> not "
                                 "matchable yet", u.profile_id, u.embedding.size(), want);
                    return;
                }
            }
            for (; next < local.size(); ++next) {
                if (g.absorb(u.profile_id, local[next])) {
                    r.remaps.emplace_back(local[next], u.profile_id);
                    r.changed = true;
                }
            }
        }
    }

    SyncApplyResult applyProfileChanges(InMemoryProfileGallery& g, const SyncBatch& batch, SyncApplyState& st,
                                        std::size_t expected_dim) {
        SyncApplyResult r;
        if (batch.camera_id.empty()) {
            spdlog::error("profile sync: batch without camera_id -> not applied");
            r.rejected = true;
            return r;
        }
        const bool camera_moved = !g.syncCamera().empty() && g.syncCamera() != batch.camera_id;
        if (!batch.reset && !st.in_reset && !camera_moved && batch.version < g.syncVersion()) {
            spdlog::error("profile sync: version {} is older than the stored {} without reset -> not applied, resync",
                          batch.version, g.syncVersion());
            r.rejected = true;
            r.resync = true;
            st = {};
            return r;
        }
        std::vector<std::string> server_ids;
        for (const auto& p : g.profiles())
            if (p.from_server) server_ids.push_back(p.id);
        if (camera_moved) {   // 다른 카메라의 서버 프로필은 이 카메라와 무관 → 바로 지움
            for (const auto& id : server_ids)
                if (g.remove(id)) r.removed.push_back(id);
            spdlog::info("profile sync: gallery from camera {} -> removed {} server profile(s), local unknowns kept",
                         g.syncCamera(), server_ids.size());
            st = {};
            r.changed = true;
        } else if (batch.reset) {   // mark: 다시 오는지 마지막 페이지까지 본다
            st.in_reset = true;
            st.unseen = server_ids;
            spdlog::info("profile sync: reset -> {} server profile(s) kept until the last page shows which are gone",
                         server_ids.size());
        }
        for (const auto& c : batch.changes) {
            if (st.in_reset)
                st.unseen.erase(std::remove(st.unseen.begin(), st.unseen.end(), c.upsert.profile_id), st.unseen.end());
            if (c.remove) {
                if (g.remove(c.upsert.profile_id)) {
                    r.removed.push_back(c.upsert.profile_id);
                    r.changed = true;
                }
            } else {
                applyUpsert(g, c.upsert, expected_dim, r);
            }
        }
        if (st.in_reset && !batch.has_more) {   // sweep: reset 응답에 끝내 없던 서버 프로필 = 서버에서 사라짐
            for (const auto& id : st.unseen)
                if (g.remove(id)) {
                    r.removed.push_back(id);
                    r.changed = true;
                }
            st = {};
        }
        // reset 진행 중에는 version 을 저장하지 않는다(위 주석). camera 는 바로(camera_moved 정리가 끝났으므로).
        if (st.in_reset) {
            if (batch.camera_id != g.syncCamera()) {
                g.setSync(camera_moved ? 0 : g.syncVersion(), batch.camera_id);
                r.changed = true;
            }
        } else if (batch.version != g.syncVersion() || batch.camera_id != g.syncCamera()) {
            g.setSync(batch.version, batch.camera_id);
            r.changed = true;
        }
        return r;
    }
}
