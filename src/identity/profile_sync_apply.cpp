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

        void applyUpsert(InMemoryProfileGallery& g, const SyncUpsert& u, SyncApplyResult& r) {
            if (u.profile_id.empty()) return;
            ++r.upserts;
            std::vector<std::string> local;   // 로컬에 남아 있는 merged_from (중복·자기 자신 제외)
            for (const auto& m : u.merged_from) {
                if (m.empty() || m == u.profile_id || std::find(local.begin(), local.end(), m) != local.end()) continue;
                if (g.has(m)) local.push_back(m);
                else ++r.ignored_merged;   // 이미 축출·병합됨 → 무시(proto)
            }
            std::size_t next = 0;
            if (g.has(u.profile_id)) {
                g.markServer(u.profile_id, u.display_name);
                r.changed = true;
            } else if (!local.empty()) {
                g.adopt(local[0], u.profile_id, u.display_name);
                r.remaps.emplace_back(local[0], u.profile_id);
                next = 1;
                r.changed = true;
            } else if (!u.embedding.empty() && u.embedding.size() == g.dim() && isUnit(u.embedding)) {
                g.upsertKnown(u.profile_id, u.display_name, u.embedding);
                g.markServer(u.profile_id, u.display_name);
                ++r.created_from_embedding;
                r.changed = true;
            } else {
                ++r.unmatched;
                spdlog::warn("profile sync: {} ('{}') has no local unknown and no usable embedding (dim {} vs gallery {}) "
                             "-> not matchable yet", u.profile_id, u.display_name, u.embedding.size(), g.dim());
                return;
            }
            for (; next < local.size(); ++next) {
                if (g.absorb(u.profile_id, local[next])) {
                    r.remaps.emplace_back(local[next], u.profile_id);
                    r.changed = true;
                }
            }
        }
    }

    SyncApplyResult applyProfileChanges(InMemoryProfileGallery& g, const SyncBatch& batch) {
        SyncApplyResult r;
        const bool camera_moved = !g.syncCamera().empty() && g.syncCamera() != batch.camera_id;
        if (batch.reset || camera_moved) {
            std::vector<std::string> server_ids;
            for (const auto& p : g.profiles())
                if (p.from_server) server_ids.push_back(p.id);
            for (const auto& id : server_ids)
                if (g.remove(id)) r.removed.push_back(id);
            spdlog::info("profile sync: {} -> removed {} server profile(s), local unknowns kept",
                         batch.reset ? "reset" : "gallery from another camera", server_ids.size());
            r.changed = true;
        }
        for (const auto& c : batch.changes) {
            if (c.remove) {
                if (g.remove(c.upsert.profile_id)) {
                    r.removed.push_back(c.upsert.profile_id);
                    r.changed = true;
                }
            } else {
                applyUpsert(g, c.upsert, r);
            }
        }
        if (batch.version != g.syncVersion() || batch.camera_id != g.syncCamera()) {
            g.setSync(batch.version, batch.camera_id);
            r.changed = true;
        }
        return r;
    }
}
