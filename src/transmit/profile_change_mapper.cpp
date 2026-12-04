#include "transmit/profile_change_mapper.hpp"

#include "edge_event.pb.h"   // 빌드 디렉터리(generated)

#include <utility>

namespace edge::transmit {
    namespace pb = edge::event::v1;

    bool toSyncBatch(const pb::ProfileChangesResponse& resp, identity::SyncBatch& out) {
        out.version = resp.version();
        out.reset = resp.reset();
        out.changes.clear();
        out.changes.reserve(static_cast<std::size_t>(resp.changes_size()));
        for (const auto& c : resp.changes()) {
            identity::SyncChange sc;
            sc.version = c.version();
            if (c.has_remove()) {
                sc.remove = true;
                sc.upsert.profile_id = c.remove().profile_id();
                sc.upsert.rebuild_version = c.remove().rebuild_version();   // > 0 = 다시 만들기 쌍의 Remove
            } else if (c.has_upsert()) {
                const auto& u = c.upsert();
                sc.upsert.profile_id = u.profile_id();
                sc.upsert.display_name = u.display_name();
                sc.upsert.rebuild_version = u.rebuild_version();
                sc.upsert.merged_from.assign(u.merged_from().begin(), u.merged_from().end());
                sc.upsert.embedding.assign(u.embedding().begin(), u.embedding().end());
                sc.upsert.sub_embeddings.reserve(static_cast<std::size_t>(u.sub_embeddings_size()));
                for (const auto& v : u.sub_embeddings())   // 검사(차원·norm)·상한은 적용 쪽
                    sc.upsert.sub_embeddings.emplace_back(v.values().begin(), v.values().end());
            } else {
                continue;   // 모르는 변경 종류(새 서버) → 건너뜀
            }
            out.changes.push_back(std::move(sc));
        }
        return resp.has_more();
    }
}
