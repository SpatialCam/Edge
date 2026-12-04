#pragma once

#include "identity/profile_sync_apply.hpp"

namespace edge::event::v1 { class ProfileChangesResponse; }   // proto 생성 클래스

namespace edge::transmit {
    /**
     * ProfileChangesResponse → identity::SyncBatch (순수 변환 — 채널·RPC 없음, GrpcProfileChangesSource 가 쓴다).
     *  - changes 는 받은 순서 그대로(다시 만들기 쌍 Remove → Upsert 의 순서가 뜻을 가진다). 변경 종류를 모르는 항목
     *    (새 서버의 oneof)은 건너뛴다.
     *  - Upsert: profile_id, display_name, merged_from, embedding, sub_embeddings(ReIdVector.values 마다 벡터 1개, 빈 원소도
     *    자리 그대로). 차원·norm 검사와 max_subs 상한은 적용 쪽(applyProfileChanges)이 한다.
     *  - rebuild_version: Upsert 의 값, Remove 의 값(> 0 = 다시 만들기 쌍의 Remove) 모두 SyncUpsert.rebuild_version 으로.
     *  - version, reset 을 옮긴다. camera_id·has_more 는 채우지 않는다(agent 가 채움).
     * @return 응답의 has_more
     */
    bool toSyncBatch(const event::v1::ProfileChangesResponse& resp, identity::SyncBatch& out);
}
