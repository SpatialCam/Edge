#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace edge::identity {
    class InMemoryProfileGallery;

    /**
     * 서버→엣지 프로필 동기화의 "적용" 단계 (post-freeze G 2단계). proto·gRPC 를 모르는 순수 C++ — 전송 계층
     * (ProfileSyncAgent)이 ProfileChangesResponse 를 이 구조로 옮겨 orchestrator 스레드에서 부른다(갤러리 thread-safe 아님).
     *
     * 규칙 (proto ProfileSyncService 주석 + plans/edge_profile_sync.md 2절 표):
     *  - Upsert, id 가 이미 있음: 이름 갱신·Known·서버 출처 + merged_from 중 로컬에 있는 것을 하위 벡터로 흡수(absorb). 멱등.
     *  - Upsert, id 없음 + merged_from 이 로컬에 있음: 첫 것을 그 id 로 채택(adopt, 관측 누적 유지), 나머지는 흡수.
     *  - Upsert, 둘 다 없음 + embedding 이 있고 차원이 맞음: 그 벡터 하나로 Known 생성(후퇴 경로 — 크래시·축출·재설치).
     *  - Upsert, 아무것도 없음: 이름만 있고 매칭할 벡터가 없다 → 만들지 않음(unmatched). 다음 Upsert 가 채운다.
     *  - Remove: 프로필과 하위 벡터 삭제(없으면 무시).
     *  - reset(첫 페이지에만 옴): 표시만 하고(mark) 받은 것을 적용한 뒤, 마지막 페이지(has_more=false)에서 다시 오지 않은
     *    서버 출처 프로필만 지운다(sweep). 다시 온 프로필은 쌓아 둔 하위 벡터를 그대로 유지하고, 화면 안 트랙도 그대로다
     *    (먼저 다 지우면 등록된 사람이 새 unknown 이 되고 로컬 누적이 사라진다 — 리뷰 G2-2). 로컬 unknown·파일 편집 Known 은 둔다.
     *  - camera 가 저장된 값과 다르면(갤러리 파일을 다른 카메라로 옮김) 그 카메라의 서버 프로필은 바로 지운다(호출자가 since=0).
     *  - reset 이 끝날 때까지(마지막 페이지 전) version 은 저장하지 않는다: 그 사이 종료·크래시하면 다음 실행이 옛 version 으로
     *    물어 reset 을 다시 받는다(진행 상태 SyncApplyState 는 메모리에만 있으므로 — 리뷰 G5-1).
     *  - 거부(아무것도 안 바꿈): camera_id 빈 batch, reset 진행 중이 아닌데 version 이 저장값보다 작음(resync=true →
     *    호출자가 agent.requestResync()).
     *  - merged_from 은 로컬 unknown(Known 아님, 서버 출처 아님)만 채택·흡수한다(proto: "엣지 로컬 Unknown id").
     * 호출 순서 계약: 결과의 remaps 를 먼저(graph.remapProfile), removed 를 나중에(graph.forgetProfile) 적용.
     * 결과의 remaps/removed 는 호출자가 graph 에 그대로 넘긴다(remapProfile / forgetProfile). changed 면 바로 저장
     * (삭제된 생체 벡터가 파일에서도 사라져야 "얼굴 데이터 삭제"가 끝난다).
     */
    struct SyncUpsert {
        std::string profile_id;
        std::string display_name;
        std::vector<std::string> merged_from;
        std::vector<float> embedding;   // L2 정규화 (서버 보관값). 비어 있을 수 있음
    };
    struct SyncChange {
        std::int64_t version = 0;
        bool remove = false;            // true = Remove(profile_id 만 씀)
        SyncUpsert upsert;
    };
    struct SyncBatch {
        std::string camera_id;
        std::vector<SyncChange> changes;
        std::int64_t version = 0;       // 적용 뒤 저장할 version
        bool reset = false;
        bool has_more = false;          // reset sweep 시점(마지막 페이지) 판단용 — agent 가 채움
    };
    // 페이지를 넘는 reset 진행 상태(호출자가 들고 있음, 보통 orchestrator 의 지역 상태 1개)
    struct SyncApplyState {
        bool in_reset = false;
        std::vector<std::string> unseen;   // reset 시작 때 서버 출처였고 아직 다시 오지 않은 id
    };
    struct SyncApplyResult {
        std::vector<std::pair<std::string, std::string>> remaps;   // (옛 로컬 id, 서버 id) → graph.remapProfile(…, known)
        std::vector<std::string> removed;                          // 지운 id → graph.forgetProfile
        int upserts = 0, created_from_embedding = 0, unmatched = 0, ignored_merged = 0;
        bool rejected = false;  // camera 없음 / version 역행 → 적용 안 함
        bool resync = false;    // 역행: since=0 부터 다시 받아야 함
        bool changed = false;   // 갤러리 또는 sync version 이 바뀜 → 바로 저장
    };

    // expected_dim: 갤러리가 비어 차원이 정해지지 않았을 때 embedding 후퇴 경로가 받을 차원(OSNet 512). 갤러리에 벡터가
    // 있으면 갤러리 차원이 우선(재설치 직후 빈 갤러리에서도 서버 임베딩으로 복구되게 — 리뷰 G2-1).
    SyncApplyResult applyProfileChanges(InMemoryProfileGallery& gallery, const SyncBatch& batch, SyncApplyState& state,
                                        std::size_t expected_dim);
}
