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
     *  - reset: 서버 출처 프로필을 먼저 전부 지우고 받은 것으로 다시 채운다. 로컬 unknown·파일 편집 Known 은 둔다.
     *  - camera 가 저장된 값과 다르면(갤러리 파일을 다른 카메라로 옮김) 호출자가 since=0 으로 묻고 reset 처럼 다룬다.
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
    };
    struct SyncApplyResult {
        std::vector<std::pair<std::string, std::string>> remaps;   // (옛 로컬 id, 서버 id) → graph.remapProfile(…, known)
        std::vector<std::string> removed;                          // 지운 id → graph.forgetProfile
        int upserts = 0, created_from_embedding = 0, unmatched = 0, ignored_merged = 0;
        bool changed = false;   // 갤러리 또는 sync version 이 바뀜 → 바로 저장
    };

    SyncApplyResult applyProfileChanges(InMemoryProfileGallery& gallery, const SyncBatch& batch);
}
