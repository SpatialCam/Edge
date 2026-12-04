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
     *  - Upsert A, id 가 이미 있음: 이름 갱신·Known·서버 출처 + merged_from 중 로컬에 있는 것을 하위 벡터로 흡수(absorb). 멱등.
     *    embedding·sub_embeddings 는 쓰지 않는다(엣지가 쌓은 관측이 서버 사본보다 낫다).
     *  - Upsert B, id 없음: 서버 벡터로 만든다 — sub_embeddings 중 쓸 수 있는 원소마다 하위 벡터 1개(앞에서 max_subs 개까지),
     *    하나도 없으면 embedding 1개(후퇴 — 옛 서버·크래시·축출·재설치). 그다음 merged_from 중 로컬에 있는 것을 흡수한다.
     *    서버 벡터가 하나도 없으면 로컬 첫 것을 그 id 로 채택(adopt, 관측 누적 유지)하고 나머지를 흡수한다.
     *    서버 하위 벡터는 단위 길이로 다시 맞춘 값, observations 1, last_matched 0 으로 시작한다(서버 값은 UnknownDetected 때의 벡터 1개 = 관측 1회 무게,
     *    매칭 기록 없음). 갤러리에는 받은 순서의 역순(오래된 후보가 앞)으로 넣는다: 상한을 넘겨 버릴 때 동률이면 앞에서부터
     *    버리므로(trimSubs) 서버 사본 중 가장 오래된 후보가 먼저 빠지고, 뒤에 붙는 로컬 관측은 남는다.
     *  - Upsert, 서버 벡터도 로컬 unknown 도 없음: 이름만 있고 매칭할 벡터가 없다 → 만들지 않음(unmatched). 다음 Upsert 가 채운다.
     *  - 쓸 수 있는 벡터(embedding·sub_embeddings 원소 공통): 차원 = 갤러리 차원(비었으면 expected_dim), 모든 값 유한,
     *    제곱합이 (0.81, 1.21) 안(= L2 norm 0.9–1.1, 경계 제외). 아니면 그 벡터만 버리고 센다(bad_vectors).
     *  - 다시 만들기(사용자가 합쳐진 후보를 뺌) = 한 응답 안의 Remove(p) 다음 Upsert(p): Remove 가 p 를 지우므로 Upsert 는 B 로
     *    새로 만든다. p 가 없으면 Remove 는 무시된다. reset·since=0 응답 안에서도 같다(쌍에 나온 p 는 sweep 대상이 아니다).
     *    graph 에는 forget(p) 가 먼저, 그 Upsert 의 remap(u → p) 이 나중에 간다(graph_ops 순서) → p 였던 화면 안 트랙은 새 p 와
     *    다시 맞춰 보고(뺀 후보였던 사람은 새 unknown), 함께 흡수된 로컬 u 의 트랙·머묾 상태는 p 로 남는다.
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
     * graph 반영: 결과의 graph_ops 를 그 순서대로(= 변경이 적용된 순서) 넘긴다 — applyGraphOps. 순서가 뜻을 가진다:
     *   Upsert(p ← u) 다음 Remove(p) 는 remap 뒤 forget(그 사람은 지워짐), 다시 만들기 쌍 Remove(p) 다음 Upsert(p ← u) 는
     *   forget 뒤 remap(u 의 트랙은 p 로 남음). remaps·removed 는 같은 내용을 종류별로 모은 것(집계·로그용)이다.
     * changed 면 바로 저장
     * (삭제된 생체 벡터가 파일에서도 사라져야 "얼굴 데이터 삭제"가 끝난다).
     */
    struct SyncUpsert {
        std::string profile_id;
        std::string display_name;
        std::vector<std::string> merged_from;
        std::vector<float> embedding;   // L2 정규화 (서버 보관값 = 묶인 후보의 평균 방향). 비어 있을 수 있음
        std::vector<std::vector<float>> sub_embeddings;   // 묶인 후보마다 1개, 최근 감지가 앞 (proto ReIdVector)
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
    // graph 에 넘길 일 하나. forget: id 를 잊는다(graph.forgetProfile). 아니면 id → to 로 바꾼다(graph.remapProfile(…, known)).
    struct SyncGraphOp {
        bool forget = false;
        std::string id;
        std::string to;
    };
    struct SyncApplyResult {
        std::vector<SyncGraphOp> graph_ops;                        // 적용 순서 그대로 — applyGraphOps 로 넘긴다
        std::vector<std::pair<std::string, std::string>> remaps;   // (옛 로컬 id, 서버 id) — graph_ops 의 remap 들
        std::vector<std::string> removed;                          // 지운 id — graph_ops 의 forget 들
        int upserts = 0, created_from_embedding = 0, unmatched = 0, ignored_merged = 0;
        int created_from_subs = 0;   // sub_embeddings 로 만든 프로필 수 (created_from_embedding 과 겹치지 않음)
        int bad_vectors = 0;         // 적용 B 에서 버린 서버 벡터 수 (차원·유한·norm)
        bool rejected = false;  // camera 없음 / version 역행 → 적용 안 함
        bool resync = false;    // 역행: since=0 부터 다시 받아야 함
        bool changed = false;   // 갤러리 또는 sync version 이 바뀜 → 바로 저장
    };

    // expected_dim: 갤러리가 비어 차원이 정해지지 않았을 때 embedding 후퇴 경로가 받을 차원(OSNet 512). 갤러리에 벡터가
    // 있으면 갤러리 차원이 우선(재설치 직후 빈 갤러리에서도 서버 임베딩으로 복구되게 — 리뷰 G2-1).
    SyncApplyResult applyProfileChanges(InMemoryProfileGallery& gallery, const SyncBatch& batch, SyncApplyState& state,
                                        std::size_t expected_dim);

    // graph_ops 를 순서대로 graph 에 반영한다(orchestrator 스레드, 프레임 사이). Graph = SpatioTemporalGraph
    // (forgetProfile(id) / remapProfile(old, new, known) 만 쓴다 — 이 헤더가 graph 를 모르게 template).
    template <class Graph>
    void applyGraphOps(Graph& graph, const SyncApplyResult& r) {
        for (const auto& op : r.graph_ops) {
            if (op.forget) graph.forgetProfile(op.id);
            else graph.remapProfile(op.id, op.to, true);
        }
    }
}
