#pragma once

#include "graph/i_profile_gallery.hpp"
#include "identity/unknown_id_sequence.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace edge::identity {
    /**
     * IProfileGallery 의 인메모리 구현 (선형 탐색).
     *
     * 규모 가정: 홈캠 1대의 프로필은 수십~수백 개 → 512-d 내적 × N 의 선형 탐색이
     *  ANN 인덱스보다 단순하고 충분히 빠르다.
     *  Pinecone 같은 ANN 은 서버 몫.
     *
     * 프로필 대표 임베딩 (prototype):
     *  관측 단위 벡터의 "지수 감쇠 합"을 정규화한 방향. 처음 window 개는 동일 가중
     *  (평균 방향), 그 뒤로는 오래된 관측이 (1 - 1/window) 비율로 잊혀진다.
     *  → 옷·조명이 바뀌는 외형 변화를 천천히 따라가되, 한 번의 오매칭이 대표값을
     *    크게 흔들지 못한다.
     *
     * Top-N 유지 (SRS REQ-02 "자주 등장하는 Top-N 객체 임베딩 유지"):
     *  Unknown 이 max_unknown 을 넘으면 last_seen 이 가장 오래된 Unknown 부터 제거.
     *  Known(사용자 등록)은 제거하지 않는다.
     *
     * 스레드: thread-safe 아님 (orchestrator 단일 스레드).
     */
    class InMemoryProfileGallery : public graph::IProfileGallery {
    public:
        struct Params {
            int prototype_window = 20;      // 동일 가중 관측 수 = 감쇠 시상수
            std::size_t max_unknown = 200;  // Unknown 프로필 상한 (Top-N)
        };

        struct Profile {
            std::string id;
            bool known = false;
            std::string label;              // Known: 사용자가 붙인 이름. Unknown: 빈 값
            std::vector<float> sum;         // 감쇠 합 (누적기)
            std::vector<float> prototype;   // normalize(sum) — 검색에 쓰는 값
            int observations = 0;
            std::uint64_t first_seen_ns = 0;
            std::uint64_t last_seen_ns = 0;
        };

        InMemoryProfileGallery();
        explicit InMemoryProfileGallery(Params params);

        std::vector<graph::ProfileMatch> rank(const std::vector<float>& unit_vec,
                                              std::size_t k) const override;
        std::string addUnknown(const std::vector<float>& unit_vec, std::uint64_t ts_ns) override;
        bool observe(const std::string& profile_id, const std::vector<float>& unit_vec,
                     std::uint64_t ts_ns) override;
        std::size_t size() const override { return profiles_.size(); }

        // ---- 구현 전용 (graph 는 모름) ----
        // Known 등록/갱신: 파일 로드, 이후 서버 동기화(SyncService). 같은 id 는 덮어씀.
        // Unknown 을 같은 id 로 승격할 때도 쓴다 (사용자가 unknown-3 에 이름을 붙인 경우).
        bool upsertKnown(const std::string& id, const std::string& label,
                         const std::vector<float>& unit_vec, std::uint64_t ts_ns = 0);

        const std::vector<Profile>& profiles() const { return profiles_; }  // 영속화/진단
        std::size_t dim() const { return dim_; }
        int nextUnknownSeq() const { return next_unknown_; }
        const Params& params() const { return params_; }

        // ---- 영속화 복원 전용 (gallery_file 이 사용) ----
        // 저장된 프로필 1개를 그대로 복원. prototype 은 sum 에서 다시 계산한다.
        // 거부: 빈 id, 중복 id, 빈 sum, 차원 불일치.
        bool restore(Profile p);
        // unknown-N 번호 카운터. 재시작 후 새 Unknown 이 기존 id 와 겹치지 않게 한다.
        // 시퀀스가 주입돼 있으면 거기에도 반영한다 (갤러리 쪽 기준값 = 저장된 next, 최대 id + 1).
        void setNextUnknownSeq(int seq) {
            next_unknown_ = std::max(next_unknown_, seq);
            if (id_seq_) id_seq_->raiseTo(next_unknown_);
        }

        // unknown-N 발급기 주입 (비소유, nullable = 내부 카운터 — 기존 동작). 수명은 갤러리보다 길어야 한다.
        // 영속 구현(FileUnknownIdSequence)을 넣으면 크래시·전원 차단 뒤에도 번호가 재사용되지 않는다.
        // IProfileGallery 계약(addUnknown)은 그대로라 graph 는 모른다.
        void setIdSequence(IUnknownIdSequence* seq) {
            id_seq_ = seq;
            if (id_seq_) id_seq_->raiseTo(next_unknown_);
        }

    private:
        bool acceptDim(const std::vector<float>& v);  // 첫 벡터로 차원 고정
        void accumulate(Profile& p, const std::vector<float>& v) const;
        void evictUnknownIfNeeded();

        Params params_;
        std::vector<Profile> profiles_;
        std::size_t dim_ = 0;
        int next_unknown_ = 0;            // 갤러리 파일에 저장되는 값. 시퀀스가 있으면 발급 결과를 따라간다
        IUnknownIdSequence* id_seq_ = nullptr;
    };
}