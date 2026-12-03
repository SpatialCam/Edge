#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace edge::graph {
    /**
     * 갤러리 검색 결과 1건.
     * score = cosine(질의 임베딩, 프로필 대표 임베딩). 둘 다 L2 정규화 → 내적.
     */
    struct ProfileMatch {
        std::string profile_id;
        float score = -1.0f;
        bool known = false;   // true = 사용자 등록 프로필, false = 임시 Unknown 프로필
    };

    /**
     * 정체성 갤러리 계약 — SpatioTemporalGraph 가 의존하는 추상 (DIP, IReIdExtractor 와 같은 원칙).
     *
     * 설계문서의 RedisLocalCache.findSimilarEmbedding() :
     *  InMemoryProfileGallery (+ 파일 영속화)
     *  이후: Redis 백엔드, 서버(Pinecone) 동기화로 Known 프로필 수신
     * graph 는 "가장 닮은 프로필 / 새 Unknown 만들기 / 관측 반영" 만 안다.
     *
     * 계약:
     *  - 임베딩은 L2 정규화된 벡터. 차원이 갤러리와 다르면 rank 는 빈 결과, 쓰기는 무시.
     *  - thread-safe 아님. orchestrator 단일 스레드 (graph 와 같음).
     */
    class IProfileGallery {
    public:
        virtual ~IProfileGallery() = default;

        // 유사도 내림차순 상위 k 개. 갤러리가 비면 빈 벡터.
        virtual std::vector<ProfileMatch> rank(const std::vector<float>& unit_vec,
                                               std::size_t k) const = 0;

        // 매칭 실패 → 임시 Unknown 프로필 생성. 새 profile_id 반환 (예: "unknown-3f9a0c17e2b84d56").
        virtual std::string addUnknown(const std::vector<float>& unit_vec,
                                       std::uint64_t ts_ns) = 0;

        // 매칭 성공 → 프로필 대표 임베딩에 관측 반영 (외형 변화 추적) + last_seen 갱신.
        // 없는 id 면 false.
        virtual bool observe(const std::string& profile_id, const std::vector<float>& unit_vec,
                             std::uint64_t ts_ns) = 0;

        // 매칭됐지만 대표 임베딩은 그대로 둘 때(경계 점수, ReIdPolicy::observe_margin): last_seen 만 갱신한다.
        // 안 하면 경계 점수로만 맞는 사람이 "오래 안 본 프로필"로 남아 Top-N 축출에서 먼저 빠진다.
        // 기본 구현 = 아무것도 안 함(false) — last_seen 을 쓰지 않는 구현·테스트 대역용. 없는 id 면 false.
        virtual bool touch(const std::string& /*profile_id*/, std::uint64_t /*ts_ns*/) { return false; }

        virtual std::size_t size() const = 0;
    };
}