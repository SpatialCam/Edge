#pragma once

#include "graph/i_profile_gallery.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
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
     * 하위 대표 벡터 여러 개 (멀티 프로토타입, post-freeze G — 사용자 결정 12-03):
     *  프로필 하나가 대표 벡터(Sub)를 최대 max_subs(8)개 가진다. 옷이 바뀌어 생긴 unknown 둘(아빠-검정, 아빠-초록)을
     *  사용자가 한 사람으로 합치면(absorb) 각자의 벡터를 하위 벡터로 그대로 옮긴다 — 하나로 평균하면 어느 옷과도 덜
     *  닮게 된다. rank 점수 = 하위 벡터 중 최고, observe = 가장 닮은 하위 벡터에만 반영. 상한을 넘으면 가장 오래
     *  매칭 안 된 하위 벡터부터 버린다. 하위 벡터가 1개인 프로필은 이전(단일 대표 벡터)과 똑같이 동작한다.
     *  대가: 하위 벡터가 늘면 남과 오결합할 확률도 오른다(둘 다 검정 상의) → 합치는 것은 사용자 결정으로만.
     *
     * Top-N 유지 (SRS REQ-02 "자주 등장하는 Top-N 객체 임베딩 유지"):
     *  Unknown 이 max_unknown 을 넘으면 last_seen 이 가장 오래된 Unknown 부터 제거.
     *  Known(사용자 등록)은 제거하지 않는다.
     *
     * Unknown id: "unknown-<16자리 16진수>" 64비트 무작위 (identity/unknown_id.hpp). 갤러리 안의 id 와
     *  겹치면 kMaxIdRegenerations 번까지 다시 뽑고, 그래도 겹치면 Unknown 을 만들지 않는다(빈 id).
     *  예전 unknown-N 은 파일에서 읽힌 그대로 두고 계속 매칭한다(서버에 이미 있는 id).
     *
     * 스레드: thread-safe 아님 (orchestrator 단일 스레드).
     */
    class InMemoryProfileGallery : public graph::IProfileGallery {
    public:
        struct Params {
            int prototype_window = 20;      // 동일 가중 관측 수 = 감쇠 시상수
            std::size_t max_unknown = 200;  // Unknown 프로필 상한 (Top-N)
            std::size_t max_subs = 8;       // 프로필당 하위 대표 벡터 상한 (>= 1)
        };

        struct Sub {
            std::vector<float> sum;         // 감쇠 합 (누적기)
            std::vector<float> prototype;   // normalize(sum) — 검색에 쓰는 값
            int observations = 0;
            std::uint64_t last_matched_ns = 0;   // 상한 초과 시 버릴 순서 (저장 안 함 — steady 시각)
        };

        struct Profile {
            std::string id;
            bool known = false;
            std::string label;              // Known: 사용자가 붙인 이름. Unknown: 빈 값
            bool from_server = false;       // 서버 동기화로 생긴/바뀐 프로필 (reset 때 지움). 파일 편집 Known 은 false
            // 마지막으로 적용한 ProfileUpsert.rebuild_version (서버가 그 프로필을 다시 만든 version, 없으면 0 — proto "다시 만들기").
            // 프로필과 함께 저장·삭제된다 → 벡터와 이 값은 항상 같은 파일 쓰기에 실린다(크래시하면 함께 옛값).
            std::int64_t rebuild_version = 0;
            std::vector<Sub> subs;          // 하위 대표 벡터 (1..max_subs)
            int observations = 0;           // 하위 벡터 관측 합 (진단)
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
        // last_seen 만 갱신 (prototype·observations 그대로) → Top-N 축출 순서에만 반영
        bool touch(const std::string& profile_id, std::uint64_t ts_ns) override;
        std::size_t size() const override { return profiles_.size(); }

        // ---- 구현 전용 (graph 는 모름) ----
        // Known 등록/갱신: 파일 로드, 이후 서버 동기화(SyncService). 같은 id 는 덮어씀.
        // Unknown 을 같은 id 로 승격할 때도 쓴다 (사용자가 unknown-3 에 이름을 붙인 경우).
        bool upsertKnown(const std::string& id, const std::string& label,
                         const std::vector<float>& unit_vec, std::uint64_t ts_ns = 0);

        // source 프로필의 하위 벡터를 target 으로 옮기고 source 를 지운다(사용자가 두 프로필을 한 사람으로 합침 —
        // 서버 동기화의 merged_from). 상한을 넘으면 가장 오래 매칭 안 된 하위 벡터부터 버린다(재시작 직후엔 모두 0 →
        // 관측이 적은 것부터). last_seen 은 큰 쪽, first_seen 은 작은 쪽. 어느 한쪽이 Known 이면 결과도 Known.
        // 거부: 같은 id, 없는 id.
        // 호출자 몫(동기화 2단계): 직후 저장(지운 source 의 생체 벡터가 파일에서도 사라지게), 살아 있는 트랙의
        // source id → target id 변경, orchestrator 스레드에서 부르기(thread-safe 아님).
        bool absorb(const std::string& target_id, const std::string& source_id);

        // 프로필과 하위 벡터를 지운다(서버 Remove — 사용자가 그 사람을 삭제). 호출자가 바로 저장해야 파일에서도 사라진다.
        bool remove(const std::string& id);
        // source 프로필의 id 를 new_id 로 바꾸고 Known·label·from_server 로 만든다(서버가 merged_from 으로 새 등록 프로필을
        // 만들 때 첫 로컬 unknown 을 그대로 쓰기 — 관측 누적 유지). 거부: source 없음, new_id 가 이미 있음, 빈 값.
        bool adopt(const std::string& source_id, const std::string& new_id, const std::string& label);
        // 있으면 Known·label·from_server 로 표시(이름 변경). 없으면 false.
        bool markServer(const std::string& id, const std::string& label);
        // 적용한 rebuild_version 기록(서버 동기화 적용 전용). 없으면 false.
        bool setRebuildVersion(const std::string& id, std::int64_t version);
        bool has(const std::string& id) const { return hasId(id); }
        // 서버 동기화 상태 — 갤러리 파일에 함께 저장(한 번의 rename 이라 내용과 어긋나지 않음, proto 계약)
        std::int64_t syncVersion() const { return sync_version_; }
        const std::string& syncCamera() const { return sync_camera_; }
        void setSync(std::int64_t version, std::string camera) { sync_version_ = version; sync_camera_ = std::move(camera); }

        const std::vector<Profile>& profiles() const { return profiles_; }  // 영속화/진단
        std::size_t dim() const { return dim_; }
        const Params& params() const { return params_; }

        // Unknown id 충돌 시 다시 뽑는 횟수 (사용자 결정). 64비트라 실제로는 일어나지 않는다.
        static constexpr int kMaxIdRegenerations = 3;
        // id 생성기 주입 (테스트용). 빈 함수 = 기본(randomUnknownBits — getrandom).
        using IdGenerator = std::function<std::uint64_t()>;
        void setIdGenerator(IdGenerator gen) { id_gen_ = std::move(gen); }
        long long idCollisions() const { return id_collisions_; }   // 겹쳐서 다시 뽑은 횟수 (진단)

        // ---- 영속화 복원 전용 (gallery_file 이 사용) ----
        // 저장된 프로필 1개를 그대로 복원. 하위 벡터의 prototype 은 sum 에서 다시 계산한다.
        // 거부: 빈 id, 중복 id, 하위 벡터 없음·max_subs 초과, 빈 sum, 차원 불일치.
        bool restore(Profile p);
        // 예전 unknown-N 카운터 (갤러리 파일의 next_unknown). 무작위 id 로 바뀐 뒤에는 발급에 쓰지 않고,
        // 읽은 값을 그대로 다시 저장만 한다 → 이 갤러리를 예전 엣지로 롤백해도 옛 번호와 겹치지 않는다.
        int legacyNextUnknown() const { return legacy_next_unknown_; }
        void setLegacyNextUnknown(int next) { legacy_next_unknown_ = std::max(legacy_next_unknown_, next); }

    private:
        bool acceptDim(const std::vector<float>& v);  // 첫 벡터로 차원 고정
        void accumulate(Sub& s, const std::vector<float>& v) const;
        // 가장 닮은 하위 벡터에 관측 반영 (없으면 새로 만듦)
        void observeInto(Profile& p, const std::vector<float>& v, std::uint64_t ts_ns) const;
        void trimSubs(Profile& p) const;
        void evictUnknownIfNeeded();
        bool hasId(const std::string& id) const;

        Params params_;
        std::vector<Profile> profiles_;
        std::size_t dim_ = 0;
        int legacy_next_unknown_ = 0;
        std::int64_t sync_version_ = 0;
        std::string sync_camera_;
        IdGenerator id_gen_;
        long long id_collisions_ = 0;
    };
}