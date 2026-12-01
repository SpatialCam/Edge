#pragma once

#include "graph/i_depth_query.hpp"
#include "graph/track.hpp"

#include <opencv2/core/types.hpp>

#include <cstdint>
#include <deque>
#include <map>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace edge::graph {

    /**
     * 가구 기준 위치 (REQ-03 "소파 위에서", "TV 앞에서" 검색) — Proto EventDTO.places.
     *
     * 관계는 같은 프레임 안에서만 판정한다: 2D 배치(겹침, 발끝 위치) + 상대 깊이 비교(주체 대 가구).
     * 상대 깊이는 프레임마다 스케일이 흔들리지만(초 단위 drift) 같은 프레임 안의 두 물체 비교는 그 흔들림을
     * 상당 부분 상쇄한다(완전하지는 않음 — Depth Anything 출력은 스케일 + 오프셋).
     *
     * 근거 [실측-MX450 오프라인, dog1·dog2·스톡 영상]: 소파 위 사람·개의 깊이비(z주체/z가구)는 0.77~2.2 로 넓다
     * (소파 앞쪽이 기대앉은 사람보다 가깝다) → ON 은 2D 발끝 규칙이 주, 깊이는 "앞"·"뒤"를 가르는 데 쓴다.
     * τ_front(앞 판정 깊이비)는 검증 영상으로 보정할 설정값이다.
     */
    enum class PlaceRelation { On, InFront };

    struct PlaceObject {
        int class_id = -1;          // COCO (couch/bed 는 실제 라벨 그대로)
        cv::Rect box;               // 원본 프레임 px
        PlaceRelation relation = PlaceRelation::On;
    };

    struct PlaceParams {
        bool enabled = true;
        // 대상 클래스 → 허용 관계 (비트: 1 = ON, 2 = IN_FRONT). 기본: 사용자 결정(2026-12-01, 비교 가능한 것 전부).
        //  tv·microwave 는 ON 금지(벽걸이·작음). toilet 은 포함(시연·데이터에서는 제외).
        std::map<int, int> classes{{57, 3}, {59, 3}, {56, 3}, {13, 3}, {60, 3}, {62, 2},
                                   {72, 3}, {69, 3}, {71, 3}, {61, 3}, {68, 2}};
        // 같은 물체를 두 라벨로 잡는 그룹(같은 소파가 couch·bed 로 같이 검출 — dog1 8%, dog2 13%).
        std::vector<std::set<int>> same_object_groups{{57, 59}};
        float same_object_iou = 0.5f;

        // ---- 캐시 (오검출 깜빡임 거르기) ----
        float min_conf = 0.35f;
        std::map<int, float> class_min_conf{{62, 0.5f}};   // tv: 창문·모니터 오검출이 잦아 더 높게
        float persist_sec = 1.5f;     // 처음 본 뒤 이만큼 지나야 판정에 씀
        float persist_ratio = 0.6f;   // 그 사이 관측된 프레임 비율 하한
        float keep_sec = 3.0f;        // 가려져(사람이 앉아서) 안 보여도 이만큼 유지
        float box_ema = 0.2f;         // 박스 지수 평균 가중 (새 관측 쪽)

        // ---- 판정 (초안 — 검증 영상으로 보정) ----
        float overlap_on = 0.5f;      // 넓이(주체∩가구) / 넓이(주체)
        float overlap_front = 0.2f;
        float foot_gap_on = 0.02f;    // (가구 아래끝 − 주체 아래끝) / 가구 높이 — 양수 = 발끝이 가구 안쪽
        float tau_front = 0.6f;       // z주체/z가구 < 이 값이면 주체가 확실히 가깝다(앞)
        float tau_behind = 2.5f;      // > 이 값이면 뒤 (보고하지 않음)
        // 화면 속 사람·창 너머 사람: tv 박스 안에 이 비율 이상 들어가고 tv 보다 충분히 작으면 관계 없음
        std::set<int> screen_classes{62};
        float screen_contained = 0.9f;
        float screen_area_ratio = 0.5f;

        // ---- 시간 안정화 ----
        float majority_sec = 1.0f;    // 이벤트 시점 다수결 창
        float majority_ratio = 0.6f;  // 창 안 프레임 중 이 비율 이상이어야 관계로 인정
        int max_per_event = 2;
    };

    // 한 프레임의 판정 결과 1개 (가구 캐시 키 + 관계)
    struct PlaceVote {
        int key = -1;
        PlaceRelation relation = PlaceRelation::On;
        bool operator<(const PlaceVote& o) const {
            return key != o.key ? key < o.key : static_cast<int>(relation) < static_cast<int>(o.relation);
        }
    };

    /**
     * 가구 캐시. tracker 가 이미 유지하는 트랙 중 대상 클래스만 모아, 지속 검출·관측률로 오검출 깜빡임을 거르고
     * 박스를 지수 평균한다. 같은 물체의 이중 라벨(couch·bed)은 한 항목으로 합친다. 단일 스레드(orchestrator).
     */
    class PlaceCache {
    public:
        struct Entry {
            int key = -1;
            cv::Rect2f box;
            std::uint64_t first_ns = 0, last_ns = 0;
            long long seen = 0, total = 0;      // 처음 본 뒤 관측된 프레임 / 전체 프레임
            std::map<int, long long> class_votes;
            float conf = 0.0f;                  // 최근 관측 confidence
            int classId() const;                // 가장 많이 나온 라벨
            cv::Rect rect() const;
        };

        explicit PlaceCache(PlaceParams p = {});
        // 매 프레임 tracker 갱신 뒤에 한 번. 이번 프레임 관측된(missed=0) 대상 클래스 트랙만 반영.
        void update(const std::unordered_map<int, Track>& tracks, std::uint64_t ts_ns);
        // 지금 판정에 쓸 수 있는 가구 (지속·관측률·conf 통과, keep_sec 안)
        std::vector<const Entry*> stable(std::uint64_t ts_ns) const;
        // 키의 마지막 정보 (이벤트에 실을 class·box). 사라진 지 오래된 키도 한동안 남는다(긴 체류 다수결용).
        const Entry* find(int key) const;
        bool allowed(int class_id, PlaceRelation r) const;
        const PlaceParams& params() const { return p_; }
        void clear();

    private:
        PlaceParams p_;
        std::map<int, Entry> entries_;            // key → 항목
        std::unordered_map<int, int> track_key_;  // tracker track_id → key (이중 라벨은 같은 key)
        int next_key_ = 1;
    };

    // 판정 1회 진단값 (debug 로그·시험용)
    struct PlaceJudge {
        int key = -1;
        float overlap = 0.0f, foot_gap = 0.0f;
        float zr = -1.0f;                         // z주체/z가구, -1 = 깊이 없음
        int relation = -1;                        // -1 없음, 0 ON, 1 IN_FRONT, 2 BEHIND(보고 안 함), 3 화면 속
    };

    // 주체 1개 × 가구들 판정. 깊이 질의가 없으면 IN_FRONT 는 보류(ON 은 2D 로).
    std::vector<PlaceVote> judgePlaces(const cv::Rect& subject, const std::vector<const PlaceCache::Entry*>& furniture,
                                       const IDepthQuery* depth, const PlaceCache& cache,
                                       std::vector<PlaceJudge>* diag = nullptr);

    // 시간 안정화된 관계: 주체 트랙별 최근 판정 기록 + 구간 누계.
    struct PlaceHistory {
        std::deque<std::pair<std::uint64_t, std::vector<PlaceVote>>> recent;   // majority_sec 창 (+ 여유)
        void push(std::uint64_t ts_ns, std::vector<PlaceVote> votes, std::uint64_t keep_ns);
        // [from, to] 구간 (to 포함 여부 지정) 프레임 중 ratio 이상인 관계 → 많이 나온 순
        std::vector<PlaceVote> majority(std::uint64_t from_ns, std::uint64_t to_ns, bool include_to, float ratio) const;
    };

    // 구간(체류) 누계 — Loitering ENDED 의 "체류 구간 다수결"
    struct PlaceTally {
        std::map<PlaceVote, long long> counts;
        long long frames = 0;
        void add(const std::vector<PlaceVote>& votes);
        void merge(const PlaceTally& o);
        std::vector<PlaceVote> majority(float ratio) const;
    };

    // 다수결 결과 → 이벤트에 실을 PlaceObject (캐시의 class·box, max 개)
    std::vector<PlaceObject> toPlaceObjects(const std::vector<PlaceVote>& votes, const PlaceCache& cache, int max);

    // " on couch" / " in front of tv" (describe() 용, COCO 영문 이름)
    std::string describePlaces(const std::vector<PlaceObject>& places);
    const char* cocoName(int class_id);

}
