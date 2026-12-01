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
        // 인정된 항목과는 포함률(교집합 / 작은 쪽)로도 잇는다 — 사람이 앉아 소파 일부만 검출되면 IoU 가 낮다
        float same_object_contain = 0.8f;
        // 주체(사람·반려동물) 클래스 — 가구를 가리는 쪽. graph 가 event_classes 로 채운다(비면 기본).
        std::set<int> subject_classes{0, 15, 16};

        // ---- 캐시 (오검출 깜빡임 거르기) ----
        float min_conf = 0.35f;       // 클래스별 하한과 둘 중 큰 값을 쓴다
        // tv: 창문·모니터 오검출이 잦아 더 높게. microwave: 가구 없는 장면(long.mp4)에서 높이 있는 물체가 전자레인지로
        // 잡혀 "앞" 판정 319건 [실측-Jetson] — 진위 확인 전까지 tv 와 같은 하한
        std::map<int, float> class_min_conf{{62, 0.5f}, {68, 0.5f}};
        float persist_sec = 1.5f;     // 처음 본 뒤 이만큼 지나야 판정에 씀 (한 번 인정되면 아래 유지 규칙)
        float persist_ratio = 0.6f;   // 그 사이 관측된 프레임 비율 하한
        float keep_sec = 3.0f;        // 인정 전 항목: 이만큼 안 보이면 지운다
        // 인정된 가구는 카메라가 고정이라 거의 움직이지 않는다 → 주체가 겹쳐 가리는 동안은(앉아 있는 몇 시간이라도)
        // 계속 유지한다. 안 보이면서 아무 주체도 겹치지 않은 상태가 이만큼 이어지면 "없어짐"(의자를 옮김)으로 보고
        // 인정을 푼다 — 옛 자리에 유령 가구가 남아 IN_FRONT 를 만들지 않게.
        // 한계: 사람이 서 있는 자리의 가구를 치우면, 그 사람이 겹쳐 있는 동안은 "가려짐" 과 구분할 수 없어 남는다.
        float unseen_release_sec = 10.0f;
        // 가려짐 판정: 주체 박스의 overlap_front 이상이 가구와 겹치거나, 가구 넓이의 이 비율 이상을 주체가 덮음
        float occluded_furniture_frac = 0.2f;
        // 인정이 풀린 항목은 이만큼 key 를 남겨 둔다 — 같은 자리에서 다시 검출되면 옛 key 를 이어받는다(재인정 필요)
        float released_forget_sec = 600.0f;
        float box_ema = 0.2f;         // 박스 지수 평균 가중 (새 관측 쪽)

        // ---- 판정 (초안 — 검증 영상으로 보정) ----
        float overlap_on = 0.5f;      // 넓이(주체∩가구) / 넓이(주체)
        float overlap_front = 0.2f;
        float foot_gap_on = 0.02f;    // (가구 아래끝 − 주체 아래끝) / 가구 높이 — 양수 = 발끝이 가구 안쪽
        // 아래가 비어 있는 가구(식탁·의자·벤치): ON = 윗면에 올라섬 — 주체 아래끝이 가구 위쪽 on_max_bottom_frac 안이고
        // 주체 폭의 절반 이상이 가구 위 (면적 겹침 overlap_on 은 요구하지 않음: 식탁 위 고양이는 몸이 박스 위로 나온다).
        // 밑에 들어간 반려동물은 아래끝이 아래쪽이라 제외. 소파·침대에는 적용하지 않는다 — 실측(dog1·dog2)에서 소파 위
        // 사람·개의 아래끝은 소파 높이의 65~80 % 지점이라 이 규칙을 쓰면 실제 "위" 를 놓친다.
        //  반려동물(pet_classes)에만 적용한다 — 사람이 의자·벤치에 앉으면 발이 바닥이라 이 규칙으론 절대 ON 이 아니다.
        std::set<int> open_below_classes{60, 56, 13};
        std::set<int> pet_classes{15, 16};
        // 사람(반려동물이 아닌 주체)에게 ON 을 낼 수 있는 가구 — 앉거나 눕는 가구만. 식탁·냉장고·오븐·싱크는 사람이
        // "위" 에 있을 일이 없는데, 그 뒤에 서서 아랫몸이 가려지면 일반 ON 규칙(겹침·발끝·깊이비)에 걸려 "식탁 위" 로
        // 나가는 경로가 있었다 → 그 가구는 사람에게 ON 금지(같은 프레임의 IN_FRONT 판정은 그대로). 반려동물은 무관.
        // PLACE_CLASSES 와의 관계: PLACE_CLASSES 는 판정할 가구와 그 허용 관계(classes 표)를 정하고, 이 표는 그 위에서
        // 사람 주체의 ON 만 한 번 더 거른다 — PLACE_CLASSES 로 새 class 를 넣어도 여기 없으면 사람에게는 앞만 나온다.
        std::set<int> person_on_classes{57, 56, 59, 13, 61};
        float on_max_bottom_frac = 0.5f;                                   // 식탁 등 기본
        std::map<int, float> on_max_bottom_frac_by_class{{56, 0.75f}, {13, 0.75f}};   // 의자·벤치 좌석은 높이 50~65 %
        float pet_top_rise = 0.1f;        // 아래끝이 가구 윗변보다 가구 높이의 이만큼 위여도 됨 (식탁 윗변 = 먼 쪽 모서리)
        float pet_top_zr_max = 1.5f;      // 깊이가 있으면 반려동물이 가구보다 이만큼 이상 멀면 "뒤에서 아랫몸이 가려짐"
        // 착석 완충: 발을 바닥에 대고 앉으면 주체 아래끝이 가구 아래끝 근처나 조금 아래라 발끝 규칙(foot_gap_on)에
        // 걸리지 않는다. 앉는 가구(seat_classes)에서 겹침이 크고(overlap_on) 아래끝이 가구 아래끝보다 seat_gap_min 이상
        // 내려가지 않았고 깊이도 가구와 비슷하면(zr ≥ tau_front) ON. 깊이가 없으면 적용하지 않음. 값은 검증 영상으로 보정.
        std::set<int> seat_classes{57, 59, 56, 13};
        float seat_gap_min = -0.15f;
        // 착석 완충의 깊이비 하한. "앞" 바닥 절(발끝 아래 + zr < front_floor_zr_max)과 구간이 겹치지 않게 같은 값에서
        // 나눈다: 가구와 비슷하거나 먼 깊이(앉음) = ON, 확실히 가까움(앞에 붙어 섬) = IN_FRONT.
        // 보정 [실측-MX450, 검증 영상, 착석 완충 기하(겹침 ≥ 0.5, -0.15 ≤ gap < 0.02) 안의 깊이비]:
        //  소파에 발 딛고 앉음 0.95~1.02(18877213)·1.32~2.06(9883681), 침대 옆에 섬 최대 0.89(p50 0.50, 10555331)
        //  → 0.9. 여유가 좁다(0.89 대 0.95) — 카메라·장면별 보정값(PLACE_SEAT_ZR_MIN).
        float seat_zr_min = 0.9f;
        // IN_FRONT 의 "발끝이 가구 아래 + 깊이가 가구보다 가까움" 절의 깊이비 상한 (seat_zr_min 과 같게 = 구간 분리)
        float front_floor_zr_max = 0.9f;
        // 의자·벤치에 앉음(덮음 기준): 사람 박스가 의자보다 훨씬 커서 주체 기준 겹침이 0.31~0.50 에 그치고, 의자를 거의
        // 다 가려 가구 깊이를 잴 수 없는 프레임이 대부분이다 [실측-MX450, 검증 영상 6626943·8377772]. 그래서 의자 넓이를
        // 주체가 seat_cover_min 이상 덮고 아래끝이 의자 아래끝 근처(gap ≥ seat_cover_gap_min)면 ON. 깊이는 주체가 확실히
        // 가까울 때(zr < tau_front)만 거부한다 — 앉은 사람은 의자 등받이보다 가까워 zr 이 1 아래(0.7~0.86)로 나온다.
        std::set<int> seat_cover_classes{56, 13};
        float seat_cover_min = 0.6f;
        float seat_cover_gap_min = -0.05f;
        float tau_front = 0.6f;       // z주체/z가구 < 이 값이면 주체가 확실히 가깝다(앞)
        // > 이 값이면 뒤 (보고하지 않음). 보정 [실측-MX450, 검증 영상 18개]: ON 정답 깊이비 p99 1.81·최대 2.28,
        // 침대 너머에 선 사람의 오판 ON 은 1.5~2.45 → 2.0.
        float tau_behind = 2.0f;
        // 화면 속 사람·창 너머 사람: tv 박스 안에 이 비율 이상 들어가고 tv 보다 충분히 작으면 관계 없음
        std::set<int> screen_classes{62};
        float screen_contained = 0.9f;
        float screen_area_ratio = 0.5f;

        // ---- 시간 안정화 ----
        float majority_sec = 1.0f;    // 이벤트 시점 다수결 창
        float majority_ratio = 0.6f;  // 창 안 프레임 중 이 비율 이상이어야 관계로 인정
        // 표본이 이보다 적으면 싣지 않음 (갓 나타난 주체). IN_FRONT·착석 완충은 깊이 있던 프레임만 세므로
        // depth 가 자주 빠지면 이 하한 때문에 비기 쉽다.
        int min_window_frames = 3;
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
            bool ever_stable = false;           // 판정에 쓸 수 있음 (지속·관측률·conf 통과 — 없어짐으로 풀릴 수 있음)
            std::uint64_t last_occluded_ns = 0; // 마지막으로 주체가 겹쳐 가리고 있던 시각 (안 보일 때만 갱신)
            bool released = false;              // 없어짐으로 인정이 풀림 (key 는 released_forget_sec 동안 남음)
            float conf = 0.0f;                  // 마지막 관측의 검출 conf (진단 로그용)
            int classId() const;                // 가장 많이 나온 라벨
            cv::Rect rect() const;
        };

        explicit PlaceCache(PlaceParams p = {});
        // 매 프레임 tracker 갱신 뒤에 한 번. 이번 프레임 관측된(missed=0) 대상 클래스 트랙만 반영하고,
        // 안 보이는 인정 항목은 관측된 주체가 겹쳐 있으면 "가려짐" 으로 유지한다.
        void update(const std::unordered_map<int, Track>& tracks, std::uint64_t ts_ns);
        // 지금 판정에 쓸 수 있는 가구 (인정된 항목)
        std::vector<const Entry*> stable() const;
        // 키의 마지막 정보 (이벤트에 실을 class·box). 인정이 풀리거나 지워지면 없음.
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
        float cover = 0.0f;                       // 넓이(주체∩가구) / 넓이(가구)
        float zr = -1.0f;                         // z주체/z가구, -1 = 깊이 없음
        int relation = -1;                        // -1 없음, 0 ON, 1 IN_FRONT, 2 BEHIND(보고 안 함), 3 화면 속
    };

    // 주체 1개 × 가구들 판정. 깊이 질의가 없으면 IN_FRONT 는 보류(ON 은 2D 로).
    // abstain_on: 깊이가 없어 ON 을 정할 수 없었던 가구 key (착석 완충 자리) — 다수결에서 그 key 의 ON 은 기권.
    std::vector<PlaceVote> judgePlaces(const cv::Rect& subject, int subject_class,
                                       const std::vector<const PlaceCache::Entry*>& furniture,
                                       const IDepthQuery* depth, const PlaceCache& cache,
                                       std::vector<PlaceJudge>* diag = nullptr, std::vector<int>* abstain_on = nullptr);

    // 시간 안정화된 관계: 주체 트랙별 최근 판정 기록 + 구간 누계.
    // 깊이가 없던 프레임(stale)은 IN_FRONT 를 판정할 수 없으므로 IN_FRONT 다수결에서 기권(분모에서 빠짐).
    struct PlaceHistory {
        struct Frame {
            std::uint64_t ts_ns;
            std::vector<PlaceVote> votes;
            bool has_depth;
            std::vector<int> abstain_on;   // 이 프레임에서 ON 을 정할 수 없었던 key
        };
        std::deque<Frame> recent;   // majority_sec 창 (+ 여유)
        void push(std::uint64_t ts_ns, std::vector<PlaceVote> votes, bool has_depth, std::vector<int> abstain_on,
                  std::uint64_t keep_ns);
        // [from, to] 구간 (to 포함 여부 지정) 프레임 중 ratio 이상인 관계 → 많이 나온 순. 표본이 min_frames 미만이면 빈 값
        std::vector<PlaceVote> majority(std::uint64_t from_ns, std::uint64_t to_ns, bool include_to, float ratio,
                                        int min_frames) const;
    };

    // 구간(체류) 누계 — Loitering ENDED 의 "체류 구간 다수결"
    struct PlaceTally {
        std::map<PlaceVote, long long> counts;
        long long frames = 0, depth_frames = 0;
        std::map<int, long long> abstain_on;   // key → ON 기권 프레임 수
        void add(const std::vector<PlaceVote>& votes, bool has_depth, const std::vector<int>& abstain);
        void merge(const PlaceTally& o);
        std::vector<PlaceVote> majority(float ratio, int min_frames) const;
    };

    // 다수결 결과 → 이벤트에 실을 PlaceObject (캐시의 class·box, max 개)
    std::vector<PlaceObject> toPlaceObjects(const std::vector<PlaceVote>& votes, const PlaceCache& cache, int max);

    // " on couch" / " in front of tv" (describe() 용, COCO 영문 이름)
    std::string describePlaces(const std::vector<PlaceObject>& places);
    const char* cocoName(int class_id);

}
