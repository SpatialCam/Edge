#pragma once

#include "graph/track.hpp"
#include "inference/detection.hpp"

#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace edge::graph {

    class ObjectTracker {
    public:
        struct Params {
            float iou_thresh = 0.3f;  // 이 값 미만 IoU 는 매칭 불가
            // 마지막 매칭 뒤 이 시간을 넘게 다시 매칭되지 않으면 트랙 제거 (사용자 결정 2026-12-02).
            // 예전 프레임 수 기준(30)은 처리율에 따라 Jetson 30 Hz 에서 1.0 s, 노트북 약 6 Hz 에서 약 5 s 로 달라져
            // Jetson 에서 트랙이 짧은 미검출에도 끊겼다(트랙 258 대 85~114, F1·F2 뒤 episode 의 38~55% 가 트랙
            // 소멸로 닫힘 [실측-Jetson]). 2 s = 짧은 가림·미검출은 넘기고, 실제로 떠난 사람의 소멸 ENDED 는 크게 늦지 않게.
            float max_missed_sec = 2.0f;

            // ---- 클래스 게이트: 서로 다른 그룹의 트랙·검출은 매칭하지 않는다 ----
            // 측정 [실측-MX450 dog1]: 소파에 앉은 사람과 소파 박스가 크게 겹쳐(IoU ≥ 0.5 가 201 프레임 중 105 쌍)
            // 사람 트랙과 소파 트랙이 라벨을 주고받았고(전환 8건), 그 사이 소파 트랙이 사람으로 Re-ID 돼
            // 한 사람이 두 정체성으로 갈라졌다. 가구는 아무도 소비하지 않는데 사람 트랙을 빼앗는다.
            // 그룹 규칙: class_groups[i] 안의 클래스 = 그룹 i. 그 밖의 gate_classes(= graph 의 event_classes)는
            // 각자 단독 그룹. 나머지(가구 등 비대상)는 모두 '기타' 한 그룹 — 서로는 지금처럼 매칭.
            // 기본: 사람 / 동물(cat·dog) 분리. cat↔dog 오분류는 잦아(dog1 11건) 같은 그룹에 둔다.
            // 비면 끔 = 클래스 무관 매칭 (기존).
            std::vector<std::set<int>> class_groups{{0}, {15, 16}};
            std::set<int> gate_classes;

            // ---- 측정 전용: 클래스 전환 로그 (매칭 판정은 바꾸지 않음) ----
            // 매칭된 트랙의 class_id 가 바뀔 때 한 줄 + 같은 프레임의 교차 클래스 겹침(클래스별 NMS 이중 검출) 집계.
            // 클래스 인지 매칭(그룹 벌점 / 중복 제거)을 할지 정하기 위한 측정. 기본 꺼짐.
            bool log_class_switch = false;
            // 줄 단위 로그 상한. 넘으면 줄 로그를 멈추고 1000 건마다 누계 한 줄만 (장시간 실행 보호).
            int log_class_switch_max = 1000;

            // ---- 측정 전용: 박스 로그 (매칭 판정은 바꾸지 않음) ----
            // 트랙 소실 원인(매칭 실패 / 미검출 / 이탈)을 박스 근거로 가르고, 크기 비례 2D 반경의 계수를
            // 정하기 위한 측정 (2026-12-02 트랙 소실 분석 후속). 대상 클래스(gate_classes, 비면 전부) 트랙만.
            //   trkbox: ts=… id=… c=… b=x,y,w,h cf=… h=… iou=…   매칭된 트랙, 매 update
            //   trkbox: spawn …  near=…  dup=…                    새 트랙 + 가장 가까운 미매칭 트랙 / 가장 많이 겹친 매칭 트랙
            //   trkbox: prune … age=… seen=… since=…              트랙 제거 (마지막 박스, 나이·관측 누적·마지막 관측 뒤 ms)
            // 형식은 tools/frag_stats/track_loss_from_boxes.py 가 읽는다. 기본 꺼짐.
            bool log_boxes = false;
            // 줄 상한. 넘으면 1회 warn 후 멈춤 (5.5분 long.mp4 ≈ 3만 줄 [계산]).
            int log_boxes_max = 200000;
        };

        // 클래스 전환 / 교차 클래스 겹침 누계 (log_class_switch 가 켜졌을 때만 쌓임).
        struct ClassSwitchStats {
            long long switches = 0;           // 트랙 class_id 전환 횟수
            long long frames = 0;             // update 호출 수
            long long dup_frames = 0;         // 교차 클래스 겹침(IoU ≥ kDupIou) 이 1쌍 이상인 프레임
            long long dup_pairs = 0;          // 그런 쌍의 수
            std::map<std::pair<int, int>, long long> switch_by_class;  // (이전, 새) → 횟수
            std::map<std::pair<int, int>, long long> dup_by_class;     // (작은 id, 큰 id) → 쌍 수
        };
        // 교차 클래스 "같은 물체" 판정 IoU. 클래스별 NMS 이중 검출은 박스가 거의 같다 (NMS 임계 0.3 보다 높게).
        static constexpr float kDupIou = 0.5f;

        ObjectTracker() = default;
        explicit ObjectTracker(Params params);

        // dets 각 원소의 track_id 를 in-place 로 채운다.
        void update(std::vector<inference::Detection>& dets, std::uint64_t ts_ns);

        // 현재 활성 트랙 조회(읽기 전용). 이벤트 판별에서 사용. 순회 순서는 정해져 있지 않다 — 순서가 결과를 정하는 곳은
        // track_id 로 정렬해서 본다(SpatioTemporalGraph::checkAnomalies 의 트랙별 판정).
        const std::unordered_map<int, Track>& tracks() const { return tracks_; }

        // ---- Re-ID 정체성 기록 (쓰기는 이 두 함수로만 → Track 불변식 유지) ----
        // tracks() 를 non-const 로 열지 않는 이유: association 상태(box/hits/missed)를
        // 외부가 건드릴 수 없게 하고, 정체성 필드만 좁은 API 로 연다.

        // 추출 시도 시각 기록 (성공/실패 무관). 샘플 간격·재시도 간격의 기준.
        // @return 트랙이 없으면 false (그 사이 prune 됨)
        bool markReIdAttempt(int track_id, std::uint64_t ts_ns);

        // 정규화된 임베딩 1장 누적 → reid_embedding 을 평균 방향으로 갱신.
        // @param unit_vec L2 정규화된 벡터. 첫 샘플과 차원이 다르면 거부.
        // @return 누적했으면 true (트랙 없음/차원 불일치/빈 벡터면 false)
        bool attachEmbedding(int track_id, const std::vector<float>& unit_vec);

        // 갤러리 매칭 결과 기록 (R4, 설계문서 markResolved). Pending -> ResolvedKnown/Unknown.
        // @return 트랙이 없으면 false
        bool markResolved(int track_id, TrackState state, const std::string& profile_id);

        // 정체성 초기화: Pending + profile 비움 + Re-ID 표본 비움 → 다음 프레임부터 표본을 새로 모아 다시 해석한다.
        // 서버 동기화 Remove(사용자가 그 사람을 삭제) 때. @return 트랙이 없으면 false
        bool resetIdentity(int track_id);

        // 모든 트랙 제거 (입력 끊김 등 관측 단절). IoU 매칭은 시간 연속성을 전제하므로 단절 뒤
        // 첫 프레임을 옛 트랙에 붙이지 않는다. next_id_ 는 유지 → 한 프로세스 안에서 track_id 재사용 없음.
        // (박스 로그가 켜져 있으면 "trkbox: clear" 한 줄 — prune 줄 없이 사라지는 트랙 표시)
        // 직전 프레임 시각도 지운다 → 단절 구간이 다음 트랙의 seen_ns 에 들어가지 않는다.
        void clear();

        // 측정용 조회 (log_class_switch). created = 지금까지 만든 트랙 수 (clear 후에도 누계).
        int createdTracks() const { return next_id_; }
        const ClassSwitchStats& classSwitchStats() const { return switch_stats_; }
        bool classSwitchLogEnabled() const { return params_.log_class_switch; }
        // 박스 로그 (log_boxes). lines = 지금까지 쓴 줄 수 (상한 도달 뒤에는 늘지 않음)
        bool boxLogEnabled() const { return params_.log_boxes; }
        long long boxLogLines() const { return box_lines_; }

        // 클래스 게이트 그룹 (class_groups 가 비면 모두 같은 그룹). 매칭 허용 = 그룹이 같음.
        int classGroup(int class_id) const;
        bool classGateEnabled() const { return !params_.class_groups.empty(); }
    private:
        // 매칭 결과를 바꾸지 않고 기록만 한다 (update 끝에서 호출 — 상대 검출이 어느 트랙이 됐는지까지 안다).
        struct SwitchRec {
            int det_index;        // 매칭된 검출
            int track_id;
            int prev_class;
            int new_class;
            float iou;            // 매칭 IoU (이전 box ↔ 새 검출)
            cv::Rect prev_box;
            cv::Rect new_box;
            int hits;             // 전환 직전 hits
            std::string profile_id;
        };
        void logClassSwitches(const std::vector<SwitchRec>& recs,
                              const std::vector<inference::Detection>& dets,
                              int first_new_id, std::uint64_t ts_ns);
        void countCrossClassOverlaps(const std::vector<inference::Detection>& dets);
        // 박스 로그 한 줄을 쓸 수 있으면 true (상한 관리). 측정 전용.
        bool takeBoxLine();
        // 매칭된 트랙·새 트랙 줄 (update 의 3) 뒤, prune 전). match_iou[ti] = 매칭 IoU.
        void logBoxes(const std::vector<int>& track_ids, const std::vector<bool>& track_used,
                      const std::vector<float>& match_iou, const std::vector<inference::Detection>& dets,
                      int first_new_id, std::uint64_t ts_ns);
        bool boxLogged(int class_id) const {
            return params_.gate_classes.empty() || params_.gate_classes.count(class_id) > 0;
        }

        Params params_{};
        ClassSwitchStats switch_stats_;
        long long box_lines_ = 0;
        bool box_capped_ = false;
        std::unordered_map<int, Track> tracks_;
        int next_id_ = 0;
        // 직전에 처리한 프레임 시각 (0 = 없음, clear 로 초기화). Track::seen_ns 에 더할 프레임 간격의 기준.
        std::uint64_t prev_frame_ts_ns_ = 0;
    };
}