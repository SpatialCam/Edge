#pragma once

#include "graph/i_profile_gallery.hpp"
#include "graph/i_face_scorer.hpp"
#include "graph/i_reid_extractor.hpp"
#include "graph/i_depth_query.hpp"
#include "graph/object_tracker.hpp"
#include "graph/place.hpp"
#include "inference/detection.hpp"

#include <opencv2/core/types.hpp>

#include <cstdint>
#include <deque>
#include <memory>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>
#include <variant>

namespace edge::graph {

    enum class EventType {
        Loitering,      // 한 트랙이 일정 구역에 dwell 임계 이상 머묾
        Fall,           // 서 있던 트랙이 금격히 넘어짐
        Transit,        // 트랙 초기 위치 A -> B 로 유의미한 이동 (정착 / 프레임 이탈)
        // 갤러리에 없는 새 사람 (REQ-02 시나리오 3단계: 스냅샷 + 벡터를 서버로).
        // 이상 이벤트가 아니라 정체성 이벤트 → arbitration(Fall>Transit>Loitering) 대상 아님.
        // 같은 사람이 트랙이 끊긴 뒤 다시 나타나면 기존 unknown-N 에 매칭되어 재발생하지 않는다.
        UnknownDetected
    };

    // 한 체류(episode) = Started(dwell 임계 도달, 알림용) + Ended(떠남 확정 또는 트랙 소멸).
    enum class LoiterPhase { Started, Ended };

    struct LoiteringData {
        float dwell_sec = 0.0f;     // Started: 확정 시점까지 / Ended: 총 체류(마지막 반경 내 관측까지)
        cv::Point3f anchor{};       // 정착 기준 centroid (원본 좌표)
        bool metric_3d = false;     // anchor 가 3D relative(k-단위, meter 아님) 인지
                                    // (false=2D image px, z 미사용 - 현재 구현)
        LoiterPhase phase = LoiterPhase::Started;
        // Ended 전용. true = 떠난 게 아니라 관측이 끊겨 닫음(입력 끊김, 종료). dwell_sec 은 하한.
        // proto 필드는 없다 — 시맨틱 태그 문장으로만 구분(서버 RAG 입력이 태그).
        bool observation_cut = false;
        // Started/Ended 짝 식별. graph 안에서 단조 증가(1부터) — 프로세스 간 구분은
        // transmit 레이어가 접두어(camera, process start)를 붙인다. 0 = 미부여.
        std::uint64_t episode_seq = 0;
        std::uint64_t episode_start_ns = 0;  // 체류 시작(steady, Event.timestamp_ns 와 같은 시계)
    };

    struct FallData {
        float aspect_before = 0.0f;     // 낙하 직전 h/w
        float aspect_after = 0.0f;      // 낙하 후 h/w
        float descent_ratio = 0.0f;     // ceotroid 하강량 / 프레임 높이
        float transition_sec = 0.0f;    // 전이 소요
        bool depth_confirmed = false;   // has_position 시 3D Y 하강 확증
    };

    enum class TransitEnd {
        Settled,        // B에 정착(화면 안)
        ExitedFrame,    // 프레임 밖으로 이탈 (B = 마지막 관측 지점)
    };

    struct TransitData {
        cv::Point3f from{};         // A: 직전 정착 구간(없으면 입장 구간) 위치
        cv::Point3f to{};           // B: 새 정착점 / 마지막 관측 지점
        bool metric_3d = false;     // from/to 모두 3D relative(k-단위) 인지 (false = 2D px)
        TransitEnd end = TransitEnd::Settled;
    };

    struct UnknownData {
        std::string profile_id;          // 새로 만든 임시 프로필 (unknown-N)
        std::vector<float> embedding;    // 트랙 평균 임베딩 (L2 정규화) — 서버 Pinecone 등록용
        cv::Mat snapshot;                // 박스 crop (BGR, clone). JPEG 인코딩은 transmit 레이어
        // snapshot 을 잘라 낸 바로 그 프레임의 전체 화면 축소본(BGR) → UnknownData.scene_jpeg. graph 는 채우지 않는다:
        // orchestrator 가 사진 프레임(Event.keyframe 이 있으면 그것, 없으면 해석 프레임)을 클립 대표 이미지와 같은
        // 축소로 넣는다(transmit/event_frames.hpp). 프레임이 없으면 빈 값. JPEG 인코딩은 transmit 레이어.
        cv::Mat scene;
        float best_score = -1.0f;        // 임계 미달이었던 최고 후보 점수 (-1 = 갤러리 비어 있음)
        std::string best_profile_id;     // 그 후보 (임계 보정용 진단)
    };

    // 이벤트 장면에 함께 있던 대상 1개 (주체 제외) → EventDTO.present 원소.
    // 주체와 같은 의미의 필드만: 서버가 주체/동반을 같은 규칙(로컬 id → 등록 프로필)으로 해석한다.
    struct SceneObject {
        int track_id = -1;
        int class_id = -1;
        cv::Rect box;                  // 원본 프레임 px (Event.box 와 같은 좌표계·같은 프레임)
        std::string profile_id;        // Re-ID 해석 전이거나 Re-ID 비대상 클래스(반려동물)면 빈 값
        bool profile_known = false;    // true = 사용자 등록 프로필
    };

    struct Event {
        EventType type = EventType::Loitering;
        int track_id = -1;
        int class_id = -1;
        cv::Rect box;                  // 판정 프레임 박스(원본 좌표, 클립/시각화용)
        // 발생 시각(steady) → EventDTO.wall_time_unix_ms. 판정 프레임보다 이르다(행동 직전부터 보이게, Params.lead_*_sec):
        // Loitering STARTED = 판정 − (dwell + lead_loiter), Fall = 판정 − (window + lead_fall),
        // Transit(Settled·ExitedFrame) = 출발(출발 구간의 마지막 반경 내 관측) − lead_transit_depart, 단 판정(Settled = 정착 판정
        // 프레임, ExitedFrame = 마지막 관측) − transit_back_max 보다 이르지 않게, Loitering ENDED = 마지막 반경 내 관측.
        std::uint64_t timestamp_ns = 0;
        // 판정한 프레임의 시각. 0 = timestamp_ns 와 같음. 대표 프레임 첨부(이 프레임에서 판정됐는가)와 클립 끝(판정 + POST)에 쓴다.
        std::uint64_t judged_ns = 0;
        std::uint64_t judgedNs() const { return judged_ns ? judged_ns : timestamp_ns; }
        std::variant<LoiteringData, FallData, TransitData, UnknownData> payload;

        // 정체성 (R4). 트랙이 Re-ID 해석되기 전(샘플 S 장 누적 전) 이벤트는 빈 값.
        // 이벤트 프레임에서 Re-ID 비대상 클래스로 관측된 트랙(YOLO 클래스 흔들림)도 빈 값 — SceneObject 와 같은 규칙.
        std::string profile_id;
        bool profile_known = false;    // true = 사용자 등록 프로필

        // 이벤트 시점 프레임 축소본(BGR) — 클립 대표 이미지(keyframe_jpeg)용. graph 는 대개 채우지 않는다:
        // 클립 대상 이벤트에만 orchestrator 가 넣는다. 예외: 얼굴 사진을 기다린 UnknownDetected 는 graph 가 고른
        // 사진 프레임 원본을 넣는다(스냅샷 crop·box 와 같은 프레임 — 판정 프레임이 아님). orchestrator 는 비어 있지
        // 않으면 그것을 축소해 쓴다. JPEG 인코딩은 전송 쪽(UnknownData.snapshot 과 같은 원칙).
        // UnknownDetected 의 장면(UnknownData.scene)도 같은 프레임·같은 축소본이다(버퍼 공유, 클립 대상이 아니어도 실림).
        cv::Mat keyframe;

        // 이벤트를 판정한 프레임의 원본 크기(px, box 와 같은 좌표계) → EventDTO.frame_width/height.
        // 서버가 keyframe(축소본)에서 box 를 crop 할 때 축소 비율을 구한다. keyframe 과 같은 원칙으로 graph 는
        // 채우지 않고 orchestrator 가 update() 에 넘긴 프레임의 cols/rows 로 넣는다.
        // 0 = 모름: 프레임 없이 닫힌 이벤트(endObservation 의 관측 단절 Ended).
        int frame_width = 0;
        int frame_height = 0;

        // 주체의 가구 기준 위치 (EventDTO.places, 0~max_per_event 개). 타입별 시점(Proto 주석과 같음):
        //  Loitering STARTED = 정착 판정 시점 1 s 다수결 / ENDED = 체류 구간 다수결(마지막 반경 내까지) /
        //  Fall = 넘어지기 직전 1 s 다수결 / Transit Settled = 도착 정착점 1 s 다수결 / ExitedFrame·Unknown = 비움.
        std::vector<PlaceObject> places;

        // 장면 동반 대상 (주체 제외, REQ-03 "누구와 함께 있을 때"). graph 가 채운다:
        //  - 관측 중 판정(Fall / Transit Settled / Loitering Started·떠남 Ended) = 판정 프레임 스냅샷
        //  - 트랙 소멸 후 판정(Loitering Ended / Transit ExitedFrame / 관측 단절 Ended)
        //    = 주체의 마지막 관측 프레임 스냅샷 (box·profile 과 같은 시점)
        //  - UnknownDetected = 비움 (정체성 이벤트 — "누구와 함께" 검색 대상 아님)
        // 순서: 등록 프로필 → unknown-N → 미해석, 같은 묶음 안에서 track_id 오름차순. 상한 Params::scene_max_objects.
        std::vector<SceneObject> present;

        // type/payload 동기화를 위해 팩토리 사용 권장. Event 는 aggregate 유지
        // (static 멤버함수는 aggregate 성질 안 깸) → 큐의 기본생성/이동 요건 충족.
        static Event loitering(int track_id, int class_id, cv::Rect box,
                               std::uint64_t ts_ns, LoiteringData d);
        static Event fall(int track_id, int class_id, cv::Rect box,
                          std::uint64_t ts_ns, FallData d);
        static Event transit(int track_id, int class_id, cv::Rect box,
                             std::uint64_t ts_ns, TransitData d);
        static Event unknown(int track_id, int class_id, cv::Rect box,
                             std::uint64_t ts_ns, UnknownData d);
    };

    // payload 를 스위치해 시맨틱 태그(EventDTO.semantic_tag) 생성 — 영어 한 줄, 로그·진단·구 서버 표시용.
    // 서버 RAG 의 임베딩 입력은 서버가 구조 필드로 렌더링한 한국어 문장이다(rag_design 5절) — 이 문자열이 아님.
    // 화면 밖 이탈(Transit ExitedFrame)·관측 단절 Ended 는 문장으로 구분되고, 가구 기준 위치(places)는
    // 끝에 " on couch" / " in front of tv" 로 붙는다.
    std::string describe(const Event& e);

    /**
     * 시공간 그래프 — 프레임 단위 fused detection 을 받아 트랙을 갱신하고
     * 시간축 이벤트를 판별한다 (설계문서 SpatioTemporalGraph).
     *
     * 설계문서 대비 위상: pushYoloResult / pushDepthResult / calculate3DPos 는
     * orchestrator(join) + spatial(sampleBoxDepth / backproject)이 이미
     * 수행한다. 따라서 이 클래스는 그 결과(Detection + position)를 입력으로 받는
     * 얇은 버전 — 책임은 ObjectTracker 소유 + checkAnomalies.
     *
     * 이벤트 상태(anchor/타이머/낙하 이력)는 Track 이 아니라 이 클래스가 소유한다
     * (SRP): ObjectTracker 는 association(기하/연속성)만, 이벤트 상태는 그래프가.
     *
     * 관측 게이트: missed_frames > 0 인 트랙(이번 프레임 미매칭)은 판정하지 않는다.
     * tracker 는 미매칭 트랙의 box 를 마지막 값으로 고정한 채 max_missed_sec 동안
     * 유지하므로, 고정 box 로 판정하면 사람이 떠난 뒤에도 dwell 이 쌓여
     * loitering 이 오발생한다(ghost loitering, W9 수정).
     *
     * Arbitration(event_model §3): 프레임 단위로 트랙당 최대 1종,
     * Fall > Transit > Loitering. 밀린 후보는 소비(fired)된 것으로 처리한다.
     *
     * 감지 공간(event_model §1.2, W9 확정): Loitering/Transit 은 3D 우선.
     * 3D 는 relative(k-단위, meter 아님) — 고정 카메라에서 k 는 설치 환경 상수로
     * 보고 임계를 k-단위 절대값으로 둔다(설치 환경별 보정). per-frame 3D 지터
     * (MX450 실측: 정지 시에도 반경의 수 배)를 감당하기 위해 판정에는 raw position
     * 대신 트랙별 평활값(최근 window 의 축별 median)을 쓴다. depth 결손 시 2D 폴백,
     * 한 거리 계산 안에서 2D/3D 를 섞지 않는다.
     *
     * 정체성 (Re-ID, REQ-02 / 설계문서 resolveTrackIdentity):
     * update() 안에서 tracker 갱신 직후, 이벤트 판별 전에 IReIdExtractor 를 동기
     * 호출한다. 매 프레임·매 트랙이 아니라 ReIdPolicy 를 통과한 트랙만, 프레임당
     * 최대 max_per_frame 개. 추출기가 nullptr 이거나 frame 이 비면 Re-ID 는 꺼진 채
     * 기존 동작과 같다. 추출기 예외(CUDA 오류)는 잡아서 Re-ID 만 끄고 이벤트 감지는
     * 계속한다 — 부가 기능 장애가 핵심 기능(이벤트)을 멈추지 않게.
     *
     * 스레드: thread-safe 아님. orchestrator 단일 스레드에서만 호출.
     */
    class SpatioTemporalGraph {
    public:
        /**
         * Re-ID 발동 정책. 기본값은 MX450 실측(crop+infer 4.05ms, p99 7.7ms) 기준
         * 보수적 값 — Jetson 측정 후 .env 로 보정.
         */
        struct ReIdPolicy {
            // 대상 클래스. OSNet 은 사람 Re-ID 모델 → person 만.
            std::set<int> classes{0};
            // 트랙 안정화: 이 hits 미만 트랙은 오검출/ID 미확정일 수 있어 보류. 프레임 수 기준(처리율에 따라 시간이
            // 달라짐) — 시간 기준 warm-up 은 아래 min_track_sec 가 맡는다.
            int min_hits = 5;
            // Re-ID warm-up(시간 기준, TRACKER_MAX_MISSED_SEC 와 같은 원칙): 트랙의 관측 누적 시간(Track::seen_ns —
            // 매칭된 프레임의 프레임 간격 합, 미관측 구간 제외)이 이 값 이상일 때부터 표본을 모은다.
            // 프레임 수(min_hits 45)로 두면 30 fps 에서만 1.5 s 이고 5 fps 에서는 9 s 가 된다.
            // 나이(ts − first_seen)가 아닌 이유: 트랙은 미관측인 채로 max_missed_sec(2 s)까지 살아 있어, 깜빡이는 정적
            // 오검출은 나이만 쌓인다. 문간 옷 트랙(실측-Jetson) 17 hits / 1.83 s · 26 hits / 1.87 s 는 나이로는 1.5 s 를
            // 넘지만 관측은 0.57 · 0.87 s(30 fps [계산])뿐이다. 끊김 없이 보인 트랙은 관측 누적 = 나이 라 동작이 같다.
            // 해석에는 warm-up + 표본 간격 2번(1 s)이 필요 → 관측 약 2.5 s 미만 트랙은 해석 안 됨.
            // 근거(실측-Jetson 진단 D 12-03, 30 fps, skip_border=false): 문간 옷이 사람으로 잡힌 정적 오검출 트랙
            // 25·29 프레임(약 0.83·0.97 s), 서 있는 실제 사람 트랙은 최소 115 프레임(약 3.8 s) → 짧은 오검출·겹친 조각이
            // 정체성(UnknownDetected)을 얻지 않게. 대가: 첫 해석이 약 1.3 s 늦어지고 그 사이 이벤트는 profile 이 빈다.
            // 0 = 끔(min_hits 만).
            float min_track_sec = 1.5f;
            // 최소 박스(px). OSNet 학습 crop(Market1501 128x64)보다 많이 작으면
            // upscale 된 흐린 특징이 된다. 품질 게이트이지 기하 제약 아님.
            int min_box_w = 32;
            int min_box_h = 64;
            // 프레임 경계에 닿은 박스(몸이 잘림) 제외. 경계 판정은 exit_margin_px 공유.
            // 기본 false(12-03, 이전 true): 문간 카메라에서 재입장·넘어짐·퇴장 트랙은 시간의 97–100 % 동안 박스가
            // 위·아래 끝에 닿아(높이 700 px 이상) true 면 첫 입장 1회만 해석됐다 — s1 이벤트 profile 빈 값 76 % 의 직접 원인
            // (실측-Jetson 진단 D: 해석 수 1/2/1/1 → 5/2/4/3). 가장자리 표본은 연속 cos 가 0.33–0.80 으로 흔들려
            // (경계 밖 0.86–0.96) 다른 사람 점수도 오른다 → match_thresh 0.80 과 짝으로만 쓴다.
            bool skip_border = false;
            // 트랙당 누적 샘플 수 S. 평균 방향으로 합쳐 가림/흔들림 1장에 덜 휘둘림.
            int samples = 3;
            // 샘플(및 실패 후 재시도) 최소 간격. 연속 프레임은 거의 같은 crop 이라
            // 평균 효과가 없으므로 시간을 벌린다.
            float sample_interval_sec = 0.5f;
            // 프레임당 추출 상한 K. orchestrator 사이클(Jetson 30fps = 33ms) 보호.
            int max_per_frame = 2;

            // ---- 갤러리 매칭 (R4) ----
            // cosine ≥ 이 값이면 같은 프로필. 0.80 = 잠정값(12-03, 이전 0.6 placeholder).
            // 근거(실측-Jetson 진단 D, OSNet 512-d): 다른 사람(같은 검정 옷) 0.651 / 0.762, 같은 사람·같은 옷 서서 재입장
            // 0.847 / 0.899 / 0.925 → 그 사이. 같은 사람의 옷 바뀜(0.59–0.68)·누운 자세(0.58–0.79)는 다른 사람과 겹쳐
            // 어떤 임계로도 못 가른다 → 새 unknown 으로 남기고 사용자가 합친다(쪼개짐은 합치면 되지만 오결합은 되돌리기 어렵다).
            // 다른 사람 표본 2개뿐 — 보정값이 아니다. 0.6 은 s1 에서 아들을 아빠로 0.640 / 0.601 에 붙였다.
            float match_thresh = 0.80f;
            // 검색 후보 수. 상위 후보가 다른 활성 트랙에 점유돼 있으면 다음 후보로 넘어간다.
            int match_top_k = 5;
            // 대표 벡터(prototype) 갱신 여유. 매칭은 match_thresh 그대로, gallery observe 는 score ≥ match_thresh + 이 값일
            // 때만. 경계 매칭 한 번이 대표 벡터를 옮겨 다음 오매칭을 쉽게 만드는 연쇄를 끊는다(실측-Jetson s1: 아들 트랙이
            // 아빠 프로필에 0.640 으로 붙어 observe → 다음 아들 트랙이 0.601 로 또 붙음). 0.05 → 0.85 이상만 갱신:
            // 진단 D 의 같은 사람 서서 재입장 0.847–0.925, 다른 사람 최대 0.762.
            float observe_margin = 0.05f;

            // ---- 겹침 게이트 (표본 수집) ----
            // 후보 박스 넓이 중 다른 대상 트랙(event_classes — 사람·동물) 박스와 겹친 비율(IoA)이 이 값을 넘는 프레임은
            // 표본을 건너뛴다 → 두 몸이 섞인 crop 이 평균 벡터·갤러리를 오염시키지 않게. 표본이 안 차면 해석도 자연히
            // 미뤄진다(긴 겹침 = 미해석으로 남음). 이벤트는 미루지 않는다(그 사이 profile 은 빈 값/기존 값).
            // 0 = 끔(기본) — 임계는 두 사람 겹침 영상 측정 뒤 정한다(진단 D 는 한 사람 영상뿐).
            float overlap_ioa = 0.0f;
            // 미관측(missed) 트랙의 얼린 박스는 후보와 이 시간 이상 수명이 겹친(함께 보였던) 트랙만 센다.
            // 이유(실측-Jetson 진단 D): 문간에서 같은 사람의 트랙이 끊겨 새로 생기면 새 트랙이 자기 직전 조각의 얼린
            // 박스와 겹친다(6번 재입장: 표본 3장 모두 IoA 0.26–0.72) — 그것까지 세면 재입장 해석이 막힌다.
            // 직전 조각은 후보가 생기기 전에 사라졌으므로 빠지고, NMS 로 잠깐 빠진 옆 사람(함께 보였던)은 남는다.
            float overlap_covisible_sec = 0.5f;
        };

        // Re-ID 계측 (main 이 주기 로그). 시간은 extract() 호출 wall time.
        struct ReIdStats {
            long long calls = 0;      // extract 호출 수
            long long ok = 0;         // 유효 임베딩 반환
            long long failed = 0;     // nullopt
            long long completed = 0;  // samples 에 도달한 트랙 수
            double total_ms = 0.0;
            double max_ms = 0.0;
            int max_in_frame = 0;     // 한 프레임 최대 호출 수 (≤ max_per_frame 확인용)
            bool disabled_by_error = false;
            // 갤러리 매칭 (R4)
            long long matched_known = 0;    // 등록 프로필로 해석
            long long matched_unknown = 0;  // 기존 unknown-N 으로 재인식 (파편화 흡수)
            long long new_unknown = 0;      // 새 unknown-N 생성 (= UnknownDetected 이벤트)
            long long overlap_skipped = 0;  // 겹침 게이트로 건너뛴 표본 기회 (재시도 간격마다 1)
            long long observe_skipped = 0;  // 매칭됐지만 margin 미만이라 대표 벡터를 갱신하지 않음
        };

        // UnknownDetected 사진을 얼굴로 고르기 (post-freeze F, 사용자 결정 12-03). IFaceScorer 가 없으면 꺼짐 →
        // 지금처럼 해석 순간의 몸 crop 으로 즉시 보낸다.
        //  - 해석 순간 얼굴 점수 >= good 이면 즉시. 아니면 최대 wait_sec 동안 최고 점수 프레임을 들고 기다리다가
        //    good 에 닿거나, 상한, 트랙 소멸, 관측 단절(endObservation — 종료 포함) 때 그 최고 사진으로 보낸다.
        //  - 이벤트 시각은 해석 순간 그대로(서버 as-of 의 detected_at). 그 사이 이 트랙의 다른 이벤트는 profile_id 를
        //    이미 싣고 먼저 나간다(서버는 질의 시점에 as-of 로 풀어 순서 무관 — Server LocalIdResolution 확인).
        //  - 얼굴이 끝내 안 보이면(문간 퇴장) 최고 점수 = 해석 순간 몸 crop 그대로.
        struct FacePhotoPolicy {
            float good = 0.8f;          // 즉시 보내는 점수. 촬영본 5편 재생 [실측-Jetson]: 0.8 이상이 해석 뒤 0–4.3 s 에 나오고 최고(0.81–0.93)에 가깝다
            float wait_sec = 30.0f;     // 최대 대기
            int every_n = 3;            // 대기 중 트랙을 n 프레임마다 채점 (CPU 비용)
            std::size_t max_pending = 8;   // 동시 대기 상한 — 넘으면 즉시 보냄(프레임 사본 메모리 상한)
            int max_scores_per_frame = 2;  // 한 프레임 채점 상한(대기 해석 순간 1회 제외) — orchestrator 지연 상한, 리뷰 F-2
        };
        struct FaceStats {
            long long scored = 0, faces = 0;   // 채점 호출 / 얼굴 있음
            long long immediate = 0;           // 해석 순간 good → 즉시
            long long sent_good = 0, sent_timeout = 0, sent_lost = 0, sent_cut = 0, sent_overflow = 0;
            long long sent_no_face = 0;        // 보낼 때 얼굴 점수가 끝내 없었음(몸 crop)
            long long moved = 0;               // 트랙 파편화로 대기를 새 트랙(같은 프로필)으로 옮김
            double total_ms = 0.0, max_ms = 0.0;
            bool disabled_by_error = false;
        };

        struct Params {
            ObjectTracker::Params tracker{};
            // anchor 유지 반경 = 프레임 폭 × 비율. 해상도 독립을 위해 픽셀 절대값
            // 대신 비율로 둔다(720p 에서 0.05 ≈ 64px).
            float loiter_radius_ratio = 0.05f;
            // 이 시간 이상 anchor 반경 내 정착 시 loitering 1회 발생.
            float loiter_dwell_sec = 3.0f;
            // 이 시간 이상 반경 내 머물면 "정착 확정" → Transit 의 B 확정 시점.
            // loiter_dwell 보다 짧아야 정착 순간 Transit → 이후 Loitering 순으로
            // 나온다(같으면 매번 동일 프레임 충돌 → arbitration 이 Loitering 을 삼킴).
            float settle_sec = 1.0f;
            // 정착 구간의 "떠남" 히스테리시스: 반경 밖에 이 시간 이상 연속으로 있어야
            // 구간을 끝낸다(→ Loitering Ended). 1프레임 이탈로 끝내면 박스 흔들림(특히
            // 평활 없는 2D 폴백)마다 "Ended → 3s 뒤 Started" 가 반복되고 클립도 2배가 된다.
            // 정착 전(이동 중) 구간은 기존대로 즉시 끝낸다 → Transit/이동 판정은 그대로.
            // 0 = 끔(기존 동작).
            float loiter_leave_sec = 1.0f;
            // F2 — episode 이어 붙이기 (같은 트랙). 떠남이 확정돼도 Ended 를 이 시간 동안 보류하고, 그 안에
            // 같은 트랙이 원래 자리(episode 가 처음 열린 구간의 2D anchor 에서 2D 반경 ×2 안 — 이어 붙인 뒤에도
            // 최초 자리 기준)에 다시 정착하면 같은 episode_seq 를 이어 간다
            // (새 Started 없음, Transit 없음). 보류가 끝나거나(시간 초과·다른 자리에 정착·트랙 소멸·관측 단절)
            // 닫히면 Ended 는 "마지막 반경 내 관측" 시각·박스·장면으로 나간다(떠남 확정 프레임이 아니라).
            // 영향: Ended 가 최대 이 시간 + loiter_leave 만큼 늦게 도착 → main 이 클립 링 window 를 그만큼 늘린다.
            // 0 = 끔(기존 동작: 떠남 확정 프레임에 즉시 Ended). 사용자 결정 2026-12-01: 10 s.
            float loiter_merge_sec = 10.0f;
            // A — 가림으로 끊긴 episode 를 새 트랙이 이어받기 (GRAPH_OCCLUSION_COVER_MIN, 사용자 결정 12-04).
            // 열린 Loitering episode(STARTED 가 나간 뒤 ENDED 가 아직 안 나간 것 — 정착 구간이 열려 있거나 F2 보류 중)를 가진
            // 사람 트랙이 소멸할 때, 그 트랙의 마지막 관측 박스가 다른 사람 트랙의 박스에 이 비율 이상 덮여 있었으면
            // (덮임 = 겹친 넓이 / 내 박스 넓이 — IoU 아님) ENDED 를 바로 내지 않고 F2 보류(loiter_merge_sec)에 둔다.
            // 그 안에 새 사람 트랙이 episode 의 최초 자리(2D 반경 ×2, F2 와 같은 식)에 정착하면 그 트랙이 episode 를
            // 이어받는다: ENDED 없음, 새 STARTED 없음, 같은 episode_seq · 최초 자리 · episode 시작.
            // 이유(12/3 촬영본 4번 [실측-Jetson], runs/W4): 앉아 있는 사람 앞을 다른 사람이 지나가면 tracker 가 뒤 사람을
            // 놓치고(트랙 소멸 → ENDED), 같은 사람이 새 트랙으로 다시 잡혀 STARTED 가 또 나갔다 — 아무도 떠나지 않았는데
            // "자리 떠남". 가림으로 끊긴 4건의 마지막 프레임 덮임 0.42–1.00, 가림 없는 소멸은 0.00–0.21.
            //  - 가린 트랙의 자격: 사람(class 0)이고 잠깐 보인 트랙이 아님(min_seen_sec — 마지막 관측 프레임 또는 소멸 판정
            //    시점에 자격이 있으면 됨. 실측 1건은 가린 트랙이 마지막 관측 0.33 s 전에 생겼다). 미관측(얼린 박스) 트랙은 세지 않는다.
            //  - 새 트랙 = 옛 트랙의 마지막 관측 뒤에 생긴 사람 트랙. 가린 트랙·그때 이미 있던 트랙은 이어받지 못한다
            //    (아무 트랙이나 허용하면 가린 사람이 그 자리에 멈췄을 때 남의 episode 를 가져갔다 [계산: w4_sim who=any]).
            //    자격(min_seen_sec)은 필요 — 깜빡이는 오검출이 이어받지 않게. 옛 트랙이 지워지기 전에 이미 정착한 새 트랙도
            //    이어받는다(소멸 판정은 마지막 관측 + max_missed).
            //  - "새 트랙"만으로는 부족하다(사용자 결정 12-04, runs/W7): 가린 사람 B 의 트랙도 겹침 중에 끊겨 새 id B′ 로 다시
            //    잡히면 B′ 가 "새 트랙"으로 그 자리에 정착해 남의 episode 를 가져간다. 그래서 새 트랙 N 이 이어받으려면:
            //    (c) 소거 — 가린 사람의 행방이 설명돼야 한다: B 가 N 이 생긴 뒤에도 관측됐거나(B 의 마지막 관측 ≥ N 의 생성),
            //        B 가 좌·우 변으로 나갔다(그 소멸이 Transit ExitedFrame 을 내는 것 — 보류하지 않는 조건과 같은 식).
            //        그러면 N 은 B 가 아니고, 그 자리에 새로 잡힌 사람은 가려졌던 사람이다. 가린 트랙이 여럿이면(각각 혼자서도
            //        보류를 만들었을 것: 자격 있음 + 덮임 ≥ 이 값) 모두 설명돼야 한다 — 그중 누구의 조각이든 N 일 수 있다.
            //        12/3 파일 4 의 실제 이어받기 3건은 모두 B 가 N 과 같은 프레임에 관측됐다 [실측-Jetson, runs/W7].
            //    (a′) B 가 제자리에서 사라졌으면(소거 불가) 양성 Re-ID 증거만: N 이 episode 의 프로필로 해석되면 이어받는다.
            //        N 이 다른 기존 프로필(B 의 것 포함, 등록·unknown 무관)로 해석되면 이어받지 않는다 — (c) 가 성립해도 막는다
            //        (단, episode 의 프로필이 비어 있으면 B 의 프로필일 때만: 비교할 값이 없다). N 을 위해 새로 만든 unknown 은
            //        증거가 아니다(같은 사람이 새 unknown 으로 갈리는 일이 잦다 — 실측 7건 중 3건): (c) 가 성립하면 막지 않고,
            //        성립하지 않으면 이어받지 못한다.
            //    판정 시점: N 이 정착한(자격 있는) 프레임부터 매 프레임 보고, 늦어도 N 자신의 STARTED 가 판정될 프레임(dwell)에
            //        정한다 — 그때까지 근거가 없으면 이어받지 않는다(가를 수 없으면 이어받지 않음). 이어받지 않기로 하면 보류한
            //        ENDED 를 그 프레임에 원래 시각(마지막 반경 내 관측)으로 내고, N 은 자기 STARTED 를 평소대로 낸다
            //        (시각 = 판정 − (dwell + lead) 그대로: 판정을 N 의 STARTED 프레임 뒤로 미루지 않는다).
            //    (c) 의 한계: 덮임 < 이 값인 조각 트랙은 가린 트랙으로 기록되지 않고(N 이 그 조각의 사람이어도 소거가 성립),
            //        B 위에 겹친 중복 박스 트랙이 N 뒤에도 관측되면 B 가 "설명된" 것처럼 보인다(둘 다 Re-ID 반증만이 막는다).
            //    새 트랙 둘이 같은 프레임에 한 보류의 후보면 낮은 track_id 가 이어받는다(트랙별 판정은 track_id 순).
            //    N 이 두 보류의 자리에 모두 들면 가까운 자리부터(같으면 오래된 episode 부터) 본다. 가까운 쪽이 아직 정해지지
            //    않았으면 먼 쪽을 먼저 가져가지 않는다.
            //  - 보류 시간: 정착 구간이 열린 채 소멸 = 마지막 관측부터, F2 보류 중 소멸 = 그 보류가 열린 때부터 loiter_merge_sec.
            //    → ENDED 가 늦는 상한은 F2 와 같다(클립 링 window 그대로). 못 이으면 ENDED 는 원래 시각(마지막 반경 내 관측)으로.
            //  - 좌·우 변으로 나가며 사라진 트랙(Transit ExitedFrame 이 나가는 소멸)은 보류하지 않는다 — 떠난 증거가 있다.
            //  - 이어받은 뒤의 정체성: 새 트랙 자신의 값(다른 이벤트의 같은 트랙과 일치). 끝까지 미해석이면 ENDED 의 정체성은
            //    비어 있다 — episode 가 들고 있던 이름을 붙이지 않는다(사용자 결정 12-04: 소거는 Re-ID 확인이 아니다).
            //    이어받은 구간의 Transit Settled 는 없다(F2 와 같음).
            //    Fall 상태는 옮기지 않는다(트랙별 — 누운 채 이어받아도 Fall 은 직립 표본이 있어야 다시 난다).
            //  - 알려진 한계: 새 트랙이 옛 트랙의 소멸 판정 전에 자기 STARTED 를 내면(max_missed_sec ≥ loiter_dwell_sec 인
            //    설정에서만 가능) 잇지 못하고 보류 ENDED 가 시간 초과로 나간다. max_missed_sec ≥ loiter_merge_sec 이면 소멸
            //    판정 때 보류 시간이 이미 지나 보류 자체가 없다. 둘 다 시작할 때 warn.
            // 0 = 끔(기존 동작: 소멸 프레임에 ENDED). loiter_merge_sec = 0 이면 이것도 꺼진다.
            float occlusion_cover_min = 0.3f;
            // F1 — 이동 판정에 2D 이동 필수. 3D 판정(평활 Z 포함)이 반경·Transit 거리를 넘어도, 화면상(2D 박스 중심)
            // 이동이 2D 반경(loiter_radius_ratio)·2D Transit 거리(transit_dist_ratio)를 넘지 않으면 이동이 아니다.
            // 예외: Transit ExitedFrame(프레임 이탈)은 2D 거리 조건 면제 — 경계 접촉 + 소멸이 이동의 증거.
            // 이유: 상대 깊이 Z 가 정지한 사람에게서도 몇 초 단위로 흘러(실측-MX450 long.mp4: 정지 구간 Z 범위
            // p50 0.15 > 반경 0.10) "z 만 바뀐 떠남 → 즉시 재정착" 과 제자리 Transit 을 만들었다.
            // 알려진 한계: 카메라 축 방향으로만 움직이면(다가오기·멀어지기) 떠남·Transit 을 놓칠 수 있다
            // (박스 높이 변화로 보완하는 안은 1차 범위 밖 — 기록만). false = 기존 동작(3D 단독 판정).
            bool move_require_2d = true;
            // F1 의 반대(post-freeze V5): 화면상(2D) 이동이 2D 반경 × 이 값을 넘으면 3D 와 무관하게 이동이고, 정착 구간이어도
            // 떠남 대기(loiter_leave) 없이 바로 끝난다.
            // 이유: 12/3 촬영본에서 걸어 나가는 중 Loitering STARTED 4건(구간 2D 최대 137–209 px) — 2건은 3D 로 반경 안
            // (Z 가 작으면 옆 이동이 3D 에서 작게 잡힘), 2건은 떠남 대기 1 s 가 0.1–0.5 s 짧게 나간 것을 흡수.
            // 2배(128 px)면 4건 모두 없어지고 나머지 19건(착석·체류 14건 = 발화까지 구간 2D 최대 ≤ 73 px)은 그대로
            // [계산: 12/3 서버 재생 로그 프레임별 재계산, runs/V/b_recalc.py B2=1]. 0 = 끔(기존 동작).
            // 정착 구간은 먼 조건이 그 트랙의 연속 2 관측에서 성립해야 끝난다(사용자 결정 12-04, N1): 박스가 한 프레임 튄
            // 것만으로 구간을 끝내지 않는다. 첫 먼 프레임은 이 규칙으로는 아무 일도 하지 않는다 — 기존 2D/3D 판정대로
            // (반경 밖이면 떠남 대기, 3D 로 반경 안이면 표본만 넣지 않고 유지). 2 프레임이면 위 4건은 여전히 없어진다
            // [계산: runs/V/N1/n1_far2d_jitter.py]. 정착 전 구간은 첫 먼 프레임에 바로 리셋(그대로): 정착 전에는 원래
            // 반경 밖 한 프레임에 리셋되고(대기 없음), 잘못 리셋해도 정착이 settle_sec 안에서 다시 시작될 뿐이다.
            float move_2d_far_k = 2.0f;
            // ② 박스 크기 비례 2D 반경. 2D "같은 자리" 반경 R(h) = clamp(k·h, loiter_radius_ratio·W, radius_max_ratio·W),
            // h = 구간의 반경 내 관측 박스 높이 median (순간 박스가 아님 — 다가오며 커지는 박스가 반경을 키우지 않게).
            // 적용: F1 의 2D 이동 문턱과 2D 폴백 반경(R), F2 의 같은 자리(2R, 두 구간 중 큰 h),
            // Transit 2D 거리(max(transit_dist_ratio·W, 2R) — "같은 자리(≤ 2R)는 Transit 아님" 유지, ExitedFrame 은 그대로).
            // 이유: 카메라 가까운 큰 박스는 정지 중에도 중심이 64 px 넘게 흔들린다(실측-Jetson R0 long.mp4: 3D 로 반경 밖인
            // 정지 프레임 중 2D 64 px 초과 = 박스 높이 300~600 px 20 %, ≥ 600 px 71 % → k 0.20 이면 9 % / 42 %).
            // 작은 박스(k·h ≤ 하한)는 지금과 같다. 0 = 끔(고정 반경, 기존 동작).
            float radius_box_k = 0.0f;
            float radius_max_ratio = 0.15f;   // R 상한 = 프레임 폭 × 비율 (하한보다 작으면 하한으로)
            // ② 적용 범위. false(기본) = 위 전부(F1·2D 폴백·F2 2R·Transit 2D). true = 정지 판정(checkSettle 의 2D 반경:
            // F1 문턱 + 깊이 없는 2D 폴백)에만 R(h), F2 같은 자리(2R)와 Transit 2D 문턱은 고정 반경 그대로.
            // 이유(실측-Jetson R1): 전부 적용하면 F2 의 2R 이 실제 이동(138~238 px)까지 이어 붙였다 — F1 이득만 남기는 변형.
            bool radius_box_f1_only = false;

            // ---- 3D 판정 (k-단위). 기본값은 보수적 placeholder — 타겟(Jetson)
            //      에서 debug 로그(평활 Z, disp, transit 거리)로 보정할 것. ----
            // 정착 반경(3D). 평활 지터의 ~3배 이상이어야 정지 중 anchor 가 안 리셋됨.
            float loiter_radius_rel = 0.10f;
            // Transit 유의미 거리(3D). loiter_radius_rel 보다 충분히 커야 함.
            float transit_dist_rel = 0.25f;
            // Transit 유의미 거리(2D 폴백) = 프레임 폭 × 비율 (720p 폭 1280 → 192px).
            float transit_dist_ratio = 0.15f;
            // 3D 평활(현재 위치 추정): 최근 이 시간 안의 유효 position 축별 median.
            float smooth_window_sec = 1.0f;
            // 평활값·구간 3D 인정 최소 표본 수. 미만이면 "3D 없음" → 2D 폴백.
            int smooth_min_samples = 2;
            // ExitedFrame: 마지막 관측 box 가 프레임 경계에서 이 px 이내.
            int exit_margin_px = 10;
            // ExitedFrame 으로 치는 변 (GRAPH_EXIT_EDGES=lr|all, 사용자 결정 12-04). true(기본, lr) = 마지막 관측 box 가
            // 왼쪽·오른쪽 변에 닿았을 때만 프레임 이탈. 위·아래 변에만 닿은 소멸은 경계 밖 소멸과 같게 끝난다(Transit 없음,
            // 열린 Loitering 은 ENDED 로 닫힘). 이유: 문간 카메라에서 서 있는 사람의 박스는 거의 항상 위·아래 끝에 닿아
            // 있어(높이 700 px 이상), 겹침·가림으로 트랙이 끊기면 그 자리에서 사라진 것이 "화면 밖으로 나감"이 됐다
            // (12/3 재생 4번 01:28 겹침 → EXITED_FRAME). 사람이 실제로 드나드는 곳은 좌·우 변이다.
            // false(all) = 네 변 모두(기존 동작). Re-ID 의 skip_border 는 이 값과 무관하게 네 변을 본다.
            bool exit_edges_lr = true;

            std::set<int> event_classes{0, 15, 16};
            // loitering/transit 판정 대상 COCO class id 화이트리스트.
            // 비면(empty) = 전체 허용(필터 off). 기본 person(0)/cat(15)/dog(16).
            // 정적 가구(소파57/화분58/책73/꽃병75/식탁60)는 상시 오발생 → 제외.

            // ---- Fall (bbox 1차, event_model §1.2 예외) ----
            // 판정 대상. person 만 — aspect 휴리스틱은 직립 보행 체형 전제.
            std::set<int> fall_classes{0};
            // "서 있었다": window 안에 h/w ≥ 이 값인 관측이 있어야 함.
            float fall_aspect_standing = 1.5f;
            // "넘어졌다": 현재 h/w ≤ 이 값. 0.8(12-03, 이전 0.7).
            // 근거(실측-Jetson 박스 로그로 판정 규칙 오프라인 재현): 촬영 넘어짐 1·6·2·7 번이 0.7 이면 2/4 — 6번은 무릎 꿇었다
            // 눕는 2단계라 ≤ 0.7 까지 1.27 s(> window), 2번은 카메라 쪽으로 누워 최소 0.74. 0.8 이면 4/4.
            // 대가(사용자 결정으로 감수): 실제 넘어짐 없는 long.mp4 330 s 에서 쭈그림 오탐 1 → 2건.
            float fall_aspect_fallen = 0.8f;
            // 서 있던 관측 → 현재 까지 허용 시간. 천천히 눕기(> window)와 구분.
            // ~5fps(MX450) 샘플링에서 0.6s 는 표본 2~3개뿐이라 1.0s 로 둠. 실측 튜닝.
            float fall_window_sec = 1.0f;
            // 전이 최소 시간 (GRAPH_FALL_TRANSITION_MIN_SEC, 사용자 결정 12-05). 직립(h/w ≥ standing) → 넘어짐(h/w ≤ fallen)이
            // 이 시간보다 빠르면 박스 흔들림으로 보고 Fall 을 내지 않는다. 0 = 끔(기존 동작).
            // 근거(실측 영상 8개, "Fall judged" 로그): 실제 넘어짐 7건의 전이 0.33–0.83 s, 오탐 1건(카메라 바로 앞에서 일어서는
            // 사람 — 박스가 위쪽 변에 잘림, 964x703)은 0.07 s 에 직립 표본 2/30.
            //  - 재는 값 = (가장 최근 직립 표본 뒤 "첫" 넘어짐 표본의 시각) − (그 직립 표본의 시각). 누워 있는 동안 늘지 않는다
            //    → 빠른 전이는 그 직립 표본이 window 에 남아 있는 내내 거절된다(늦게 따라 나가지 않음).
            //    FallData::transition_sec(판정 프레임 − 직립 표본)과 다르다: 하강량이 뒤늦게 차서 몇 프레임 뒤 판정되는
            //    Fall 은 transition_sec 가 더 크지만 여기서는 첫 넘어짐 프레임으로 잰다. 사이 표본(fallen < h/w < standing)은
            //    직립도 넘어짐도 아니라 건너뛴다(천천히 숙였다 넘어지면 그만큼 길게 잰다).
            //  - 경계: 전이 ≥ 값이면 Fall(값과 같으면 나감).
            //  - 거절은 fired 를 세우지 않는다: 다시 서서(새 직립 표본) 보통 속도로 넘어지면 나간다. 직립↔넘어짐을 빠르게
            //    오가는 흔들림은 매번 새 빠른 전이라 매번 거절된다.
            //  - 재는 것은 넘어짐의 길이가 아니라 **종횡비가 standing(1.5)에서 fallen(0.8)까지 내려가는 시간**이다. 기준이 되는
            //    직립 표본은 h/w ≥ standing 인 "마지막" 프레임 — 넘어지기 시작한 때가 아니라 이미 기울던 도중일 수 있다.
            //  - 한계(실제 넘어짐인데 거절되는 경우):
            //    · 오래 서 있다가 넘어져도 1.5 → 0.8 구간을 값보다 빨리 지나면 거절된다.
            //    · 넘어지는 도중 박스가 한 프레임 ≥ standing 으로 튀면 기준 표본이 그 프레임으로 바뀌어 거절될 수 있다
            //      (넘어짐 직전 프레임만 흔들림으로 직립이고 그 앞은 사이 값인 경우 포함, scene_check 34h).
            //    · 직립 표본 바로 뒤에 넘어짐 모양이 한 프레임 튀면 그것이 "첫 넘어짐 표본"이 된다(첫 넘어짐 표본에는 하강량을
            //      요구하지 않는다) → 뒤의 실제 넘어짐도 그 직립 표본이 window 에 있는 동안 거절된다.
            //  - 한계(시각): 표본 시각은 영상 pts 가 아니라 **프레임이 도착한 시각**이다(frame_grabber.cpp on_new_sample 의
            //    now_ns → FrameHeader.timestamp_ns → graph.update). 디코더·RTSP 가 멈췄다 몰아 보내면 간격이 실제보다 좁게
            //    찍혀 실제 넘어짐을 거절하는 쪽으로 간다(라이브 카메라에서 미측정 — 재동결 뒤 "Fall rejected" 분포로 확인).
            //  - 한계(처리 fps): 30 fps 에서는 4 프레임(0.133 s) 이하의 전이가 거절된다. 프레임 간격이 값 이상(0.15 s = 약
            //    6.7 fps 이하)이면 아무것도 거르지 못한다. 미검출 공백이 낀 흔들림도 그 간격만큼 길게 재어 통과한다(34k).
            //  - window 이상이면 어떤 Fall 도 나갈 수 없다(시작 때 경고, main.cpp).
            float fall_transition_min_sec = 0.15f;
            // 발생 시각 앞당김(초, EVENT_LEAD_*_SEC). 판정(관측) 프레임에서 고정으로 당긴다(사용자 결정 12-03) — 클립 마커·창이
            // 행동 직전 상황부터 보이게. box·keyframe·장면은 판정 프레임 그대로. Loitering ENDED 에는 쓰지 않는다.
            //   Loitering STARTED = 판정 − (loiter_dwell_sec + lead_loiter_sec)   기본 3.5 s
            //   Fall              = 판정 − (fall_window_sec + lead_fall_sec)      기본 2.0 s
            //   Transit(Settled·Exited) = 출발 − lead_transit_depart_sec            기본 0.5 s (아래)
            float lead_loiter_sec = 0.5f;
            float lead_fall_sec = 1.0f;
            // Transit 시각 = 출발 기준 (사용자 결정 12-04, EVENT_LEAD_TRANSIT_DEPART_SEC / EVENT_TRANSIT_BACK_MAX_SEC).
            // 출발 = 출발점 A 가 된 구간(직전 정착 구간, 없으면 입장 구간)의 마지막 반경 내 관측. 시각 = 출발 − lead_transit_depart.
            // 예전(판정 − 1.5 s, 판정 = 도착 + settle 또는 마지막 관측)은 시각이 도착·소멸에 묶여, 걸어간 시간에 따라 실제
            // 출발보다 −1.5 … +3.2 s 로 흩어졌다(12/3 재생 38건: 출발 ±0.5 s 안 6건). 출발 기준이면 38건 모두 출발 − lead
            // [계산: runs/W2/item6_transit_time.py].
            //  - lead 0.5 s: 마지막 반경 내 관측은 이미 움직이기 시작한 뒤다(반경 0.05 W 를 벗어나야 하고 3D 는 1 s 평활이
            //    늦춘다 — 정착 구간에서 2D 변위 0.3 R 이하였던 마지막 관측부터 중앙값 약 1.1 s [계산]) → 조금 앞에서 시작.
            //    0.5 s 까지는 38건 모두 출발 ±0.5 s 안이고 1.0 s 면 3건뿐이다. lead_loiter 와 같은 값.
            //  - transit_back_max: 판정 − 시각의 상한(초). 멀리 천천히 간 이동은 출발이 오래전이라, 그대로 두면 클립
            //    (시각 − PRE ~ 판정 + POST)이 길어지고 서버의 unknown-N as-of 여유(이벤트 시각 + 5 s)를 넘는다. 넘으면 시각 =
            //    판정 − 상한(출발보다 늦은 시각). 12/3 재생: 판정 − 시각 중앙값 2.4 s, 최대 5.2 s → 5 s 상한에 1건 걸림(시각 0.2 s 늦어짐).
            //    0 이면 시각 = 판정. 출발을 모르면(방어: 0) 판정 − lead.
            //  - box·keyframe·장면(present)·가구 위치는 그대로 판정 프레임(Settled) / 마지막 관측(ExitedFrame) 값이다.
            //  - 순서(wall_time): Settled 는 같은 도착 구간의 STARTED(구간 시작 − 0.5 s)보다 앞선다(출발 ≤ 도착 구간 시작).
            //    출발 구간의 Loitering ENDED(= 마지막 반경 내 관측 = 출발)보다는 lead 만큼 앞선다(감수 — 예전에도 Exited 가
            //    ENDED 보다 앞설 수 있었다).
            float lead_transit_depart_sec = 0.5f;
            float transit_back_max_sec = 5.0f;
            // centroid 하강량 / 프레임 높이 ≥ 이 값. 줍기·숙이기(중심 하강 작음) 배제.
            float fall_descent_min = 0.05f;
            // depth_confirmed: 전·후 3D 의 |ΔZ|/Z ≤ 이 값 (같은 거리의 같은 물체).
            // MX450 실측 Z 지터(정지 ±20%, 이동 시 더 큼)를 감안해 0.5 로 완화.
            float fall_z_consistency = 0.5f;
            // Fall 직후 Transit 억제 (GRAPH_FALL_TRANSIT_SUPPRESS_SEC, 사용자 결정 12-04). 넘어진 트랙은 다시 일어설 때까지
            // (FallState::fired 해제 = h/w ≥ fall_aspect_standing) 또는 Fall 판정 뒤 이 시간이 지날 때까지 — 먼저 오는 쪽 —
            // Transit Settled·ExitedFrame 을 내지 않는다. 0 = 끔(기존 동작).
            // 이유: 넘어지며 몸이 옮겨 간 자리(박스 중심이 반경 밖)에 1 s 누워 있으면 "이동해 멈춤"이 따라 나갔다
            // (12/3 재생 Fall 7건 중 4건에 SETTLED, 판정 차 1.5–3.3 s). 누운 박스는 가로로 길어 좌·우 변에 닿기도 쉽다.
            //  - 억제된 판정도 출발점 A 는 소비한다(Settled 는 checkSettle 이 이미 지움) → 다음 Transit 은 누운 자리에서 시작.
            //  - 기준 시각: Settled = 판정 프레임, ExitedFrame = 마지막 관측(둘 다 Fall 판정 프레임과의 차).
            //  - 같은 트랙 id 에만 묶인다. 넘어진 뒤 잠깐 놓쳤다 다시 잡혀도 tracker 가 id 를 유지하면(미관측 <
            //    max_missed_sec, IoU 매칭) Fall 상태가 그대로라 억제가 이어진다. id 가 바뀌면(새 트랙) Fall 과 연결되지 않는다:
            //    새 트랙은 입장 구간부터 시작하므로 누운 채 그대로면 Transit 이 없고(출발점 = 그 자리), 누운 채 Transit
            //    거리 이상 움직였다 멈추면 Transit 이 나간다(min_seen_sec 의 관측 1.5 s 조건은 적용됨).
            //  - Loitering(누운 자리의 STARTED/ENDED)은 억제하지 않는다: 넘어진 뒤 움직이지 않는다는 정보다.
            float fall_transit_suppress_sec = 5.0f;

            // ---- 장면 동반 대상 (Event.present) ----
            // 대상 클래스 = event_classes 재사용(가구 제외, 빈 집합 = 전체). 관측된(missed=0) 트랙만.
            // 이벤트당 상한. 0 = present 끔. 서버 저장/전송 크기 보호(1개 ≈ 20~60B).
            int scene_max_objects = 16;
            // 이 hits 미만 트랙 제외 = 1~2 프레임짜리 오검출 깜빡임 거르기. 주체 이벤트 판정과 달리
            // 동반 대상은 상태 기계를 거치지 않아 오검출이 그대로 실린다. Re-ID min_hits(5)·min_track_sec(1.5 s) 보다 낮게:
            // (5fps 에서 ≈0.6s, 30fps 에서 ≈0.1s). 기본 설정에서는 아래 min_seen_sec(1.5 s)가 더 엄격해 이 값은 사실상
            // 쓰이지 않는다(정체성이 해석된 트랙은 Re-ID min_hits 를 이미 넘었다). min_seen_sec = 0 일 때만 이 값이 거른다 —
            // 그때는 막 들어온 사람도 장면에 들어간다.
            int scene_min_hits = 3;
            // 잠깐 보인 트랙 제외 (GRAPH_MIN_SEEN_SEC, 사용자 결정 12-04). 트랙의 자격 = 관측 누적 시간(Track::seen_ns —
            // 매칭된 프레임의 프레임 간격 합, 미관측 구간 제외) ≥ 이 값 이거나 정체성이 해석됨(profile_id 있음).
            // 자격이 있는 트랙만 (1) 동반 대상(Event.present)에 실리고 (2) Loitering STARTED · Transit Settled/ExitedFrame 의
            // 주체가 된다. 0 = 끔(기존 동작: present 는 hits 만, 주체 조건 없음).
            //  - 나이(ts − first_seen)가 아닌 이유(ReIdPolicy::min_track_sec 와 같음): 트랙은 미관측인 채 max_missed_sec(2 s)
            //    까지 살아 있어 깜빡이는 정적 오검출은 나이만 쌓인다. 12/3 재생 1번 trk 23(화면 왼쪽 위 고정 오검출):
            //    관측 26 프레임 → 1.9 s 미관측 → 1 프레임 재관측에 dwell 3.2 s 로 STARTED 가 나갔다(dwell 은 구간
            //    시작부터의 경과 시간이라 미관측 구간도 센다). 관측 누적은 약 0.87 s 뿐이다.
            //  - Loitering STARTED: dwell 이 찼어도 자격이 없으면 내지 않고(episode 도 열지 않음 → ENDED 도 없음), 같은 구간에서
            //    자격이 생기는 프레임에 낸다(미룸 — 가림이 잦은 실제 사람은 늦게라도 나간다). 시각은 그 판정 프레임 기준.
            //  - Transit Settled: 정착했을 때 자격이 없으면 같은 구간에서 자격이 생길 때 낸다. 그 전에 구간이 끝나면 없음.
            //    ExitedFrame: 소멸한 트랙이 끝내 자격이 없었으면 없음.
            //  - Loitering ENDED 는 따로 보지 않는다: STARTED 가 나간 episode 만 닫으므로 짝이 맞는다. 자격은 한번 얻으면
            //    유지한다(프로필 삭제로 정체성이 초기화돼도 열린 episode 는 닫힌다).
            //  - Fall 은 주체 조건 면제(안전 이벤트). Fall 판정은 window 안의 직립 표본 + 하강 + 누운 비율이 필요해 정적
            //    오검출이 만들기 어렵고, 넘어지는 순간 트랙이 끊겨 새 트랙이 되면(관측 누적 0 부터) 조건이 진짜 넘어짐을
            //    지운다(12/3 재생 4번 Fall 2건의 판정 프레임에는 관측 0.5–0.6 s 짜리 새 트랙이 함께 있었다 [계산]).
            //    Fall 의 present 에는 같은 장면 조건이 적용된다. UnknownDetected 는 해석된 트랙이라 해당 없음.
            //  - Re-ID 겹침 게이트(maxOverlap)의 상대 조건은 그대로 hits 만 본다(다른 목적).
            // 기본 1.5 s = Re-ID warm-up(min_track_sec)과 같은 값. 근거 [계산: runs/W2/item2_min_seen.py, 12/3 재생 8회]:
            // 오검출 동반 3건·오검출 주체 STARTED/ENDED 1쌍이 빠지고, 0.1–0.2 s 조각 트랙의 EXITED 3건이 빠진다.
            float min_seen_sec = 1.5f;

            // ---- 화면 속 주체 억제 (GRAPH_SCREEN_SUPPRESS, 기본 켬. false = 동결본(626fccb)과 같은 동작) ----
            // 프레임 판정 "화면 속": 주체 박스가 인정된 place.screen_classes(tv) 박스 안에 place.screen_contained(0.9) 이상
            // 들어감 + (screen_area_ratio > 0 이면) 주체 넓이 < tv 넓이 × screen_area_ratio. 이것을 트랙별로 시간 평활해
            // "화면 속 주체"로 정해진 트랙은 Fall 말고는 이벤트를 내지 않는다. 판정 대상은 place 와 같다(주체 = event_classes —
            // 사람·고양이·개). 이유: 라이브 16 분에 화면 판정 6545 회, 이벤트 122 건·트랙 id 365 까지 — 대부분 화면 속 사람이었다.
            //  - 넓이 조건은 억제 판정에만 쓴다. 가구 위치(place) 의 relation 3("screen", 이벤트 places·place summary·평가)은
            //    그대로 place.screen_area_ratio(0.5)를 쓴다 → 이 값은 place 결과를 바꾸지 않는다.
            //    기본 0 = 넓이 제한 없음: 화면 클로즈업(얼굴·상반신이 tv 의 절반 넘게 참)도 억제한다 [실측-Jetson 라이브 trk 236:
            //    ov 0.83~1.00, cv 0.51~0.95 — tv 의 절반보다 커서 place 의 screen 이 아니었다]. 0.5 = 예전(place 와 같은) 판정.
            //    감수하는 대가: tv 박스(창문·모니터 오인 포함) 안에 90 % 이상 들어가는 실제 사람은 tv 보다 크지 않은 한 억제된다
            //    (tv 앞에 선 사람은 보통 tv 보다 키가 커서 90 % 안에 들지 않는다). 그래도 Fall 은 나간다(아래).
            //    place.overlap_front 가 screen_contained 보다 크게 설정되면 그 쌍은 판정 목록에 없어 화면 판정도 없다(place 와 같음).
            //  - 근거는 관측된 프레임만 센다. "관측 시간" = 그 트랙이 관측된 프레임마다의 프레임 간격(Track::seen_ns 의 증분 —
            //    미관측 공백은 빠지고 한 간격은 0.5 s 상한). 판정이 없는 프레임(트랙 미관측)은 상태를 바꾸지 않는다.
            //  - 들어감: 연속으로 관측된 화면 판정 프레임이 3 개 이상이고, 그 연속 구간의 관측 시간(첫 판정 → 지금)이
            //    screen_enter_sec 이상. 화면 아님 판정 한 프레임이면 연속 구간을 처음부터 다시 센다(들어감이 늦어질 뿐).
            //  - 풀림: 화면 속이 된 뒤 최근 관측 시간 2 × screen_release_sec 창 안에서 화면 아님 판정의 관측 시간이
            //    screen_release_sec 이상이 된 화면 아님 프레임 (= 창의 절반 이상이 화면 아님. 계속 화면 아님이면 release 뒤).
            //    화면 판정 한 프레임은 몫을 조금 줄일 뿐 처음부터 세게 하지 않는다 → 박스가 tv 가장자리에 걸쳐 판정이 섞이는
            //    실제 사람도 화면 아님이 절반 이상이면 풀린다.
            //  - screen_enter_sec = 0 / screen_release_sec = 0 = 프레임 판정을 그대로 따른다(첫 화면 판정에 들어감 / 첫 화면 아님에 풀림).
            //  - 가구 캐시에 tv 가 인정되기 전(처음 본 뒤 persist_sec)이나 PLACE_ENABLED=0 이면 판정이 없어 "화면 아님".
            //    한계: 시작 직후(tv 인정 1.5 s + 들어감 0.5 s)에는 화면 속 사람도 억제되지 않는다 — Re-ID 해석(기본 약 2.5 s)과
            //    여유가 0.5 s 뿐이라 tv 인정이 늦으면 UnknownDetected 가 샐 수 있다.
            //  - 화면 속인 동안: Loitering STARTED · Transit Settled 는 미룬다(min_seen_sec 자격과 같은 방식 — 같은 구간에서 풀리면
            //    그때 낸다), Transit ExitedFrame 은 내지 않는다, Re-ID 표본을 모으지 않는다(→ 해석·UnknownDetected·얼굴
            //    채점 없음), 다른 이벤트의 동반(present)에서 뺀다, 가림 이어받기(A)의 새 트랙이 되지 않는다.
            //  - Fall 은 면제: 끔과 같은 프레임·시각·내용으로 나간다(안전 이벤트. 화면 규칙은 2D 뿐이고 tv 인정이 느슨해 창문·
            //    모니터·스크린도 tv 로 인정되며, 인정된 tv 는 주체가 겹쳐 있는 동안 캐시에 남는다 → 그 안의 실제 사람일 수 있다).
            //    정체성은 화면 속이 되기 전에 해석된 값이고, 아니면 빈 값(Re-ID 를 건너뛰므로 미해석). 동반은 같은 장면 규칙.
            //    Fall 직후 Transit 억제(fall_transit_suppress_sec)도 끔과 같다.
            //  - 이미 열린 episode(STARTED 가 나간 것)의 ENDED 와 F2·A 보류 ENDED 는 그대로 나간다 — 서버는 짝을 기대한다.
            //    이미 해석된 정체성·대기 중인 얼굴 사진 UnknownDetected 도 그대로.
            //  - 켜면 info 로그: 트랙이 화면 속 상태로 들어감·풀림, 미룬 STARTED·Settled(구간당 한 번), 버린 ExitedFrame,
            //    화면 속인 채 나간 Fall ("graph screen: trk=…"). 끄면 아무 줄도 없다.
            //  - 끄기: GRAPH_SCREEN_SUPPRESS=0 → 이벤트·로그가 동결본과 같다(평가 재생으로 동결본을 재현할 때 필요).
            //    검사 도구(scene_check 등)처럼 동결본 동작을 확인하는 곳은 false 로 명시한다.
            bool screen_suppress = true;
            float screen_enter_sec = 0.5f;
            float screen_release_sec = 2.0f;
            float screen_area_ratio = 0.0f;   // 억제 판정의 넓이 상한 (tv 넓이 대비, 0 = 제한 없음, 0.5 = place 의 screen 과 같음)

            // ---- 그룹 NMS (tracker 입력 직전) ----
            // YOLO NMS 는 클래스별이라 한 동물에 cat·dog 박스가 함께 남고, 트랙이 2개 생긴다
            // [실측-MX450: dog1 트랙 1·9, dog2 트랙 0·8 이 같은 동물. 이중 박스 IoU 0.96~0.99].
            // 이 클래스들 안에서는 클래스를 무시하고 IoU ≥ group_nms_iou 인 박스를 하나로 — confidence 최고
            // 박스를 box·class 째로 남긴다. 비면 끔. teddy bear(77)는 넣지 않는다: 비대상 클래스라 게이트로
            // 이미 동물 트랙과 분리되고, 넣으면 실제 장난감이 개와 합쳐지거나 개 박스가 77 로 남을 수 있다.
            std::set<int> group_nms_classes{15, 16};
            // 0.7: 같은 동물의 이중 박스(≥0.96)는 지우고, 붙어 누운 두 동물(부분 겹침)은 남기는 쪽으로 높게.
            float group_nms_iou = 0.7f;

            ReIdPolicy reid{};
            // 가구 기준 위치 (EventDTO.places). place.hpp 의 PlaceParams — 대상 클래스·판정 임계·안정화.
            PlaceParams place{};
        };

        /**
         * @param reid    Re-ID 추출기 (비소유, nullable). nullptr = Re-ID 끔.
         * @param gallery 정체성 갤러리 (비소유, nullable). nullptr = 임베딩만 모으고 판정 안 함.
         *                둘 다 수명은 graph 보다 길어야 한다 (main 이 소유).
         */
        SpatioTemporalGraph(int frame_width, int frame_height, Params params,
                            IReIdExtractor* reid = nullptr,
                            IProfileGallery* gallery = nullptr);

        /**
         * 한 프레임 처리: 그룹 NMS → trackId 부여(in-place) → Re-ID(정책 통과 트랙) → 이벤트 판별.
         * @param dets   join 끝난 원본 좌표 detection (position 은 채워졌을 수도).
         *               그룹 NMS(Params::group_nms_classes)로 지운 중복 검출은 이 벡터에서 빠진다
         *               (호출자의 표시에도 남은 박스만 그려진다).
         * @param ts_ns  프레임 캡처 시각.
         * @param frame  원본 BGR 프레임 (Re-ID crop 용). 비면 이 프레임은 Re-ID 생략.
         * @return 이번 프레임에 발생한 이벤트(없으면 빈 벡터).
         */
        std::vector<Event> update(std::vector<inference::Detection>& dets,
                                  std::uint64_t ts_ns,
                                  const cv::Mat& frame = cv::Mat(),
                                  const IDepthQuery* depth = nullptr);

        /**
         * 관측 단절: 입력이 끊겼거나(재시작 전) 종료할 때. update() 가 더 오지 않으면 트랙이 소멸하지
         * 않아 열린 Loitering episode 가 영영 닫히지 않는다 → 여기서 닫는다.
         *  - 열린 episode → Ended(observation_cut). 시각/박스 = 마지막 관측 (트랙 소멸 경로와 같은 규칙)
         *  - Transit ExitedFrame 은 내지 않음: 프레임 밖으로 나간 게 아니라 관측이 끊긴 것 → 거짓 이벤트
         *  - 트랙/이벤트 상태 전부 제거. 재시작 후 첫 프레임은 새 트랙. 정체성은 갤러리(profile)가 잇는다
         * update() 와 같은 스레드에서만 (graph 는 단일 스레드 전용).
         * @return Ended 이벤트들 (열린 episode 가 없으면 빈 벡터)
         */
        std::vector<Event> endObservation();

        // ---- 서버 프로필 동기화 (G) — update() 와 같은 스레드에서, 프레임 사이에 ----
        // old_id(엣지 로컬 unknown)가 new_id(서버 등록 프로필)로 합쳐짐: 화면 안 트랙, 머묾 상태(보류 Ended 포함),
        // 장면 스냅샷의 old_id 를 new_id·known 으로 바꾼다 → 이후 이벤트는 등록 이름으로 나간다. 이미 나간 이벤트는
        // 그대로(서버 as-of 가 old_id 를 푼다). 얼굴 사진 대기 중인 UnknownDetected 는 old_id 그대로 둔다(로컬 id 의
        // 감지 기록이라 서버가 merged_from 으로 이미 안다). @return 바꾼 트랙 수
        int remapProfile(const std::string& old_id, const std::string& new_id, bool known);
        // 프로필 삭제(사용자 결정 12-03: 화면 안 트랙은 바로 다시 해석 → 새 unknown): 그 프로필의 트랙은 정체성을
        // 초기화하고, 머묾 상태·장면 스냅샷의 id 는 비운다(지운 사람 이름으로 이벤트가 나가지 않게). 얼굴 사진 대기
        // 중인 그 사람의 UnknownDetected 는 버린다(지운 사람의 사진·임베딩을 보내지 않음). @return 초기화한 트랙 수
        int forgetProfile(const std::string& id);

        // 얼굴 사진 채점기 연결 (비소유, nullable). update() 전에 한 번. nullptr = 끔(즉시 몸 crop).
        void setFaceScorer(IFaceScorer* scorer, FacePhotoPolicy policy);
        void setFaceScorer(IFaceScorer* scorer);   // 기본 정책 (GCC: 중첩 struct 기본 인자 제약 때문에 오버로드)
        const FaceStats& faceStats() const { return face_stats_; }
        std::size_t pendingUnknowns() const { return pending_unknown_.size(); }

        // F1·F2 계측 (main 이 종료 시 요약 로그)
        struct SettleStats {
            long long merged = 0;              // F2: 보류 중 원래 자리에 재정착 → 같은 episode 로 이음
            long long ended_elsewhere = 0;     // F2: 보류 중 다른 자리에 정착 → 보류한 Ended 를 그때 냄
            long long ended_expired = 0;       // F2: 보류 시간 초과 → Ended
            long long ended_lost = 0;          // F2: 보류 중 트랙 소멸·관측 단절 → Ended
            long long z_only_moves = 0;        // F1: 3D 로는 반경 밖인데 2D 로는 안이라 이동으로 보지 않은 관측
            long long far_2d_moves = 0;        // F1 반대: 3D 로는 반경 안인데 2D 이동이 move_2d_far_k × 반경을 넘어 이동으로 본 관측
            long long far_2d_leaves = 0;       // F1 반대: 정착 구간이 2D 로 멀리 가서(연속 2 관측) 떠남 대기 없이 끝난 수
            long long far_2d_single = 0;       // 정착 구간의 첫 먼 프레임(아직 1 관측) — 이 규칙으로는 끝내지 않은 수
            long long transit_2d_rejected = 0; // F1: 3D 거리는 넘었지만 2D 거리 미달로 Transit 아님
            long long transit_after_fall = 0;  // Fall 직후(일어서기 전, fall_transit_suppress_sec 안)라 내지 않은 Transit
            long long fall_too_fast = 0;       // 전이가 fall_transition_min_sec 보다 빨라 내지 않은 Fall (직립 표본당 1)
            long long occlusion_held = 0;      // A: 가려진 채 소멸 → ENDED 를 보류
            long long occlusion_carried = 0;   // A: 보류 중 새 트랙이 같은 자리에 정착 → episode 를 이어받음
            long long occlusion_expired = 0;   // A: 보류 시간 초과 → ENDED
            // A: 그 자리에 정착한 새 트랙이 이어받지 못한다고 정해져 보류를 닫음 → ENDED (가린 사람의 행방이 설명되지 않고
            // Re-ID 증거도 없음, 또는 새 트랙이 다른 기존 프로필로 해석됨)
            long long occlusion_refused = 0;
            long long occlusion_cut = 0;       // A: 보류 중 관측 단절 → ENDED. held = carried + expired + refused + cut
        };
        const SettleStats& settleStats() const { return settle_stats_; }

        // 가구 기준 위치 계측 (main 이 종료 시 요약 로그 — Jetson 비용 측정)
        struct PlaceStats {
            long long judged = 0;          // 주체×프레임 판정 호출 (가구가 1개 이상일 때)
            long long pairs = 0;           // 겹쳐서 실제로 본 (주체, 가구) 쌍
            long long on = 0, in_front = 0, behind = 0, screen = 0;
            double total_us = 0.0, max_us = 0.0;
        };
        const PlaceStats& placeStats() const { return place_stats_; }

        // 화면 속 주체 억제 계측 (Params::screen_suppress — 켰을 때만 main 이 종료 시 요약 로그)
        struct ScreenStats {
            long long entered = 0, left = 0;   // 트랙이 화면 속 상태로 들어감 / 풀림
            long long loiter_held = 0;         // 화면 속이라 미룬 Loitering STARTED (구간당 1 — 풀린 뒤 같은 구간에서 나갈 수 있음)
            long long transit_held = 0;        // 화면 속이라 미룬 Transit Settled (구간당 1, 위와 같음)
            long long exited_dropped = 0;      // 내지 않은 Transit ExitedFrame (마지막 관측이 화면 속)
            long long fall_on_screen = 0;      // 화면 속인 채 나간 Fall (Fall 은 면제 — 끔과 같이 나간다)
            long long reid_skipped = 0;        // 건너뛴 Re-ID 표본 기회 (재시도 간격마다 1)
        };
        const ScreenStats& screenStats() const { return screen_stats_; }

        const ObjectTracker& tracker() const { return tracker_; }
        const ReIdStats& reidStats() const { return reid_stats_; }
        // 그룹 NMS 로 지운 검출 누계 (측정 요약용)
        long long groupNmsDropped() const { return group_nms_dropped_; }
        bool reidEnabled() const { return reid_ != nullptr; }

    private:
        // ---- 공용 값 타입 ----

        // 위치: 2D(원본 px)는 항상, 3D(relative)는 depth 가 있을 때만.
        // Transit 혼합 규칙(§5-2)을 "a.p3 && b.p3" 한 줄로 표현하기 위한 단위.
        struct Loc {
            cv::Point2f px{};
            std::optional<spatial::Point3D> p3;
            float h = 0.0f;   // 기준 박스 높이 px (② Transit 2D 문턱). 0 = 모름 → 고정 반경
        };

        // 3D 평활용 표본 (유효 position 만).
        struct PosSample {
            std::uint64_t ts_ns;
            spatial::Point3D p;
        };

        // Fall 판정용 관측 표본 (관측된 프레임만 쌓임).
        struct FallSample {
            std::uint64_t ts_ns;
            float aspect;               // h / w
            float cy;                   // box centroid y (원본 px)
            bool has_position;
            spatial::Point3D position;
        };

        // ---- 정착 구간 (Loitering / Transit 공용 상태 기계의 한 구간) ----
        //
        // 3D 는 전부 "평활값" 시간축(비교값과 정합) → lag 는 판정을 일관되게
        // 늦출 뿐 틀리게 하지 않는다. raw 로 기준을 찍으면 뒤처진 평활값이 기준을
        // 뒤에서 통과하며 걷는 중 "정착" 오판이 난다(W9 시뮬레이션으로 확인).
        // median 은 캐시하지 않고 필요할 때 계산(표본 ≤ 32, 사용 시점 드묾).
        struct Segment {
            cv::Point2f anchor{};                 // 2D 기준점 (구간 시작 centroid)
            std::uint64_t since_ns = 0;           // 구간 시작 시각
            std::vector<spatial::Point3D> ref;    // 첫 K 개 평활값 → 판정 기준점(고정, creep 방지)
            std::deque<spatial::Point3D> samples; // 구간 내 평활값 → 구간 좌표(A/B)
            bool settled = false;                 // dwell ≥ settle_sec 도달
            // 정착했지만 Transit Settled 판정을 아직 못 함: 주체 자격(min_seen_sec)이 없어 미룬 것. 같은 구간에서 자격이
            // 생기면 그때 판정하고, 구간이 먼저 끝나면 버린다(출발점 A 는 이 구간으로 바뀐다).
            bool transit_open = false;
            bool loiter_fired = false;            // 구간당 1회 (Started 발생 = episode 열림)
            std::uint64_t episode_seq = 0;        // loiter_fired 시 부여 → Ended 가 같은 값
            // F2: episode 가 처음 열린 구간의 2D 기준점. 이어 붙인 구간도 물려받는다 → "원래 자리" 판정은 항상
            // 최초 자리와 비교 (조금씩 옮겨 가며 이어 붙여 화면을 가로지르는 연쇄 merge 방지)
            cv::Point2f episode_anchor{};
            std::uint64_t last_inside_ns = 0;     // 마지막 반경 내 관측 (Ended 의 총 체류 끝)
            cv::Rect last_inside_box{};           // 그 관측의 박스 (F2 의 보류 Ended 가 쓴다)
            // 정착 구간에서 반경 밖으로 처음 나간 시각. 반경 안으로 돌아오면 해제.
            // 비어 있음 = 반경 안. loiter_leave_sec 이상 지속되면 구간 종료.
            std::optional<std::uint64_t> outside_since_ns;
            // 먼 2D 조건(move_2d_far_k)이 연속으로 성립한 관측 수. 정착 구간은 2 이상이어야 그 조건으로 끝난다.
            int far2d_run = 0;
            PlaceTally place_tally;               // 반경 내 관측마다 가구 관계 누계 → Ended 의 체류 구간 다수결
            std::deque<float> heights;            // 반경 내 관측 박스 높이(최근 우선, 상한 있음) → ② 기준 높이
            // 화면 속 주체라 STARTED / Transit Settled 를 미뤘음 (계측을 구간당 한 번만 — Params::screen_suppress)
            bool screen_loiter_held = false;
            bool screen_transit_held = false;

            static Segment begin(const cv::Point2f& c, std::uint64_t ts_ns);
            void add(const std::optional<spatial::Point3D>& s3);
            void addHeight(int h);
            float hRef() const;                             // heights 의 median (없으면 0)
            std::optional<spatial::Point3D> ref3d() const;  // 반경 판정 기준점
            std::optional<spatial::Point3D> pos3d() const;  // 구간 좌표(보고용)
            Loc loc() const { return Loc{anchor, pos3d(), hRef()}; }
        };

        // ---- 이벤트별 상태 (helper 가 자기 상태만 보도록 타입으로 분리) ----

        // F2: 떠남이 확정됐지만 아직 내보내지 않은 Ended (loiter_merge 동안 재정착을 기다림).
        struct PendingEnd {
            Event ended;                  // 완성된 Ended (시각·박스·장면·정체성 = 마지막 반경 내 관측)
            cv::Point2f anchor{};         // 그 episode 의 최초 2D 기준점(episode_anchor) — 재정착 "같은 자리" 판정
            std::uint64_t episode_seq = 0;
            std::uint64_t since_ns = 0;   // episode 시작 (이어 붙이면 새 구간이 물려받는다)
            std::uint64_t opened_ns = 0;  // 떠남 확정 시각 (보류 시간 기준)
            PlaceTally place_tally;       // 이어 붙이면 새 구간이 물려받는다
            float h_ref = 0.0f;           // 떠난 구간의 기준 박스 높이 (② 같은 자리 2R 판정)
        };

        struct SettleState {                      // Loitering / Transit
            int class_id = -1;                    // 마지막 관측 클래스(소멸 시 판정용)
            std::deque<PosSample> pos_hist;       // 3D 평활 window
            std::optional<Segment> seg;           // 현재 구간 (없음 = 아직 미관측)
            bool first_segment = true;            // 입장 구간(정착 없이 떠나도 A 후보)
            std::optional<Loc> origin;            // Transit 출발점 A
            // A 가 된 구간의 마지막 반경 내 관측 시각 = 출발(Transit 시각의 기준). origin 과 함께 쓰고 함께 지운다. 0 = 모름
            std::uint64_t origin_left_ns = 0;
            // 마지막 관측 (ExitedFrame 의 B; 3D 는 raw — 이동 중이라 평활 lag 회피)
            cv::Rect last_box{};
            std::uint64_t last_seen_ns = 0;
            std::optional<spatial::Point3D> last3d;
            // 마지막 관측 시 정체성 (ExitedFrame 이벤트는 트랙 소멸 후라 여기서 꺼낸다)
            std::string profile_id;
            bool profile_known = false;
            // 마지막 관측 프레임의 장면(자기 포함, 정렬됨). 소멸 후 판정 이벤트의 present 원천.
            // 프레임당 1개를 트랙들이 공유 → 복사 없이 O(트랙 수) 포인터 대입.
            std::shared_ptr<const std::vector<SceneObject>> last_scene;
            // 마지막 "반경 내" 관측의 장면·정체성 — F2 의 보류 Ended 가 그 시점 값을 싣는다
            std::shared_ptr<const std::vector<SceneObject>> inside_scene;
            int inside_class_id = -1;
            std::string inside_profile_id;
            bool inside_profile_known = false;
            std::optional<PendingEnd> pending;    // F2 보류 Ended (트랙당 최대 1개)
            // A: 마지막 관측 프레임에서 이 트랙의 박스를 덮은 다른 사람 트랙들(관측된 것만). 열린 episode 가 있을 때만 채운다.
            struct Cover {
                int by = -1;              // 덮은 트랙
                float fraction = 0.0f;    // 겹친 넓이 / 내 박스 넓이
                bool qualified = false;   // 그 프레임에 자격(min_seen_sec)이 있었는가 — 소멸 판정 때 다시 본다
            };
            std::vector<Cover> last_cover;
            // 주체 자격(Params::min_seen_sec). 관측 프레임마다 갱신, 한번 true 면 유지(트랙 소멸 뒤 판정에도 쓴다).
            bool qualified = false;
            // 화면 속 주체 (Params::screen_suppress). 켰을 때만 관측 프레임마다 갱신한다 — 끄면 늘 기본값(on = false).
            // 근거는 관측 시간(Track::seen_ns 의 증분)으로 센다 — Params::screen_suppress 주석.
            struct Screen {
                bool on = false;                          // 화면 속 주체로 정해짐 → 이벤트 억제
                std::uint64_t last_seen_ns = 0;           // 직전 관측 때의 Track::seen_ns (이번 관측의 관측 간격 = 차)
                int run_frames = 0;                       // 들어감: 연속으로 관측된 화면 판정 프레임 수
                std::uint64_t run_obs_ns = 0;             // 들어감: 그 연속 구간의 관측 시간 (첫 판정 → 지금)
                // 풀림: 화면 속이 된 뒤 최근 관측 (관측 간격, 화면 판정) — 관측 시간 2 × release 까지
                std::deque<std::pair<std::uint64_t, bool>> window;
                std::uint64_t win_ns = 0, win_screen_ns = 0;   // 창의 관측 시간 / 그중 화면 판정
                std::uint64_t on_since_ns = 0;            // on 이 된 시각 (로그)
            };
            Screen screen;

            Loc lastLoc() const;
        };

        // A: 가려진 채 소멸한 트랙의 보류 Ended. 트랙 상태가 지워진 뒤에도 남아 새 트랙의 정착을 기다린다.
        struct OccludedHold {
            PendingEnd pend;              // F2 보류와 같은 내용. opened_ns = 보류 시간의 기준
            int track_id = -1;            // 소멸한 트랙
            std::uint64_t last_seen_ns = 0;   // 그 트랙의 마지막 관측 — 이 뒤에 생긴 트랙만 이어받는다
            float cover = 0.0f;           // 마지막 관측 박스가 덮인 비율 (가장 많이 덮은 트랙의 값 — 로그용)
            int cover_by = -1;            // 가장 많이 덮은 트랙 (로그용)
            // 가린 트랙들(자격 있음 + 덮임 ≥ occlusion_cover_min 인 것 전부, 덮임 큰 순)의 행방. 트랙이 살아 있는 동안 매 프레임
            // 갱신하고(trackOccluders), 소멸하면 그때 값으로 굳는다. 새 트랙이 소거로 이어받으려면 모두 설명돼야 한다.
            struct Occluder {
                int track_id = -1;
                std::uint64_t last_seen_ns = 0;   // 마지막 관측 (처음 값 = 가려진 트랙의 마지막 관측 프레임 — 그때 보였다)
                bool gone = false;                // 트랙 소멸
                bool exited = false;              // 소멸이 좌·우 변 이탈(Transit ExitedFrame 이 나가는 소멸)
                std::string profile_id;           // 그 트랙의 정체성(살아 있는 동안의 마지막 값, 미해석이면 빈 값)
            };
            std::vector<Occluder> occluders;
        };

        struct FallState {
            std::deque<FallSample> hist;          // window 내 관측 이력
            bool fired = false;                   // 일어설 때까지(aspect 회복) 재발생 금지
            std::uint64_t fired_ns = 0;           // 그 Fall 의 판정 프레임 시각 (fired 일 때만 의미 — Transit 억제 기준)
            // 전이가 너무 빨라 거절한 직립 표본의 시각(통계·로그를 표본당 한 번만) 과 마지막 거절 로그 시각(트랙당 1 s 에 한 줄).
            std::uint64_t rejected_upright_ns = 0;
            std::uint64_t reject_logged_ns = 0;
            bool reject_logged = false;
        };

        // 트랙별 이벤트 상태. tracker 의 트랙 생애와 동기화(소멸 시 제거).
        // (graph::TrackState 는 Re-ID 상태 enum 이라 이름 분리)
        struct EventState {
            SettleState settle;
            FallState fall;
            PlaceHistory place;                   // 최근 가구 관계 판정 (시점별 1 s 다수결)
        };

        // checkSettle 결과: 같은 프레임에 두 후보가 날 수 있어 둘 다 반환
        // → 우선순위 선택은 checkAnomalies(arbitration) 한 곳에서.
        // loiter_end 는 arbitration 대상이 아니다(경쟁 경보가 아니라 열린 episode 를
        // 닫는 것 — 같은 프레임 Fall 에 밀려 버려지면 서버에서 episode 가 영영 안 닫힌다).
        struct SettleResult {
            std::optional<Event> transit;
            std::optional<Event> loitering;
            std::optional<Event> loiter_end;      // 이번 프레임에 닫힌 Ended (F2 끔) — 정체성·장면은 이번 프레임 값
            std::optional<Event> flushed_end;     // F2 보류가 닫혀 내보낼 Ended — 이미 완성(정체성·장면 손대지 않음)
            bool pending_opened = false;          // F2 보류를 새로 열었음 → 호출자가 정체성·장면을 채운다
        };

        void resolveIdentities(const cv::Mat& frame, std::uint64_t ts_ns, std::vector<Event>& out);
        // 대기 중 UnknownDetected: 채점·good/상한/소멸 확인 → 보낼 것을 out 에 (같은 프레임 이벤트보다 앞)
        void updatePendingUnknowns(const cv::Mat& frame, std::uint64_t ts_ns, std::vector<Event>& out);
        std::optional<float> faceScore(const cv::Mat& frame, const cv::Rect& box);
        void resolveProfile(int track_id, const cv::Mat& frame, std::uint64_t ts_ns,
                            std::vector<Event>& out);
        bool atBorder(const cv::Rect& b) const;
        // ExitedFrame 판정용 경계: exit_edges_lr_ 이면 좌·우 변만, 아니면 atBorder(네 변).
        bool atExitEdge(const cv::Rect& b) const;
        // 겹침 게이트: t 박스 중 다른 대상 트랙과 겹친 최대 비율(IoA)과 그 트랙 id (없으면 {0, -1}).
        // hits < scene_min_hits 인 트랙(1~2 프레임 오검출 깜빡임)은 세지 않는다 — 장면(present)과 같은 기준.
        std::pair<float, int> maxOverlap(const Track& t) const;
        void checkAnomalies(std::uint64_t ts_ns, std::vector<Event>& out);
        std::optional<spatial::Point3D> smoothPosition(const Track& trk,
                                                       std::deque<PosSample>& hist,
                                                       std::uint64_t ts_ns) const;
        // non-const: 너무 빠른 전이로 거절한 수(settle_stats_.fall_too_fast)를 센다.
        void logFallRejected(const Track& trk, FallState& fs, const FallSample& upright, std::uint64_t ts_ns,
                             std::uint64_t gate_ns, float aspect, float descent);
        std::optional<Event> checkFall(const Track& trk, FallState& fs,
                                       std::uint64_t ts_ns);
        // non-const: Started 에 episode_seq 를 부여(next_episode_seq_ 증가).
        SettleResult checkSettle(const Track& trk, SettleState& ss, std::uint64_t ts_ns,
                                 const std::optional<spatial::Point3D>& s3);
        // F2: 새 구간이 정착(또는 Started 직전)했을 때 보류 Ended 를 정리. 같은 자리면 episode 를 이어
        // 받고 true, 다른 자리면 보류 Ended 를 r.flushed_end 로 내보내고 false. 보류가 없으면 false.
        bool resolvePending(SettleState& ss, Segment& seg, SettleResult& r);
        // 보류된 episode 를 새 구간이 이어 간다 (F2 재정착 · A 이어받기 공용): seq · 시작 · 최초 자리 · 가구 누계를 물려받는다.
        static void continueEpisode(Segment& seg, const PendingEnd& p);
        // ---- A: 가림으로 끊긴 episode 이어받기 (Params::occlusion_cover_min) ----
        // 이번 프레임에 관측된 trk 의 박스를 덮은 다른 사람 트랙들 → ss.last_cover
        void recordCover(const Track& trk, SettleState& ss) const;
        // 소멸한 트랙의 마지막 관측 박스를 occlusion_cover_min 이상 덮은 자격 있는 사람 트랙들, 덮임 큰 순(같으면 id 순).
        std::vector<SettleState::Cover> lastCovers(const SettleState& ss) const;
        // 이 트랙의 소멸이 Transit ExitedFrame 을 내는가(좌·우 변 이탈, Fall 직후 억제 제외). 계측은 건드리지 않는다.
        bool lossExitsFrame(int track_id, const EventState& st) const;
        // 보류마다 가린 트랙들의 행방(마지막 관측·소멸·변 이탈·정체성)을 이번 프레임 값으로 갱신 (트랙별 판정보다 먼저).
        void trackOccluders(std::uint64_t ts_ns);
        // 새 트랙 trk 가 보류 h 를 이어받는가: Carry = 지금 이어받음, Wait = 아직 근거 없음, Refuse = 이어받지 않음.
        enum class OcclusionVerdict { Carry, Wait, Refuse };
        OcclusionVerdict occlusionVerdict(const OccludedHold& h, const Track& trk, const char*& why) const;
        // 이번 프레임에 소멸한 트랙 중 가려진 채 사라진 것의 ENDED 를 보류로 옮긴다(트랙별 판정보다 먼저 —
        // 같은 프레임에 새 트랙이 이어받거나 자기 STARTED 를 내기 전에).
        void holdOccludedLosses(std::uint64_t ts_ns);
        // 정착한(아직 episode 없는) 새 트랙 구간이 보류된 episode 의 자리면 판정한다(Params::occlusion_cover_min 주석):
        // 이어받으면 true. final = 이 프레임에 이 트랙의 STARTED 가 판정된다 → 아직 근거가 없는 보류는 이어받지 않기로 한다.
        // 이어받지 않기로 한 보류의 ENDED 는 occlusion_closed_ 에 쌓인다(호출자가 이 트랙의 이벤트보다 먼저 낸다).
        bool adoptOccluded(const Track& trk, Segment& seg, std::uint64_t ts_ns, bool final);
        // 트랙 소멸로 닫는 Ended (시각·박스·정체성·클래스·장면 = 마지막 반경 내 관측). 열린 episode 가 없으면 nullopt.
        std::optional<Event> makeLossEnded(int track_id, const SettleState& ss) const;
        std::optional<Event> checkExit(int track_id, const SettleState& ss) const;
        // 열린 episode(loiter_fired) 를 닫는 Ended 이벤트. 열려 있지 않으면 nullopt.
        std::optional<Event> makeLoiterEnd(int track_id, int class_id, const cv::Rect& box,
                                           const Segment& seg, std::uint64_t ts_ns) const;
        std::optional<TransitData> makeTransit(const Loc& a, const Loc& b,
                                               TransitEnd end) const;
        bool isSettleClass(int class_id) const;
        // 잠깐 보인 트랙이 아닌가(Params::min_seen_sec): 관측 누적 ≥ 값 또는 정체성 해석됨. 끔(0)이면 항상 true.
        bool qualifiedTrack(const Track& t) const;

        // 내보내는 정체성 — 주체(Event.profile_*)와 동반(SceneObject.profile_*)이 같은 규칙을 쓴다
        // (proto: 두 필드는 같은 의미). 그 프레임에 Re-ID 대상 클래스로 관측됐을 때만 실린다.
        // Track.class_id 는 최근 관측값이라 YOLO 가 사람을 개로 흔들면 사람 프로필이 개 박스에 붙는다.
        // Track 의 정체성 자체는 지우지 않는다 → 사람으로 돌아오면 다시 실린다. 내부 판단(상호 배제)은 Track 값.
        struct ExportedIdentity {
            std::string profile_id;
            bool known = false;
        };
        ExportedIdentity exportedIdentity(const Track& t) const;

        // 이번 프레임 장면: 관측된(missed=0) event_classes 트랙 중 hits ≥ scene_min_hits 이고 자격(min_seen_sec) 있는 것, 정렬.
        // 상한·주체 제외는 이벤트별로 companions() 에서 (주체가 장면 안에 있으면 상한 1칸을 먹지 않게).
        using ScenePtr = std::shared_ptr<const std::vector<SceneObject>>;
        ScenePtr snapshotScene() const;
        // scene 에서 exclude_track_id 를 빼고 scene_max_objects 까지. scene 이 null 이면 빈 벡터.
        std::vector<SceneObject> companions(const ScenePtr& scene, int exclude_track_id) const;
        // 늦게 내는 Loitering ENDED(트랙 소멸·F2 보류)의 동반은 지난 장면(마지막 반경 내 관측)의 스냅샷이다. 내보낼 때 그 동반의
        // 정체성만 같은 track_id 의 지금 값으로 채운다: 스냅샷 때 미해석이던 동반이 그 직후 Re-ID 해석되어도 익명으로 나가던 것
        // (재생 실측: 스냅샷 0.4 s 뒤 등록 프로필로 해석된 동반이 2 s 뒤 ENDED 에 빈 값). 같은 트랙 = 같은 사람이라 늦게 안
        // 이름을 붙여도 틀리지 않는다. 박스·클래스·목록(누가 실리는가)·순서는 스냅샷 그대로.
        // 그대로 두는 경우: 트랙이 이미 소멸, 지금도 미해석, 스냅샷 또는 지금의 클래스가 Re-ID 비대상.
        // 지금 값이 주체(ended.profile_id)와 같은 프로필인 동반도 그대로 둔다: 주체 트랙이 사라진 뒤 그 프로필이 비어, 같은
        // 장면에 있던 다른 트랙이 그 이름으로 해석될 수 있다 — 스냅샷 프레임에 주체와 함께 보였으니 같은 사람일 수 없다.
        // 주체의 정체성은 건드리지 않는다(마지막 반경 내 관측 시점 값 — inside_profile_id).
        void refreshCompanionIdentity(Event& ended) const;

        ObjectTracker tracker_;
        int frame_width_;
        int frame_height_;
        // settle / loitering / transit
        float loiter_radius_px_;
        std::uint64_t loiter_dwell_ns_;
        std::uint64_t settle_ns_;
        std::uint64_t loiter_leave_ns_;
        std::uint64_t loiter_merge_ns_;
        float occlusion_cover_min_;   // A (0 = 끔)
        bool move_require_2d_;
        float move_2d_far_k_;
        float radius_box_k_;     // ② (0 = 끔)
        float radius_max_px_;    // ② R 상한 px
        bool radius_box_f1_only_;   // ② 정지 판정에만 적용 (F2·Transit 은 고정 반경)
        // ② 2D 반경 R(h) — F1·2D 폴백·F2(×2)·Transit 2D 문턱의 단일 출처. 끔이면 loiter_radius_px_.
        float radiusPx(float h) const;
        // F2·Transit 이 쓰는 반경: f1_only 면 고정 반경, 아니면 radiusPx
        float sharedRadiusPx(float h) const;
        // Transit 2D 문턱(프레임 폭 비율): max(transit_dist_ratio, 2R(max(a.h, b.h))/W). ExitedFrame 은 transit_dist_ratio.
        float transitRatio2d(const Loc& a, const Loc& b, TransitEnd end) const;
        mutable SettleStats settle_stats_;   // makeTransit(const) 도 센다
        // 가구 기준 위치
        PlaceCache place_cache_;
        PlaceStats place_stats_;
        const IDepthQuery* depth_query_ = nullptr;   // update() 동안만 유효
        std::uint64_t place_majority_ns_;
        // 이번 프레임 주체 1개의 관계 판정 (debug 로그 포함)
        // abstain_on: 깊이가 없어 ON 을 정하지 못한 가구 key (착석 완충 자리) — 다수결에서 기권
        // on_screen: 억제용 화면 속 판정(Params::screen_suppress — tv 안 screen_contained 이상 + screen_area_ratio)이
        // 하나라도 있었으면 true 로 (nullptr = 보지 않음 — 화면 억제 끔). place 의 relation 은 바꾸지 않는다.
        std::vector<PlaceVote> judgeSubject(const Track& trk, std::uint64_t ts_ns, std::vector<int>* abstain_on,
                                            bool* on_screen = nullptr);
        std::vector<PlaceObject> placesAt(const PlaceHistory& h, std::uint64_t ts_ns, bool include_now) const;
        std::vector<PlaceObject> placesOf(const PlaceTally& t) const;
        std::uint64_t next_episode_seq_ = 1;
        float loiter_radius_rel_;
        float transit_dist_rel_;
        float transit_dist_ratio_;
        std::uint64_t smooth_window_ns_;
        int smooth_min_samples_;
        int exit_margin_px_;
        bool exit_edges_lr_;
        std::set<int> event_classes_;
        // fall
        std::set<int> fall_classes_;
        float fall_aspect_standing_;
        float fall_aspect_fallen_;
        std::uint64_t fall_window_ns_;
        std::uint64_t fall_transit_suppress_ns_;   // 0 = 끔
        std::uint64_t fall_transition_min_ns_;     // 0 = 끔
        // 이 트랙이 at_ns 에 "넘어진 직후"인가: 아직 일어서지 않았고(fired) Fall 판정 뒤 억제 시간 안.
        bool fallSuppressesTransit(const FallState& fs, std::uint64_t at_ns) const;
        std::uint64_t lead_loiter_ns_, lead_fall_ns_, lead_transit_depart_ns_, transit_back_max_ns_;
        // Transit 발생 시각: 출발(left_ns) − lead_transit_depart, [판정 − transit_back_max, 판정] 으로 자른다.
        // left_ns 가 0(모름)이거나 판정보다 늦으면 판정 − lead.
        std::uint64_t transitTimeNs(std::uint64_t left_ns, std::uint64_t judged_ns) const;
        static std::uint64_t backFrom(std::uint64_t ts_ns, std::uint64_t back_ns) { return ts_ns > back_ns ? ts_ns - back_ns : 0; }
        float fall_descent_min_;
        float fall_z_consistency_;
        // scene (present)
        int scene_max_objects_;
        int scene_min_hits_;
        std::uint64_t min_seen_ns_;   // 0 = 끔
        // 화면 속 주체 억제 (Params::screen_suppress). 꺼져 있으면 아래 상태는 갱신도 참조도 하지 않는다.
        bool screen_suppress_;
        std::uint64_t screen_enter_ns_;
        std::uint64_t screen_release_ns_;
        float screen_area_ratio_;
        ScreenStats screen_stats_;
        // 이번 관측의 화면 판정으로 트랙의 화면 속 상태를 갱신 (켰을 때만 호출)
        void updateScreen(const Track& trk, SettleState::Screen& sc, bool screen_now, std::uint64_t ts_ns);
        // 이 트랙이 지금 화면 속 주체라 이벤트를 억제하는가 (끄면 항상 false)
        bool screenHeld(const SettleState& ss) const { return screen_suppress_ && ss.screen.on; }
        bool screenHeld(int track_id) const;
        // group NMS
        std::set<int> group_nms_classes_;
        float group_nms_iou_;
        long long group_nms_dropped_ = 0;
        // group_nms_classes_ 안의 IoU 중복을 confidence 순으로 지운다 (dets in-place 축소)
        void mergeGroupDuplicates(std::vector<inference::Detection>& dets);

        std::unordered_map<int, EventState> state_;
        std::vector<OccludedHold> occluded_;   // A: 소멸한 트랙의 보류 Ended (보통 0~1개)
        std::vector<Event> occlusion_closed_;  // A: 이어받지 않기로 해 닫은 보류의 Ended — checkAnomalies 가 곧바로 비운다
        // 트랙을 위해 새로 만든 unknown 프로필(track_id → id). A 의 Re-ID 증거 판정에서 "기존 프로필로 해석됨"과 구분한다.
        // 서버 병합(remap)으로 트랙의 id 가 바뀌면 값이 달라져 기존 프로필로 본다. 트랙이 사라지면 지운다.
        std::map<int, std::string> fresh_unknown_;

        // re-id
        IReIdExtractor* reid_ = nullptr;   // 비소유. 예외 발생 시 nullptr 로 끈다
        IProfileGallery* gallery_ = nullptr;  // 비소유
        ReIdPolicy reid_policy_;
        std::uint64_t reid_interval_ns_ = 0;
        std::uint64_t reid_min_track_ns_ = 0;   // min_track_sec (음수 = 0)
        ReIdStats reid_stats_;

        // 얼굴 사진 대기 (F)
        struct PendingUnknown {
            Event event;                 // 해석 순간 만든 UnknownDetected (시각·profile 그대로)
            std::string current_id;      // 이 사람의 지금 프로필 id(동기화 remap 을 따라감 — forget·트랙 이음 비교용)
            float best = -1.0f;          // 최고 얼굴 점수 (-1 = 얼굴 없음 → 해석 순간 몸 crop)
            cv::Mat best_frame;          // 최고 사진 프레임 원본 (스냅샷·box 와 같은 프레임)
            std::uint64_t started_ns = 0;
            std::uint64_t best_ns = 0;   // 최고 사진 프레임 시각 (= 해석 순간으로 시작)
            long long frames = 0;        // every_n 계산
        };
        IFaceScorer* face_ = nullptr;    // 비소유. 예외 시 nullptr
        FacePhotoPolicy face_policy_;
        FaceStats face_stats_;
        std::map<int, PendingUnknown> pending_unknown_;   // track_id → 대기 (map: 순서 결정적)
        long long face_frame_ = 0;                        // 채점 위상 분산(트랙마다 다른 프레임에)
        Event releasePending(PendingUnknown&& p, long long FaceStats::*reason);
    };
}