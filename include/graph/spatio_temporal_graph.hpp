#pragma once

#include "graph/object_tracker.hpp"
#include "inference/detection.hpp"

#include <opencv2/core/types.hpp>

#include <cstdint>
#include <set>
#include <unordered_map>
#include <vector>
#include <variant>

namespace edge::graph {

    enum class EventType {
        Loitering,      // 한 트랙이 일정 구역에 dwell 임계 이상 머묾
        Fall,           // 서 있던 트랙이 금격히 넘어짐
        Transit         // 트랙 초기 위치 A -> B 로 유의미한 이동 (정착 / 프레임 이탈)
    };

    struct LoiteringData {
        float dwell_sec = 0.0f;     // 머문 시간
        cv::Point3f anchor{};       // 정착 기준 centroid (원본 좌표)
        bool metric_3d = false;     // anchor가 3D relative(m) 인지
                                    // (false=2D image px, z 미사용 - 현재 구현)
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
        cv::Point3f from{};         // A: 트랙 초기 위치
        cv::Point3f to{};           // B: 정착점 / 마지막 관측 지점
        bool metric_3d = false;     // from/to 각 3D metric 인지 (false = 2D)
        TransitEnd end = TransitEnd::Settled;
    };

    struct Event {
        EventType type = EventType::Loitering;
        int track_id = -1;
        int class_id = -1;
        cv::Rect box;                  // 발생 시점 박스(원본 좌표, 클립/시각화용)
        std::uint64_t timestamp_ns = 0;
        std::variant<LoiteringData, FallData, TransitData> payload;

        // type/payload 동기화를 위해 팩토리 사용 권장. Event 는 aggregate 유지
        // (static 멤버함수는 aggregate 성질 안 깸) → 큐의 기본생성/이동 요건 충족.
        static Event loitering(int track_id, int class_id, cv::Rect box,
                               std::uint64_t ts_ns, LoiteringData d);
        static Event fall(int track_id, int class_id, cv::Rect box,
                          std::uint64_t ts_ns, FallData d);
        static Event transit(int track_id, int class_id, cv::Rect box,
                             std::uint64_t ts_ns, TransitData d);
    };

    // payload 를 스위치해 RAG 시맨틱 태그 생성(설계문서 Thread3 텍스트 태그).
    // 서버는 이 문자열을 임베딩(Pinecone), oneof 구조 필드는 정형검색(Postgres).
    // 화면 밖 이탈(Transit ExitedFrame)은 문장으로 구분된다.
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
     * loitering 상태(anchor/타이머)는 Track 이 아니라 이 클래스가 소유한다(SRP):
     * ObjectTracker 는 association(기하/연속성)만, 이벤트 상태는 그래프가.
     *
     * 스레드: thread-safe 아님. orchestrator 단일 스레드에서만 호출.
     */
    class SpatioTemporalGraph {
    public:
        struct Params {
            ObjectTracker::Params tracker{};
            // anchor 유지 반경 = 프레임 폭 × 비율. 해상도 독립을 위해 픽셀 절대값
            // 대신 비율로 둔다(720p 에서 0.05 ≈ 64px).
            float loiter_radius_ratio = 0.05f;
            // 이 시간 이상 anchor 반경 내 정착 시 loitering 1회 발생.
            float loiter_dwell_sec = 3.0f;

            std::set<int> event_classes{0, 15, 16};
            // loitering 판정 대상 COCO class id 화이트리스트.
            // 비면(empty) = 전체 허용(필터 off). 기본 person(0)/cat(15)/dog(16).
            // 정적 가구(소파57/화분58/책73/꽃병75/식탁60)는 상시 오발생 → 제외.
        };

        SpatioTemporalGraph(int frame_width, Params params);

        /**
         * 한 프레임 처리: detection 에 trackId 부여(in-place) + 이벤트 판별.
         * @param dets   join 끝난 원본 좌표 detection (position 은 채워졌을 수도).
         * @param ts_ns  프레임 캡처 시각.
         * @return 이번 프레임에 발생한 이벤트(없으면 빈 벡터).
         */
        std::vector<Event> update(std::vector<inference::Detection>& dets,
                                  std::uint64_t ts_ns);

        const ObjectTracker& tracker() const { return tracker_; }

    private:
        void checkAnomalies(std::uint64_t ts_ns, std::vector<Event>& out);

        ObjectTracker tracker_;
        float loiter_radius_px_;
        std::uint64_t loiter_dwell_ns_;
        std::set<int> event_classes;

        // 트랙별 정착(loitering) 상태. tracker 의 트랙 생애와 동기화(소멸 시 제거).
        struct LoiterState {
            cv::Point2f anchor;       // 정착 기준 centroid
            std::uint64_t since_ns;   // 현재 정착 구간 시작 시각
            bool fired;               // 이번 정착 구간 이벤트 발생 여부(중복 방지)
        };
        std::unordered_map<int, LoiterState> loiter_;
    };
}