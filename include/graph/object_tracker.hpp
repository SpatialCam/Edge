#pragma once

#include "graph/track.hpp"
#include "inference/detection.hpp"

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace edge::graph {

    class ObjectTracker {
    public:
        struct Params {
            float iou_thresh = 0.3f;  // 이 값 미만 IoU 는 매칭 불가
            int max_missed = 30;      // 연속 미매칭 이 횟수 초과 시 트랙 제거
        };

        ObjectTracker() = default;
        explicit ObjectTracker(Params params);

        // dets 각 원소의 track_id 를 in-place 로 채운다.
        void update(std::vector<inference::Detection>& dets, std::uint64_t ts_ns);

        // 현재 활성 트랙 조회(읽기 전용). 이벤트 판별에서 사용.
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

        // 모든 트랙 제거 (입력 끊김 등 관측 단절). IoU 매칭은 시간 연속성을 전제하므로 단절 뒤
        // 첫 프레임을 옛 트랙에 붙이지 않는다. next_id_ 는 유지 → 한 프로세스 안에서 track_id 재사용 없음.
        void clear() { tracks_.clear(); }
    private:
        Params params_{};
        std::unordered_map<int, Track> tracks_;
        int next_id_ = 0;
    };
}