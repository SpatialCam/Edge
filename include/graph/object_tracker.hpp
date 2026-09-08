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

    private:
        Params params_{};
        std::unordered_map<int, Track> tracks_;
        int next_id_ = 0;
    };
}