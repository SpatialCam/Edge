#pragma once

#include "graph/i_depth_query.hpp"
#include "spatial/depth_sampler.hpp"

#include <opencv2/core.hpp>

namespace edge::spatial {

    /**
     * graph::IDepthQuery 구현 — 이번 프레임 depth 결과(518 letterbox inverse depth)에 대한 질의.
     * orchestrator 가 depth 와 짝지어진 프레임마다 스택에 만들어 graph.update() 에 넘긴다.
     * 맵은 cv::Mat 값으로 보유(참조 카운트 공유 — 픽셀 복사 없음) → 원본 변수의 수명과 무관.
     */
    class DepthMapQuery final : public graph::IDepthQuery {
    public:
        DepthMapQuery(const cv::Mat& depth_map, float depth_scale, int pad_x, int pad_y, BoxDepthParams params = {});

        std::optional<float> boxInvDepth(const cv::Rect& box) const override;
        std::optional<float> regionInvDepth(const cv::Rect& include, const cv::Rect& exclude) const override;

    private:
        cv::Mat map_;
        float scale_;
        int pad_x_, pad_y_;
        BoxDepthParams params_;
    };

}
