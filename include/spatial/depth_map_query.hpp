#pragma once

#include "graph/i_depth_query.hpp"
#include "spatial/depth_sampler.hpp"

#include <opencv2/core.hpp>

namespace edge::spatial {

    /**
     * graph::IDepthQuery 구현 — 이번 프레임 depth 결과(518 letterbox inverse depth)에 대한 질의.
     * orchestrator 가 depth 와 짝지어진 프레임마다 스택에 만들어 graph.update() 에 넘긴다(맵은 참조만, 복사 없음).
     * 수명: update() 호출 동안만.
     */
    class DepthMapQuery final : public graph::IDepthQuery {
    public:
        DepthMapQuery(const cv::Mat& depth_map, float depth_scale, int pad_x, int pad_y, BoxDepthParams params = {});

        std::optional<float> boxInvDepth(const cv::Rect& box) const override;
        std::optional<float> regionInvDepth(const cv::Rect& include, const cv::Rect& exclude) const override;

    private:
        const cv::Mat& map_;
        float scale_;
        int pad_x_, pad_y_;
        BoxDepthParams params_;
    };

}
