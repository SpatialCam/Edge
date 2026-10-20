#include "spatial/depth_sampler.hpp"

#include <algorithm>
#include <vector>

namespace edge::spatial {
    float sampleBoxDepth(const cv::Mat& depth_map,
                         const cv::Rect& box_orig,
                         float depth_scale,
                         int depth_pad_x,
                         int depth_pad_y,
                         const BoxDepthParams& params) {
        if (depth_map.empty()) return -1.0f;

        const int W = depth_map.cols; // 518
        const int H = depth_map.rows; // 518

        const float ratio = std::clamp(params.inner_ratio, 0.0f, 1.0f);
        const float pct   = std::clamp(params.percentile,  0.0f, 1.0f);
        const int   cap   = std::max(1, params.max_samples);

        // 박스 중앙 inner 영역(원본 좌표). 중심 기준 ratio 배로 축소.
        const float cx = box_orig.x + box_orig.width  * 0.5f;
        const float cy = box_orig.y + box_orig.height * 0.5f;
        const float hw = box_orig.width  * ratio * 0.5f;
        const float hh = box_orig.height * ratio * 0.5f;

        // 원본 → 518 letterbox 정변환. 반열림 [x0,x1) × [y0,y1).
        int x0 = static_cast<int>(std::floor((cx - hw) * depth_scale + depth_pad_x));
        int x1 = static_cast<int>(std::floor((cx + hw) * depth_scale + depth_pad_x));
        int y0 = static_cast<int>(std::floor((cy - hh) * depth_scale + depth_pad_y));
        int y1 = static_cast<int>(std::floor((cy + hh) * depth_scale + depth_pad_y));
        // 최소 1px 보장(작은 박스 / ratio=0 → 중심 1점).
        if (x1 <= x0) x1 = x0 + 1;
        if (y1 <= y0) y1 = y0 + 1;

        // 맵 경계 클램프
        x0 = std::max(x0, 0); y0 = std::max(y0, 0);
        x1 = std::min(x1, W); y1 = std::min(y1, H);
        if (x0 >= x1 || y0 >= y1) return -1.0f;

        // 큰 박스는 stride 로 성기게: 표본 수 ≈ area / stride² ≤ cap
        const long area = static_cast<long>(x1 - x0) * (y1 - y0);
        const int stride = std::max(1, static_cast<int>(
            std::ceil(std::sqrt(static_cast<double>(area) / cap))));

        std::vector<float> vals;
        vals.reserve(static_cast<std::size_t>(std::min<long>(area, cap)));
        for (int yy = y0; yy < y1; yy += stride) {
            for (int xx = x0; xx < x1; xx += stride) {
                const float d = depth_map.at<float>(yy, xx);
                if (d > 0.0f) vals.push_back(d); // 0 이하 = letterbox 띠/무효
            }
        }
        if (vals.empty()) return -1.0f;

        // percentile (inverse depth 상위 = 앞쪽). nth_element O(n).
        const std::size_t k = static_cast<std::size_t>(
            pct * static_cast<float>(vals.size() - 1));
        std::nth_element(vals.begin(), vals.begin() + k, vals.end());
        return vals[k];
    }
}