#include "spatial/depth_sampler.hpp"

#include <algorithm>
#include <vector>

namespace edge::spatial {
    float sampleBoxDepth(const cv::Mat& depth_map,
                         const cv::Rect& box_orig,
                         float depth_scale,
                         int depth_pad_x,
                         int depth_pad_y,
                         int patch) {
        if (depth_map.empty()) return -1.0f;

        const int W = depth_map.cols; // 518
        const int H = depth_map.rows; // 518

        // 박스 중심(원본) → 518 letterbox 정변환
        const float cx_orig = box_orig.x + box_orig.width  * 0.5f;
        const float cy_orig = box_orig.y + box_orig.height * 0.5f;
        const int u = static_cast<int>(cx_orig * depth_scale + depth_pad_x);
        const int v = static_cast<int>(cy_orig * depth_scale + depth_pad_y);

        // patch×patch median (경계 클램프, 무효값 제외)
        const int half = std::max(0, patch / 2);
        std::vector<float> vals;
        vals.reserve(static_cast<std::size_t>((2 * half + 1) * (2 * half + 1)));

        for (int dy = -half; dy <= half; ++dy) {
            const int yy = v + dy;
            if (yy < 0 || yy >= H) continue;
            for (int dx = -half; dx <= half; ++dx) {
                const int xx = u + dx;
                if (xx < 0 || xx >= W) continue;
                const float d = depth_map.at<float>(yy, xx);
                if (d > 0.0f) vals.push_back(d); // 0 이하 = letterbox 띠/무효
            }
        }

        if (vals.empty()) return -1.0f;

        const std::size_t mid = vals.size() / 2;
        std::nth_element(vals.begin(), vals.begin() + mid, vals.end());
        return vals[mid];
    }
}