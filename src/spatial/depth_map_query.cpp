#include "spatial/depth_map_query.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace edge::spatial {

    DepthMapQuery::DepthMapQuery(const cv::Mat& depth_map, float depth_scale, int pad_x, int pad_y,
                                 BoxDepthParams params)
        : map_(depth_map), scale_(depth_scale), pad_x_(pad_x), pad_y_(pad_y), params_(params) {}

    std::optional<float> DepthMapQuery::boxInvDepth(const cv::Rect& box) const {
        const float v = sampleBoxDepth(map_, box, scale_, pad_x_, pad_y_, params_);
        if (v > 0.0f) return v;
        return std::nullopt;
    }

    std::optional<float> DepthMapQuery::regionInvDepth(const cv::Rect& include, const cv::Rect& exclude) const {
        if (map_.empty() || map_.type() != CV_32FC1) return std::nullopt;
        const int W = map_.cols, H = map_.rows;
        // 원본 → 518 letterbox 정변환 (sampleBoxDepth 와 같은 식). 반열림 [x0,x1) × [y0,y1)
        auto toMap = [&](const cv::Rect& r, int& x0, int& y0, int& x1, int& y1) {
            x0 = static_cast<int>(std::floor(r.x * scale_ + pad_x_));
            y0 = static_cast<int>(std::floor(r.y * scale_ + pad_y_));
            x1 = static_cast<int>(std::floor((r.x + r.width) * scale_ + pad_x_));
            y1 = static_cast<int>(std::floor((r.y + r.height) * scale_ + pad_y_));
        };
        int ix0, iy0, ix1, iy1, ex0, ey0, ex1, ey1;
        toMap(include, ix0, iy0, ix1, iy1);
        toMap(exclude, ex0, ey0, ex1, ey1);
        ix0 = std::max(ix0, 0);
        iy0 = std::max(iy0, 0);
        ix1 = std::min(ix1, W);
        iy1 = std::min(iy1, H);
        if (ix0 >= ix1 || iy0 >= iy1) return std::nullopt;
        // 큰 영역은 stride 로 성기게 (표본 ≈ 넓이 / stride² ≤ max_samples)
        const long area = static_cast<long>(ix1 - ix0) * (iy1 - iy0);
        const int cap = std::max(1, params_.max_samples);
        const int stride = std::max(1, static_cast<int>(std::ceil(std::sqrt(static_cast<double>(area) / cap))));
        std::vector<float> vals;
        vals.reserve(static_cast<std::size_t>(cap) + 64);
        for (int y = iy0; y < iy1; y += stride) {
            const float* row = map_.ptr<float>(y);
            for (int x = ix0; x < ix1; x += stride) {
                if (x >= ex0 && x < ex1 && y >= ey0 && y < ey1) continue;   // 주체가 가린 부분
                const float v = row[x];
                if (v > 0.0f) vals.push_back(v);                           // letterbox 띠 등 무효 제외
            }
        }
        if (vals.size() < 16) return std::nullopt;   // 주체가 가구를 거의 다 가림
        auto mid = vals.begin() + static_cast<long>(vals.size() / 2);
        std::nth_element(vals.begin(), mid, vals.end());
        return *mid;
    }

}
