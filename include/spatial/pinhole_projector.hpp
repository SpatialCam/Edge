#pragma once

#include "spatial/i_projector.hpp"

namespace edge::spatial {
    /**
     * 핀홀 카메라 역투영 (FOV 근사 intrinsic).
     *
     * 수식 (spatial_design 5절):
     *   Z = k / inv_depth          (relative: k = 1)
     *   X = (u - cx) / fx * Z
     *   Y = (v - cy) / fy * Z
     */
    class PinholeProjector : public IProjector {
    public:
        PinholeProjector(float fx, float fy, float cx, float cy);

        static PinholeProjector fromHFov(float hfov_deg, int width, int height);

        Point3D backproject(float u, float v, float inv_depth) const override;

    private:
        float fx_;
        float fy_;
        float cx_;
        float cy_;
    };
}