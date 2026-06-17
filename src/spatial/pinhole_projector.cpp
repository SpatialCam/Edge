#include "spatial/pinhole_projector.hpp"

#include <cmath>

namespace edge::spatial {
    namespace {
        constexpr float kPi = 3.14159265358979323846f;
    }

    PinholeProjector::PinholeProjector(float fx, float fy, float cx, float cy)
       : fx_(fx), fy_(fy), cx_(cx), cy_(cy) {}

    PinholeProjector PinholeProjector::fromHFov(float hfov_deg, int width, int height) {
        const float hfov_rad = hfov_deg * kPi / 180.0f;
        const float fx = (width * 0.5f) / std::tan(hfov_rad * 0.5f);
        const float fy = fx; // 정사각 픽셀 가정
        const float cx = width * 0.5f;
        const float cy = height * 0.5f;
        return PinholeProjector(fx, fy, cx, cy);
    }

    Point3D PinholeProjector::backproject(float u, float v, float inv_depth) const {
        // relative-first: k = 1 → Z = 1 / inv_depth.
        // 호출자가 inv_depth > 0 보장(0 division 방지).
        const float Z = 1.0f / inv_depth;
        Point3D p;
        p.x = (u - cx_) / fx_ * Z;
        p.y = (v - cy_) / fy_ * Z;
        p.z = Z;
        return p;
    }


}