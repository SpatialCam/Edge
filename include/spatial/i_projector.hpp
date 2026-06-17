#pragma  once

#include "spatial/point3d.hpp"

namespace edge::spatial {
    /**
     * 2D 픽셀 + inverse depth → 카메라 좌표계 3D 점 역투영 인터페이스.
     *
     * 목적 (DIP):
     *   - 호출자(orchestrator)가 intrinsic/투영 모델 종류와 무관하게
     *     동일 계약으로 3D 좌표를 얻는다.
     *   - 구현체: PinholeProjector(FOV 근사). metric 트랙에서 캘리브레이션
     *     기반 구현으로 교체해도 호출부 불변.
     *
     * 사용 계약:
     *   - u, v 는 원본 영상 픽셀 좌표(518 letterbox 좌표 아님 — spatial_design 2절).
     *   - inv_depth 는 sampleBoxDepth 결과(>0). <=0 은 호출 전 거른다(동작 미정의).
     *   - 반환 좌표는 relative(미지 스케일 k 배). metric 은 k 캘리브레이션 후.
     *   - 구현체는 const 호출(상태 없음). thread-safe 가정.
     */
    class IProjector {
    public:
        virtual ~IProjector() = default;

        virtual Point3D backproject(float u, float v, float inv_depth) const = 0;
    };
}