#pragma once

namespace edge::spatial {
    /**
     * 카메라 좌표계 3D 점.
     *
     * relative-first(spatial_design.md 1절): 좌표는 진짜값의 미지 상수 k 배.
     * 상대 배치(순위/거리비/구역포함)는 정확, 절대 미터는 k 캘리브레이션 후.
     * metric 승격 시 같은 자료형에 실거리가 담긴다(자료형 변경 없음).
     *
     * 설계문서 Track.position 의 자료형 자리. trackId 등 식별자는 Track 이
     * 소유하고, 이 struct 는 순수 기하 점만 책임진다(SRP).
     */
    struct Point3D {
        float x = 0.0f;
        float y = 0.0f;
        float z = 0.0f;
    };
}