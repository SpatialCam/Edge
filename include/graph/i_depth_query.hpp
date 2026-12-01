#pragma once

#include <opencv2/core/types.hpp>

#include <optional>

namespace edge::graph {

    /**
     * 같은 프레임의 상대 깊이 질의 (가구 기준 위치 판정용).
     *
     * graph 는 depth map 의 형식(518 letterbox, 축소 비율, 패딩)을 모른다 — 이 인터페이스만 본다(DIP).
     * 구현은 spatial 모듈(DepthMapQuery), orchestrator 가 이번 프레임 depth 결과로 만들어 update() 에 넘긴다.
     * depth 가 짝지어지지 않은 프레임(stale)은 nullptr → graph 는 깊이가 필요한 판정을 보류한다.
     *
     * 값은 inverse depth(상대, 클수록 가까움). 같은 프레임 안에서의 비교에만 의미가 있다(프레임 간 스케일이 흔들림).
     */
    class IDepthQuery {
    public:
        virtual ~IDepthQuery() = default;

        // 박스의 대표 inverse depth — 주체용. spatial::sampleBoxDepth 와 같은 규칙(중앙 영역, 상위 분위).
        virtual std::optional<float> boxInvDepth(const cv::Rect& box) const = 0;

        // include 박스에서 exclude 박스를 뺀 영역의 inverse depth 중앙값 — 가구용(주체가 가린 부분 제외).
        // 표본이 너무 적으면 nullopt.
        virtual std::optional<float> regionInvDepth(const cv::Rect& include, const cv::Rect& exclude) const = 0;
    };

}
