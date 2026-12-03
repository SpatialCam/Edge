#pragma once

#include <opencv2/core.hpp>

#include <optional>

namespace edge::graph {
    /**
     * 얼굴 사진 점수 계약 — UnknownDetected 후보 사진 고르기(post-freeze F)에서 graph 가 의존하는 추상 (DIP,
     * IReIdExtractor 와 같은 원칙). graph 는 "사람 박스 → 얼굴이 잘 보이는 정도"만 알고 모델(YuNet 등)은 모른다.
     *
     * 계약:
     *  - 동기 호출. 박스는 원본 프레임 좌표, 구현이 프레임 안으로 clamp.
     *  - 반환: 0..1 (클수록 얼굴이 크고 정면이고 확실). 얼굴 없음 = nullopt.
     *  - 모델 오류는 예외 — graph 가 잡아서 얼굴 점수를 끈다(사진은 지금처럼 즉시 몸 crop).
     *  - thread-safe 아님. orchestrator 단일 스레드 전제.
     */
    class IFaceScorer {
    public:
        virtual ~IFaceScorer() = default;
        virtual std::optional<float> score(const cv::Mat& frame_bgr, const cv::Rect& person_box) = 0;
    };
}
