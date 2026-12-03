#pragma once

#include "graph/i_face_scorer.hpp"

#include <opencv2/core.hpp>

#include <memory>
#include <string>

namespace cv { class FaceDetectorYN; }

namespace edge::inference {
    /**
     * IFaceScorer 구현 — YuNet (OpenCV cv::FaceDetectorYN, CPU). post-freeze F.
     *
     * 모델: opencv_zoo face_detection_yunet_2023mar.onnx (MIT License, Copyright (c) 2020 Shiqi Yu — 배포 시
     *  저작권·허가 고지 동봉. 사용자 결정 12-03, upstream LICENSE 확인). 2026may 판은 OpenCV 5.x ORT 엔진용이라 쓰지 않음.
     *
     * 왜 CPU: 대기 중인 Unknown 트랙만(동시 몇 개), every_n 프레임마다 사람 박스 윗부분 crop(최대 320 px)만 본다 —
     *  [실측-Jetson] 160² 3.8 ms, 320² 11.8 ms. TensorRT 엔진(YOLO·depth·OSNet)과 GPU 를 다투지 않는다.
     *
     * 점수 = 검출 확신도 × 크기(얼굴 폭 / min_face_px, 최대 1) × (0.5 + 0.5 × 정면도).
     *  정면도 = 1 − 2 × |코 x − 두 눈 가운데 x| / 눈 간격 (0..1) — 옆얼굴은 낮게, 하지만 0 으로 버리지는 않는다.
     */
    class YuNetFaceScorer : public graph::IFaceScorer {
    public:
        struct Params {
            std::string model_path;
            float det_threshold = 0.6f;   // YuNet 자체 검출 임계
            float nms = 0.3f;
            int min_face_px = 40;         // 이 폭(원본 px) 이상이면 크기 점수 1
            float top_frac = 0.6f;        // 사람 박스 위쪽 이 비율만 본다(얼굴은 위에 있음)
            int max_side = 320;           // crop 을 이 크기 안으로 축소 (CPU 비용 상한)
        };
        // 모델을 못 읽으면 예외(cv::Exception) — 호출자가 잡아서 끈다.
        explicit YuNetFaceScorer(Params p);
        ~YuNetFaceScorer() override;

        std::optional<float> score(const cv::Mat& frame_bgr, const cv::Rect& person_box) override;

        // 순수 점수 계산 (시험용): YuNet 한 행 [x y w h, 오른눈 xy, 왼눈 xy, 코 xy, 입 2점 xy, conf], scale = 원본/crop.
        static float quality(const float* row, double scale, int min_face_px);

    private:
        Params p_;
        cv::Ptr<cv::FaceDetectorYN> det_;
        cv::Size input_{0, 0};
    };
}
