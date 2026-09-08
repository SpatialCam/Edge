#pragma once

#include "spatial/point3d.hpp"

#include <opencv2/core.hpp>

#include <vector>
#include <cstdint>

namespace edge::inference {
    /**
     * 단일 객체 탐지 결과
     *
     * 좌표는 원본 영상 기준
     */

    struct Detection {
        cv::Rect box; // 원본 영상 좌표계의 bounding box
        float confidence; //신뢰도
        int class_id; //COCO 클래스 인덱스 (0~79)

        float depth = -1.0f;          // 박스 inverse depth. <0 = 미결합/무효
        spatial::Point3D position{};  // 역투영 3D
        bool has_position = false;

        int track_id = -1; // 소속 트랙 id <0 = 미할당
    };

    /**
     * 추론 결과 + 원본 프레임. inference worker -> display worker 전달용
     */
    struct InferenceOutput {
        cv::Mat frame;
        std::vector<Detection> detections;
        cv::Mat depth_map;

        // depth_map 의 letterbox 메타. depth 전처리는 원본을 518 정사각에
        // 비율 유지(letterbox)로 넣으므로, 원본 좌표 박스를 depth_map(518) 에
        // 매핑하려면 정변환이 필요하다:
        //   u_depth = x_orig * depth_scale + depth_pad_x
        //   v_depth = y_orig * depth_scale + depth_pad_y
        // (YOLO scaleToOriginal 의 역방향. 박스별 depth 샘플링에서 사용.)
        //
        // 유효성: CUDA preprocessor(letterbox)에서만 의미 있음. depth_map 이
        //        비어있으면(stale join 으로 depth 미결합) 무의미 → 기본값.
        float depth_scale = 1.0f;
        int depth_pad_x = 0;
        int depth_pad_y = 0;

        int frame_id = -1;
        std::uint64_t timestamp_ns = 0;
    };

    /**
     * YOLOv11 raw 출력을 파싱하고 NMS를 적횽해 최종 탐지 리스트를 만듦
     *
     * 목적:
     *  - TrtYoloEngine 의 출력 텐서 [1, 84, 8400] 을 Detection 리스트로 변환
     *  - 신뢰도 필터링 + NMS 로 중복 박스 제거
     *  - 좌표를 모델 입력에서 원본 영상 크기로 역변환
     *
     * 입력 텐서 레이아웃 (transposed):
     *  84 * 8400. 0~3 = cx, cy, w, h / 4~83 = 80개 클래스 점수
     *  anchor i 의 속성 k 접근: output[k * 8400 + i]
     *
     * NMS:
     *  클래스별 NMS (cv::dnn:NMSBoxesBatched) 사용
     *  같은 클래스끼리만 중복 제거 - 사람과 반려동물이 겹쳐도 둘 다 보존
     *
     * 좌표 역변환:
     *  현재 전처리는 단순 resize (종횡비 왜곡). x, y 독립 scale.
     *  역변환 로직은 별도 함수로 분리 - letterbox 전환 시 해당 함수만 교체
     *
     * @param output        추론 출력 (host memory, 84 * 8400 floats)
     * @param orig_width    원본 영상 가로
     * @param orig_height   원본 영상 세로
     * @param conf_thresh   신뢰도 임계치 (기본 0.25)
     * @param nms_thresh    NMS IoU 임계치 (기본 0.45)
     * @return 원본 좌표계의 최종 탐지 리스트
     */
    std::vector<Detection> postprocessYolo(
        const float* output,
        float scale,
        int pad_x,
        int pad_y,
        int orig_width, 
        int orig_height,
        float conf_thresh = 0.3f,
        float nms_thresh = 0.3f);

    /**
     * Detection 리스트를 프레임 위에 그림
     *
     * 각 탐지마다:
     *  - 클래스별 색상의 bounding box
     *  - "클래스명 NN%" 라벨
     *
     * @param frame         그릴 대상 프레임
     * @param detections    원본 좌표계의 탐지 리스트
     */
    void drawDetections(cv::Mat& frame,
                        const std::vector<Detection>& detections);
}
