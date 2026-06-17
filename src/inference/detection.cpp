#include "inference/detection.hpp"
#include "inference/trt_yolo_engine.hpp"

#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <vector>
#include <string>


namespace edge::inference {
    namespace {
        constexpr int NUM_CLASSES = 80;
        constexpr int NUM_ANCHORS = TrtYoloEngine::OUTPUT_ANCHORS;
        constexpr int MODEL_W = TrtYoloEngine::INPUT_W;
        constexpr int MODEL_H = TrtYoloEngine::INPUT_H;

        // COCO 80 클래스 이름. class_id 인덱스로 접근.
        const std::vector<std::string> COCO_NAMES = {
            "person", "bicycle", "car", "motorcycle", "airplane", "bus",
            "train", "truck", "boat", "traffic light", "fire hydrant",
            "stop sign", "parking meter", "bench", "bird", "cat", "dog",
            "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
            "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
            "skis", "snowboard", "sports ball", "kite", "baseball bat",
            "baseball glove", "skateboard", "surfboard", "tennis racket",
            "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
            "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
            "hot dog", "pizza", "donut", "cake", "chair", "couch",
            "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
            "mouse", "remote", "keyboard", "cell phone", "microwave", "oven",
            "toaster", "sink", "refrigerator", "book", "clock", "vase",
            "scissors", "teddy bear", "hair drier", "toothbrush"
        };

        /**
         * 클래스 ID 로부터 안정적인 색상을 생성한다.
         * 같은 클래스는 항상 같은 색 (HSV hue 를 class_id 로 분산).
         */
        cv::Scalar colorForClass(int class_id) {
            // hue 를 0~179 (OpenCV HSV 범위) 에 분산
            const int hue = (class_id * 17) % 180;
            cv::Mat hsv(1, 1, CV_8UC3, cv::Scalar(hue, 200, 255));
            cv::Mat bgr;
            cv::cvtColor(hsv, bgr, cv::COLOR_HSV2BGR);
            const cv::Vec3b c = bgr.at<cv::Vec3b>(0, 0);
            return cv::Scalar(c[0], c[1], c[2]);
        }

        /**
        * 모델 입력(letterbox된 640x640) 좌표를 원본 영상 좌표로 역변환한다.
        *
        * letterbox 정변환:  원본 → ×scale → +pad → 모델 좌표
        * 역변환:            모델 좌표 → -pad → ÷scale → 원본
        *
        * @return 원본 영상 좌표계의 cv::Rect (정수, 화면 범위로 clamp)
        */
        cv::Rect scaleToOriginal(float cx, float cy, float w, float h,
                                float scale, int pad_x, int pad_y,
                                int orig_width, int orig_height) {
            // 중심(cx,cy)+크기(w,h) → 모델 좌표계 좌상단/우하단
            float x1 = cx - w / 2.0f;
            float y1 = cy - h / 2.0f;
            float x2 = cx + w / 2.0f;
            float y2 = cy + h / 2.0f;

            // letterbox 역변환: 패딩 빼고 scale 나눔
            x1 = (x1 - pad_x) / scale;
            y1 = (y1 - pad_y) / scale;
            x2 = (x2 - pad_x) / scale;
            y2 = (y2 - pad_y) / scale;

            // 원본 화면 범위로 clamp (박스가 경계 넘지 않도록)
            x1 = std::max(0.0f, std::min(x1, static_cast<float>(orig_width)));
            y1 = std::max(0.0f, std::min(y1, static_cast<float>(orig_height)));
            x2 = std::max(0.0f, std::min(x2, static_cast<float>(orig_width)));
            y2 = std::max(0.0f, std::min(y2, static_cast<float>(orig_height)));

            return cv::Rect(
                static_cast<int>(x1),
                static_cast<int>(y1),
                static_cast<int>(x2-x1),
                static_cast<int>(y2-y1));
        }
    }

    /**
     * YOLOv11 raw 출력을 파싱하고 NMS 를 적용해 최종 탐지 리스트를 만든다.
     *
     * 좌표 역변환 (letterbox):
     *   모델 입력 좌표 → 패딩 제거 → scale 나눔 → 원본 좌표
     *   x_orig = (x_model - pad_x) / scale
     *
     * @param output      추론 출력 (host memory, 84*8400 floats)
     * @param scale       letterbox 축소 비율 (전처리에서 계산)
     * @param pad_x       letterbox 좌우 패딩
     * @param pad_y       letterbox 상하 패딩
     * @param orig_width  원본 영상 가로 (박스 clamp 용)
     * @param orig_height 원본 영상 세로
     * @param conf_thresh 신뢰도 임계치 (기본 0.25)
     * @param nms_thresh  NMS IoU 임계치 (기본 0.45)
     * @return 원본 좌표계의 최종 탐지 리스트
     */
    std::vector<Detection> postprocessYolo(const float* output, float scale, int pad_x, int pad_y, int orig_width, int orig_height, float conf_thresh,
                                           float nms_thresh) {
        // NMS 함수에 넘길 평행 배열들
        std::vector<cv::Rect> boxes; // 박스
        std::vector<float> scores; // 신뢰도
        std::vector<int> class_ids; // 클래스 ID

        for (int i = 0; i < NUM_ANCHORS; ++i) {
            // 1) 80개 클래스 점수 중 최대값 + 인덱스
            float max_score = 0.0f;
            int best_class = -1;
            for (int c = 0; c < NUM_CLASSES; ++c) {
                // transposed 레이아웃: 속성 k 의 anchor i = output[k * NUM_ANCHORS + i]
                const float score = output[(4 + c) * NUM_ANCHORS + i];
                if (score > max_score) {
                    max_score = score;
                    best_class = c;
                }
            }

            // 2) 신뢰도 임계치 컷
            if (max_score < conf_thresh) {
                continue;
            }

            const float cx = output[0 * NUM_ANCHORS + i];
            const float cy = output[1 * NUM_ANCHORS + i];
            const float w = output[2 * NUM_ANCHORS + i];
            const float h = output[3 * NUM_ANCHORS + i];

            boxes.push_back(scaleToOriginal(cx, cy, w, h,
                scale, pad_x, pad_y, orig_width, orig_height));
            scores.push_back(max_score);
            class_ids.push_back(best_class);
        }

        // OpenCV 4.5.4 에는 NMSBoxesBatched 가 없으므로 (4.7+ 전용)
        // 클래스별로 박스를 그룹핑해 NMSBoxes 를 각각 적용한다.
        // → 같은 클래스끼리만 IoU 비교. 사람과 반려동물이 겹쳐도 둘 다 보존.
        std::vector<Detection> detections;

        // 등장한 클래스만 순회 (중복 제거)
        std::vector<int> present_classes(class_ids);
        std::sort(present_classes.begin(), present_classes.end());
        present_classes.erase(
            std::unique(present_classes.begin(), present_classes.end()),
            present_classes.end());

        for (const int cls : present_classes) {
            // 이 클래스에 속한 후보만 추림
            std::vector<cv::Rect> cls_boxes;
            std::vector<float> cls_scores;
            std::vector<int> cls_orig_idx; // 원래 평행배열 인덱스 보존

            for (std::size_t i = 0; i < class_ids.size(); ++i) {
                if (class_ids[i] == cls) {
                    cls_boxes.push_back(boxes[i]);
                    cls_scores.push_back(scores[i]);
                    cls_orig_idx.push_back(static_cast<int>(i));
                }
            }

            // 이 클래스 내에서 NMS
            std::vector<int> keep;
            cv::dnn::NMSBoxes(cls_boxes, cls_scores,
                              conf_thresh, nms_thresh, keep);

            // 살아남은 것 → Detection
            for (const int k : keep) {
                const int orig = cls_orig_idx[k];
                detections.push_back(Detection{
                    boxes[orig], scores[orig], class_ids[orig]
                });
            }
        }

        return detections;
    }

    void drawDetections(cv::Mat& frame, const std::vector<Detection>& detections) {
        for (const Detection& detection : detections) {
            const cv::Scalar color = colorForClass(detection.class_id);

            // 1) bounding box
            cv::rectangle(frame, detection.box, color, 2);

            // 2) 라벨 텍스트 "클래스명 NN%"
            const std::string name =
                (detection.class_id >= 0 &&
                    detection.class_id < static_cast<int>(COCO_NAMES.size()))
            ? COCO_NAMES[detection.class_id]
            :"unknown";
            const int pct = static_cast<int>(detection.confidence * 100.0f);
            std::string label = name + " " + std::to_string(pct) + "%";

            if (detection.track_id >= 0) {
                label += " #" + std::to_string(detection.track_id);
            }

            if (detection.depth > 0.0f) {
                char buf[24];
                std::snprintf(buf, sizeof(buf), " d=%.2f", detection.depth);
                label += buf;
            }

            if (detection.has_position) {
                char buf[24];
                std::snprintf(buf, sizeof(buf), " Z=%.1f", detection.position.z);
                label += buf;
            }

            // 3) 라벨 배경 박스
            int baseline = 0;
            const cv::Size text_size = cv::getTextSize(
                label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
            const int top = std::max(detection.box.y, text_size.height + 4);
            cv::rectangle(
                frame,
                cv::Point(detection.box.x, top - text_size.height -4),
                cv::Point(detection.box.x, top + text_size.width + 4),
                color,
                cv::FILLED);

            // 4) 라벨 텍스트 (배경 위에 흰색)
            cv::putText(
                frame, label,
                cv::Point(detection.box.x, top -4),
                cv::FONT_HERSHEY_SIMPLEX, 0.5,
                cv::Scalar(255, 255, 255),1);
        }
    }
}
