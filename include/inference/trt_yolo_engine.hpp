#pragma once

#include <inference/i_inference_engine.hpp>

#include <cstddef>
#include <memory>
#include <string>

namespace nvinfer1 {
    class IRuntime;
    class ICudaEngine;
    class IExecutionContext;
    class ILogger;
}
namespace edge::inference{
    /**
  * TensorRT 기반 YOLOv11n 추론 엔진.
  *
  * 목적:
  *   - ONNX 를 W3-B 에서 변환한 FP16 .engine 파일을 로드
  *   - 매 프레임 객체 탐지 추론을 GPU 상에서 비동기 실행
  *
  * 모델 계약 (models/yolov11n.onnx 와 일치, W3-A 검증):
  *   - 입력  'images':  NCHW FP32, shape [1, 3, 640, 640], RGB 정규화 [0,1]
  *   - 출력  'output0': shape [1, 84, 8400]
  *                     84 = 4 (xywh 박스) + 80 (COCO 클래스 점수)
  *                     8400 = 3개 feature pyramid 레벨의 anchor 합
  *                            (80x80 + 40x40 + 20x20 = 8400)
  *
  * 흐름:
  *   생성자: engine 파일 읽기 → IRuntime 생성 → ICudaEngine 역직렬화
  *           → IExecutionContext 생성
  *   infer(): setTensorAddress 로 입출력 바인딩 → enqueueV3 로 stream 에 큐잉
  *   소멸자: TRT 객체들 역순 해제 (context → engine → runtime → logger)
  *
  * 제약:
  *   - 엔진 파일은 GPU 아키텍처 종속. 빌드한 기기에서만 동작.
  *     노트북(MX450) 엔진은 Jetson 에서 못 씀. 각 기기에서 재빌드 필요.
  *   - NMS 후처리는 포함하지 않음. 원시 출력 텐서를 NMS 모듈로 넘김.
  *   - 정적 shape 전용. 동적 batch / 가변 입력 미지원.
  *
  * 예외:
  *   - 생성자 실패 시 std::runtime_error throw
  *     (엔진 파일 누락, 역직렬화 실패, GPU 메모리 부족 등)
  */
    class TrtYoloEngine : public IInferenceEngine {
    public:
        static constexpr int INPUT_W = 640;
        static constexpr int INPUT_H = 640;
        static constexpr int INPUT_C = 3;
        static constexpr int OUTPUT_DIM = 84;
        static constexpr int OUTPUT_ANCHORS = 8400;

        static constexpr std::size_t INPUT_BYTES =
            static_cast<std::size_t>(INPUT_W)* INPUT_H * INPUT_C * sizeof(float);
        static constexpr std::size_t OUTPUT_BYTES =
            static_cast<std::size_t>(OUTPUT_DIM) * OUTPUT_ANCHORS * sizeof(float);

        /**
         * 직렬화된 TRT 엔진 파일을 로드한다.
         *
         * @param engine_path build_trt_engine.sh 로 생성한 .engine 파일 경로
         * @throws std::runtime_error 파일 누락, 역직렬화 실패, GPU 자원 부족 등
         */
        explicit TrtYoloEngine(const std::string& engine_path);
        ~TrtYoloEngine() override;

        TrtYoloEngine(const TrtYoloEngine&) = delete;
        TrtYoloEngine& operator=(const TrtYoloEngine&) = delete;
        TrtYoloEngine(TrtYoloEngine&&) = delete;
        TrtYoloEngine& operator=(TrtYoloEngine&&) = delete;



        void infer(const void* d_input, void* d_output, cudaStream_t stream) override;
        std::size_t inputSizeBytes() const override {return INPUT_BYTES;};
        std::size_t outputSizeBytes() const override {return OUTPUT_BYTES;};

    private:
        std::unique_ptr<nvinfer1::ILogger> logger_;
        std::unique_ptr<nvinfer1::IRuntime> runtime_;
        std::unique_ptr<nvinfer1::ICudaEngine> engine_;
        std::unique_ptr<nvinfer1::IExecutionContext> context_;
    };
}