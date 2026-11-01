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

namespace edge::inference {
    /**
     * TensorRT 기반 OSNet (person Re-ID) 임베딩 엔진.
     *
     * 목적:
     *  - export_reid_onnx.py -> build_reid_engine.sh 로 만든 FP16 .engine 로드
     *  - 사람 crop 1장 -> 512-d 특징 벡터 추론을 GPU 상에서 비동기 실행
     *
     * Model Contract (models/osnet_x1_0.onnx 와 일치, verify_reid_onnx.py 검증):
     *  - 입력 'input':      NCHW FP32, shape [1, 3, 256, 128] (H=256, W=128)
     *                       RGB, ImageNet mean/std 정규화 (0~255 스케일 기준
     *                       mean 123.675/116.28/103.53, std 58.395/57.12/57.375)
     *                       crop 을 비율 무시하고 256x128 로 늘린(stretch) 입력.
     *                       letterbox 아님 — torchreid 학습 시 전처리와 동일해야 함.
     *  - 출력 'embedding':  shape [1, 512], FP32, L2 정규화 안 된 원시 특징
     *
     * 흐름: TrtDepthEngine 과 동일
     *  생성자: engine 파일 읽기 -> IRuntime -> ICudaEngine 역직렬화 -> IExecutionContext
     *          -> IO 텐서 이름/shape/dtype 검증
     *  infer(): setTensorAddress -> enqueueV3 (stream 큐잉만, 즉시 반환)
     *  소멸자: 역순 해제 (context -> engine -> runtime -> logger)
     *
     * 제약:
     *  - 엔진 파일은 GPU 아키텍처 종속. MX450 엔진은 Jetson 에서 못 씀 -> 기기별 재빌드.
     *  - 후처리 없음. L2 정규화는 ReIdInferencePipeline 이 호스트에서 한다.
     *  - 정적 shape 전용 (batch=1). 여러 crop 은 순차 호출.
     *
     * 예외:
     *  - 생성자 실패 시 std::runtime_error (파일 누락, 역직렬화 실패, 계약 불일치 등)
     */
    class TrtReIdEngine : public IInferenceEngine {
    public:
        static constexpr int INPUT_C = 3;
        static constexpr int INPUT_H = 256;
        static constexpr int INPUT_W = 128;
        static constexpr int FEATURE_DIM = 512;

        static constexpr std::size_t INPUT_BYTES =
            static_cast<std::size_t>(INPUT_C) * INPUT_H * INPUT_W * sizeof(float);
        static constexpr std::size_t OUTPUT_BYTES =
            static_cast<std::size_t>(FEATURE_DIM) * sizeof(float);

        /**
         * 직렬화된 TRT 엔진 파일을 로드한다.
         * @param engine_path build_reid_engine.sh 로 생성한 .engine 파일 경로
         * @throws std::runtime_error 파일 누락, 역직렬화 실패, IO 계약 불일치 등
         */
        explicit TrtReIdEngine(const std::string& engine_path);
        ~TrtReIdEngine() override;

        TrtReIdEngine(const TrtReIdEngine&) = delete;
        TrtReIdEngine& operator=(const TrtReIdEngine&) = delete;
        TrtReIdEngine(TrtReIdEngine&&) = delete;
        TrtReIdEngine& operator=(TrtReIdEngine&&) = delete;

        void infer(const void* d_input, void* d_output, cudaStream_t stream) override;
        std::size_t inputSizeBytes() const override { return INPUT_BYTES; }
        std::size_t outputSizeBytes() const override { return OUTPUT_BYTES; }

    private:
        std::unique_ptr<nvinfer1::ILogger> logger_;
        std::unique_ptr<nvinfer1::IRuntime> runtime_;
        std::unique_ptr<nvinfer1::ICudaEngine> engine_;
        std::unique_ptr<nvinfer1::IExecutionContext> context_;
    };
}