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
     * TensorRT 기반 Depth Anything V2 (Small/vits) 추론 엔진
     *
     * 목적:
     *  - FP16 .engine 파일을 로드
     *  - 매 프레임 깊이 추론을 GPU 상에서 비동기 실행
     *
     * Model Contract (models/depth_anything_v2_vits.onnx와 일치):
     *  - 입력 'input': NCHW FP32, shape [1, 3, 518, 518]
     *          518 = 14 x 37. 14의 배수 강제
     *          ImageNet mean/std 정규화 + RGB 순서
     *  - 출력 'depth': shape [1, 518, 518]
     *          채널 없는 단일 깊이 맵
     *          inverse depth (disparity): 값이 클수록 카메라에 가까움
     *
     * 흐름:
     *  생성자: engine 파일 읽기 → IRuntime 생성 → ICudaEngine 역직렬화
     *           → IExecutionContext 생성
     *   infer(): setTensorAddress 로 입출력 바인딩 → enqueueV3 로 stream 에 큐잉
     *   소멸자: TRT 객체들 역순 해제 (context → engine → runtime → logger)
     *
     * 제약:
     *   - 엔진 파일은 GPU 아키텍처 종속. 빌드한 기기에서만 동작.
     *   - 후처리 없음. 출력 (1,518,518) float 맵을 그대로 DepthMap 으로 사용.
     *   - letterbox 518x518 로 들어간 출력이므로, 원본 좌표로 매핑하려면
     *     YOLO 와 동일한 역변환(pad 제거 + scale) 이 필요
     *   - 정적 shape 전용. 동적 batch / 가변 입력 미지원.
     * 예외:
     *  - 생성자 실패 시 std::runtime_error throw
     *      (엔진 파일 누락, 역직렬화 실패, GPU 메모리 부족 등)
     */
    class TrtDepthEngine : public IInferenceEngine {
    public:
        static constexpr int INPUT_W = 518;
        static constexpr int INPUT_H = 518;
        static constexpr int INPUT_C = 3;
        static constexpr int OUTPUT_H = 518;
        static constexpr int OUTPUT_W = 518;

        static constexpr std::size_t INPUT_BYTES =
           static_cast<std::size_t>(INPUT_W)* INPUT_H * INPUT_C * sizeof(float);
        static constexpr std::size_t OUTPUT_BYTES =
            static_cast<std::size_t>(OUTPUT_H) * OUTPUT_W * sizeof(float);

        /**
         * 직렬화된 TRT 엔진 파일을 로드함
         * @param engine_path  build_depth_engine.sh 로 생성한 .engine 파일 경로
         * @throws std::runtime_error 파일 누락, 역직렬화 실패 , GPU 자원 부족 등
         */
        explicit TrtDepthEngine(const std::string& engine_path);
        ~TrtDepthEngine() override;

        TrtDepthEngine(const TrtDepthEngine&) = delete;
        TrtDepthEngine& operator=(const TrtDepthEngine&) = delete;
        TrtDepthEngine(TrtDepthEngine&&) = delete;
        TrtDepthEngine& operator=(TrtDepthEngine&&) = delete;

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
