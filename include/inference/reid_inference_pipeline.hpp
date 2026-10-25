#pragma once

#include "inference/trt_reid_engine.hpp"

#include <cuda_runtime.h>

#include <string>
#include <vector>

namespace edge::inference {
    /**
     * Re-ID 임베딩 1개 (사람 crop 1장의 결과).
     *
     * values:   L2 정규화된 512-d 벡터 → 두 임베딩의 내적 = cosine 유사도.
     * raw_norm: 정규화 전 L2 norm. 품질 진단용(가림·흐림 crop 은 작게 나오는 경향,
     *           임계값은 R4 에서 실측 분포로 결정). 0 근처면 values 는 무효.
     */
    struct ReIdEmbedding {
        std::vector<float> values;
        float raw_norm = 0.0f;

        bool valid() const { return !values.empty() && raw_norm > kMinNorm; }

        static constexpr float kMinNorm = 1e-6f;
    };

    /**
     * Re-ID 추론 1회(crop 1장)를 처리하는 파이프라인.
     *
     * 목적: DepthInferencePipeline 과 같은 역할 —
     *  - TrtReIdEngine + GPU 출력 버퍼 + host 버퍼 + stream 을 하나의 RAII 단위로
     *  - 전처리된 GPU 텐서 -> L2 정규화된 임베딩
     *
     * run() 한 번:
     *  infer -> D2H memcpyAsync (같은 stream) -> stream sync 1회 -> L2 정규화
     *
     * 호출 패턴 (설계 문서): 워커 스레드가 아니라 SpatioTemporalGraph 가 동기 호출,
     *  새 트랙 등장 시에만. 매 프레임 아님 → 결과는 deep copy(vector)로 반환해
     *  호출자가 Track 에 보관한다.
     *
     * stream:
     *  cudaStreamNonBlocking 으로 만든다. 레거시 default stream(0) 과의 암묵적
     *  동기화를 끊어, 다른 워커가 default stream 에 올린 작업(NPP 비-Ctx API,
     *  동기 cudaMemcpy)과 서로 기다리지 않게 하기 위함.
     *
     * 제약:
     *  - thread-safe 아님. 하나의 스레드에서만 사용.
     *  - 입력 텐서는 호출자 소유, NCHW FP32 [1,3,256,128], device memory.
     *    입력을 만든 쪽이 다른 stream 이면 run() 전에 그 stream 이 끝나 있어야 한다
     *    (CudaPreprocessor 처럼 process() 끝에서 sync 하는 생산자를 전제).
     */
    class ReIdInferencePipeline {
    public:
        /**
         * @param engine_path TRT engine 파일 경로
         * @throws std::runtime_error engine 로드 또는 자원 할당 실패
         */
        explicit ReIdInferencePipeline(const std::string& engine_path);
        ~ReIdInferencePipeline();

        ReIdInferencePipeline(const ReIdInferencePipeline&) = delete;
        ReIdInferencePipeline& operator=(const ReIdInferencePipeline&) = delete;
        ReIdInferencePipeline(ReIdInferencePipeline&&) = delete;
        ReIdInferencePipeline& operator=(ReIdInferencePipeline&&) = delete;

        /**
         * 추론 1회 + L2 정규화.
         * @param d_input 전처리된 입력 텐서 (device pointer, NCHW FP32 1x3x256x128)
         * @return 임베딩 (deep copy). raw_norm 이 0 근처면 valid()==false
         * @throws std::runtime_error CUDA 오류
         */
        ReIdEmbedding run(const float* d_input);

    private:
        TrtReIdEngine engine_;
        void* d_output_ = nullptr;        // GPU 출력 버퍼 (512 float)
        std::vector<float> host_output_;  // D2H 대상
        cudaStream_t stream_ = nullptr;
    };
}