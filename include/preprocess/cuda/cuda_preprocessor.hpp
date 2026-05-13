#pragma once

#include "preprocess/i_preprocessor.hpp"
#include <cuda_runtime.h>
#include <cstdint>

namespace edge::preprocess {
    /**
     * GPU 기반 전처리 백엔드.
     *
     * 목적:
     *   - 실시간 파이프라인용. Jetson Orin Nano에서 15fps 유지.
     *   - CpuPreprocessor와 동일한 출력 형식 (NCHW float on GPU).
     *
     * 흐름:
     *   FrameHandle (CPU_BGR, cv::Mat BGR uint8)
     *     → cudaMemcpy H→D (원본 BGR uint8)
     *     → NPP resize + BGR→RGB (yolo_size, depth_size 각각)
     *     → 자체 CUDA 커널: normalize + HWC→CHW
     *     → PreprocessorOutput (device pointer)
     *
     * 메모리 (GPU device buffer):
     *   - bgr_input_buffer_         : 원본 BGR uint8 (입력 해상도 가변, init 시 최대치로 할당)
     *   - yolo_resized_rgb_buffer_  : resize+cvt 결과 RGB uint8 (yolo_size²×3)
     *   - depth_resized_rgb_buffer_ : 동일 (depth_size²×3)
     *   - yolo_output_buffer_       : 최종 출력 CHW float (yolo_size²×3×4)
     *   - depth_output_buffer_      : 동일 (depth_size²×3×4)
     *
     * 제약:
     *   - 입력은 CPU_BGR 타입만 지원 (현재 단계).
     *     향후 CUDA_BGR/NVMM_SURFACE 지원 시 첫 cudaMemcpy 단계 스킵 가능.
     *   - 단일 stream 사용 (단순화). 추후 yolo/depth 분리 stream으로 병렬화 가능.
     *
     * 단일 소유권: GPU 버퍼와 stream을 보유하므로 복사/이동 금지.
     */

    class CudaPreprocessor : public IPreprocessor {
    public:
        CudaPreprocessor() = default;
        ~CudaPreprocessor() override;

        CudaPreprocessor(const CudaPreprocessor&) = delete;
        CudaPreprocessor& operator=(const CudaPreprocessor&) = delete;
        CudaPreprocessor(CudaPreprocessor&&) = delete;
        CudaPreprocessor& operator=(CudaPreprocessor&&) = delete;

        bool init(const PreprocessorConfig& config) override;
        bool supports(common::FrameType type) const override;
        bool process(const common::FrameHandle& in, PreprocessorOutput& out) override;
        const char* name() const override {return "cuda";}

    private:
        PreprocessorConfig config_{};
        bool initialized_ = false;

        // 입력 버퍼 (BGR uint8, GPU)
        // init() 시 최대 입력 해상도로 한 번에 할당 -> 재사용
        std::uint8_t* bgr_input_buffer_ = nullptr;
        int allocated_input_width_ = 0;
        int allocated_input_height_ = 0;

        // 중간 버퍼: resize + BGR->RGB 결과 (RGB uint8)
        std::uint8_t* yolo_resized_rgb_buffer_ = nullptr;
        std::uint8_t* depth_resized_rgb_buffer_ = nullptr;

        // 최종 출력 버퍼 (RGB float, CHW)
        float* yolo_output_buffer_ = nullptr;
        float* depth_output_buffer_ = nullptr;

        // CUDA stream - 모든 비동기 작업을 이 stream에 투입
        cudaStream_t stream_ = nullptr;

        // 내부 헬퍼: 입력 버퍼 동적 재할당
        // (입력 해상도가 init 후에도 바뀔 수 있으니 process()에서 체크)
        bool ensure_input_buffer(int width, int height);
    };

}
