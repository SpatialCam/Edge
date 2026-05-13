#pragma once

#include "preprocess/i_preprocessor.hpp"
#include <vector>

namespace edge::preprocess {
    /**
     * CPU 기반 전처리 백엔드.
     *
     * 목적:
     *   - Ground truth 역할. CUDA/VIC 백엔드 출력을 비교할 기준.
     *   - 디버깅 용도. 단순한 OpenCV 호출로 동작 검증.
     *
     * 흐름:
     *   FrameHandle (CPU_BGR, cv::Mat BGR uint8)
     *     → OpenCV resize (CPU)
     *     → BGR → RGB 변환 (CPU)
     *     → normalize + HWC → CHW (CPU 루프)
     *     → cudaMemcpy H → D
     *     → PreprocessorOutput (device pointer)
     *
     * 제약:
     *   - 입력은 CPU_BGR 타입만 지원 (다른 타입은 supports()에서 false)
     *   - 출력 위치는 GPU 메모리 (인터페이스 약속)
     *   - 따라서 USE_CUDA=ON 빌드에서만 동작
     */

    class CpuPreprocessor : public edge::preprocess::IPreprocessor {
    public:
        CpuPreprocessor() = default;
        ~CpuPreprocessor() override;

        // 복사/이동 금지: 내부 cuda device pointer를 소유함
        CpuPreprocessor(const CpuPreprocessor&) = delete;
        CpuPreprocessor& operator=(const CpuPreprocessor&) = delete;
        CpuPreprocessor(CpuPreprocessor&&) = delete;
        CpuPreprocessor& operator=(CpuPreprocessor&&) = delete;

        // IPreprocessor
        bool init(const PreprocessorConfig& config) override;
        bool supports(common::FrameType type) const override;
        bool process(const common::FrameHandle& in, PreprocessorOutput& out) override;
        const char* name() const override {return "cpu";}

    private:
        PreprocessorConfig config_{};
        bool initialized_ = false;

        // CPU 중간 버퍼 - resize/normalize 결과를 담는 곳
        // CHW float 레이아웃 size = 3 * H * W
        std::vector<float> yolo_host_buffer_;
        std::vector<float> depth_host_buffer_;

        // GPU 출력 버퍼 - process() 결과로 반환되는 device pointer
        // cudaMalloc으로 할당, 소멸자에서 cudaFree
        float* yolo_device_buffer_ = nullptr;
        float* depth_device_buffer_ = nullptr;
    };
}