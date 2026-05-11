#pragma once

#include <opencv2/core/mat.hpp>
#include <cstdint>
#include <cstddef>

namespace edge::common {
    /**
     *프레임의 출처/저장 위치
     *
     *캡처 모듈이 어떤 형태로 프레임을 뱉는지, 그리고
     *전처리 모듈이 어떤 입력을 받을 수 있는지를 매칭하는데 사용
     */
    enum class FrameType {
        CPU_BGR, // cv::Mat (BGR, HWC, unint8) CPU 메모리
        CUDA_BGR, // GPU 메모리 (BGR, HWC, uint 8). cudaMalloc
        NVMM_SURFACE, // NvBufSurface* (Jetson 전용)
    };

    /**
     * 캡처-전처리 사이의 표준 운반체.
     *
     * 책임:
     *   - type에 따라 대응되는 필드만 유효함 (다른 필드는 기본값)
     *   - CPU_BGR: cpu_mat
     *   - CUDA_BGR: cuda_ptr, cuda_pitch (소유권 별도 관리)
     *   - NVMM_SURFACE: nvmm_surface (Jetson에서만 의미 있음)
     *
     * cv::Mat은 내부적으로 참조 카운팅이라 이 struct 자체의 복사/이동이 가벼움.
     */
    struct FrameHandle {
        FrameType type = FrameType::CPU_BGR;

        // CPU_BGR 일 때 사용
        cv::Mat cpu_mat;

        // CUDA 일 때 사용
        std::uint8_t* cuda_ptr = nullptr;
        std::size_t cuda_pitch = 0;

        // NVMM_SURFACE 일 때 사용 NvBufSurface*
        void* nvmm_surface = nullptr;

        int width = 0;
        int height = 0;
        int frame_id=-1;
        std::uint64_t timestamp_ns = 0;
    };
}
