#include "preprocess/kernels/normalize.cuh"

#include <cuda_runtime.h>

namespace edge::preprocess::kernels {
    // ============================================================
    // CUDA 커널: normalize + HWC → CHW
    // ============================================================
    //
    // 입력 in: (height, width, 3) uint8, RGB, HWC 레이아웃
    //   메모리 인덱스: in[(y * width + x) * 3 + c]
    //
    // 출력 out: (3, height, width) float, CHW 레이아웃
    //   메모리 인덱스: out[c * height * width + y * width + x]
    //
    // 변환: out[c, y, x] = (in[y, x, c] - mean[c]) / std[c]
    //
    // 그리드 구성:
    //   - 각 thread가 한 픽셀 (y, x) 처리 (3채널 모두)
    //   - 2D grid + 2D block
    //   - block size: 16 × 16 = 256 threads
    //   - grid size: ceil(width/16) × ceil(height/16)

    __global__ void normalize_hwc_to_chw_kernels(
        const std::uint8_t* __restrict__ in,
        float* __restrict__ out,
        int width, int height,
        float mean_r, float mean_g, float mean_b,
        float std_r, float std_g, float std_b) {

        // 처리할 픽셀 좌표
        const int x = blockIdx.x * blockDim.x + threadIdx.x;
        const int y = blockIdx.y * blockDim.y + threadIdx.y;

        // 범위 밖이면 종료
        if (x >= width || y >= height) return;

        // HWC 입력 인덱스
        const int hwc_idx = (y * width + x) * 3;
        const float r = static_cast<float>(in[hwc_idx + 0]);
        const float g = static_cast<float>(in[hwc_idx + 1]);
        const float b = static_cast<float>(in[hwc_idx + 2]);

        // CHW 출력 인덱스 (채널 c의 (y, x) 위치
        const int hw = width * height;
        const int chw_yx = y * width + x;

        out[0 * hw + chw_yx] = (r - mean_r) / std_r;
        out[1 * hw + chw_yx] = (g - mean_g) / std_g;
        out[2 * hw + chw_yx] = (b - mean_b) / std_b;
    }

    // ============================================================
    // 호스트 측 launcher
    // ============================================================
    //
    // 외부에서 호출하는 일반 C++ 함수. 커널 launch 파라미터를 캡슐화.
    // 비동기 호출 — stream에 큐잉 후 즉시 반환.
    // 호출자는 적절한 시점에 cudaStreamSynchronize() 또는 다음 작업의
    // 의존성으로 stream을 사용해야 함.

    cudaError_t launch_normalize_hwc_to_chw(
        const std::uint8_t* in_device,
        float* out_device,
        int width,
        int height,
        const float mean[3],
        const float std[3],
        cudaStream_t stream) {

        // Block 크기: 16x16 = 256 threads. CUDA에서 일반적인 값.
        // (너무 작으면 occupancy 낮고, 너무 크면 register 부담 큼)

        constexpr int BLOCK_DIM = 16;

        const dim3 block(BLOCK_DIM, BLOCK_DIM);
        const dim3 grid(
            (width + BLOCK_DIM - 1) / BLOCK_DIM,
            (height + BLOCK_DIM - 1)/ BLOCK_DIM);

        normalize_hwc_to_chw_kernels<<<grid, block, 0, stream>>>(
            in_device, out_device, width, height,
            mean[0], mean[1], mean[2],
            std[0], std[1], std[2]);

        return cudaGetLastError();
    }
}
