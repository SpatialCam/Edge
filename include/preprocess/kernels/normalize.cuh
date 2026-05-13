#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace edge::preprocess::kernels {
    /**
     * RGB uint8 (HWC) → float (CHW) + per-channel normalize.
     *
     * 입력 in_device:  (height, width, 3) uint8, GPU device memory
     * 출력 out_device: (3, height, width) float, GPU device memory
     *
     * 수식: out[c, y, x] = (in[y, x, c] - mean[c]) / std[c]
     *
     * @param mean   [R, G, B] 채널별 평균
     * @param std    [R, G, B] 채널별 표준편차
     * @param stream CUDA stream (기본 stream은 0)
     *
     * @return cudaSuccess 또는 launch 에러. 실제 실행 결과는 stream sync 후 별도 확인.
     *
     * @note 비동기 호출. 호출 후 즉시 반환하고, 실제 연산은 stream에서 진행.
     *       out_device를 읽기 전에 cudaStreamSynchronize(stream) 또는
     *       의존성 있는 다음 CUDA 작업을 같은 stream에 큐잉해야 함.
     */
    cudaError_t launch_normalize_hwc_to_chw(
        const std::uint8_t* in_device,
        float* out_device,
        int width,
        int height,
        const float mean[3],
        const float std[3],
        cudaStream_t stream = 0);
}