#include "preprocess/cpu/cpu_preprocessor.hpp"

#include <opencv2/imgproc.hpp>
#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <algorithm>

namespace edge::preprocess {
    // ========================================================================
    // CUDA 에러 체크 매크로
    // ========================================================================
    // 실패 시 로그 남기고 false 반환. process()/init() 안에서만 사용.
    // (소멸자에선 못 씀 — 반환값 없으므로 별도 처리)
#define CUDA_CHECK(call)                                              \
        do {                                                          \
            cudaError_t err = (call);                                 \
            if (err != cudaSuccess) {                                 \
              spdlog::error("CUDA error at {}:{}: {} - {}",           \
                __FILE__, __LINE__, #call,                            \
                cudaGetErrorString(err));                             \
            return false;                                             \
        }                                                             \
    } while (0)

namespace {
        // ========================================================================
        // 단일 모델용 전처리 핵심 로직
        // ========================================================================
        // yolo/depth 두 번 호출됨. 차이는 입력 크기와 normalize 파라미터만.
        //
        // 입력: BGR uint8 cv::Mat (원본 해상도)
        // 출력: host_buffer (3 * size * size float, CHW, RGB 순서)
        //
        // 단계:
        //   1. resize: original → (size x size)
        //   2. BGR → RGB 변환
        //   3. normalize + HWC → CHW pixel-by-pixel 루프
    void preprocess_single(const cv::Mat& bgr_input,
                            int size,
                            const float mean[3],
                            const float std[3],
                            std::vector<float>& host_buffer) {

        // 1. resize
        cv::Mat resized;
        cv::resize(bgr_input, resized, cv::Size(size, size), 0, 0, cv::INTER_LINEAR);

        // 2. BGR -> RGB
        cv::Mat rgb;
        cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);

        // 3. Normalize + HWC → CHW
        //
        // 입력 레이아웃 (rgb): H × W × 3
        //   픽셀 (y, x)의 R = rgb.data[(y*W + x)*3 + 0]
        //                G = rgb.data[(y*W + x)*3 + 1]
        //                B = rgb.data[(y*W + x)*3 + 2]
        //
        // 출력 레이아웃 (host_buffer): 3 × H × W (CHW)
        //   채널 c의 픽셀 (y, x) = host_buffer[c*H*W + y*W + x]
        //
        // 변환식:
        //   host_buffer[c*H*W + y*W + x] = (rgb[y][x][c] - mean[c]) / std[c]

        const int hw = size * size;
        const auto* src = rgb.ptr<std::uint8_t>(0);

        for (int y = 0; y < size; ++y) {
            for (int x = 0; x < size; ++x) {
                const int hwc_idx = (y * size + x) * 3;
                const int chw_yx = y * size + x;

                for (int c=0; c<3; ++c) {
                    const float pixel =- static_cast<float>(src[hwc_idx + c]);
                    host_buffer[c * hw + chw_yx] = (pixel - mean[c]) / std[c];
                }
            }
        }
    }
}

CpuPreprocessor::~CpuPreprocessor() {
    if (yolo_device_buffer_) {
        cudaError_t err = cudaFree(yolo_device_buffer_);
        if (err != cudaSuccess) {
            spdlog::warn("cudaFree(yolo) failed: {}", cudaGetErrorString(err));
        }
    }
    if (depth_device_buffer_){
        cudaError_t err = cudaFree(depth_device_buffer_);
        if (err != cudaSuccess) {
            spdlog::warn("cudaFree(depth) failed: {}", cudaGetErrorString(err));
        }
}

}

bool CpuPreprocessor::init(const PreprocessorConfig& config) {
    if (initialized_) {
        spdlog::warn("CpuPreprocessor::init called twice - ignored");
        return true;
    }
    config_ = config;

    const std::size_t yolo_elems = 3 * config_.yolo_size * config_.yolo_size;
    const std::size_t depth_elems = 3 * config_.depth_size * config_.depth_size;
    yolo_host_buffer_.resize(yolo_elems);
    depth_host_buffer_.resize(depth_elems);

    const std::size_t yolo_bytes = yolo_elems * sizeof(float);
    const std::size_t depth_bytes = depth_elems * sizeof(float);
    CUDA_CHECK(cudaMalloc(&yolo_device_buffer_, yolo_bytes));
    CUDA_CHECK(cudaMalloc(&depth_device_buffer_, depth_bytes));

    spdlog::info("CpuPreprocessor initialized: yolo={}x{}, depth={}x{}",
        config_.yolo_size, config_.yolo_size, config_.depth_size, config_.depth_size);
    spdlog::info("GPU memory: yolo={:.2f}MB, depth={:.2f}MB",
        yolo_bytes/1024.0/1024.0, depth_bytes/1024.0/1024.0);
    initialized_ = true;
    return true;
}

bool CpuPreprocessor::supports(common::FrameType type) const {
    return type == common::FrameType::CPU_BGR;
}

bool CpuPreprocessor::process(const common::FrameHandle& in, PreprocessorOutput& out) {
    if (!initialized_) {
        spdlog::error("CpuPreprocessor::process called before init()");
        return false;
    }

    if (!supports(in.type)) {
        spdlog::error("CpuPreprocessor: not support frame type (expected CPU_BGR");
        return false;
    }

    if (in.cpu_mat.empty()) {
        spdlog::error("CpuPreprocessor: input cpu_mat is empty");
        return false;
    }

    // --- YOLO 전처리 ---
    preprocess_single(in.cpu_mat,
                        config_.yolo_size,
                        config_.yolo_mean,
                        config_.yolo_std,
                        yolo_host_buffer_);

    const std::size_t yolo_bytes = yolo_host_buffer_.size() * sizeof(float);
    CUDA_CHECK(cudaMemcpy(yolo_device_buffer_,
                            yolo_host_buffer_.data(),
                            yolo_bytes,
                            cudaMemcpyHostToDevice));

    // --- Depth 전처리 ---
    preprocess_single(in.cpu_mat,
                        config_.depth_size,
                        config_.depth_mean,
                        config_.depth_std,
                        depth_host_buffer_);

    const std::size_t depth_bytes = depth_host_buffer_.size() * sizeof(float);
    CUDA_CHECK(cudaMemcpy(depth_device_buffer_,
                        depth_host_buffer_.data(),
                        depth_bytes,
                        cudaMemcpyHostToDevice));

    // --- 결과 채우기 ---
    out.yolo_tensor = yolo_device_buffer_;
    out.depth_tensor = depth_device_buffer_;
    out.frame_id = in.frame_id;
    out.timestamp_ns = in.timestamp_ns;

    return true;
}
}
