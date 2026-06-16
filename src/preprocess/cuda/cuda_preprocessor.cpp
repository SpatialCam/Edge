#include "preprocess/cuda/cuda_preprocessor.hpp"
#include "preprocess/kernels/normalize.cuh"

#include <cuda_runtime.h>
#include <nppi_geometry_transforms.h>
#include <nppi_data_exchange_and_initialization.h>
#include <spdlog/spdlog.h>

#include <algorithm>

namespace edge::preprocess {
    // ============================================================
    // 에러 체크 매크로
    // ============================================================

    // CUDA API용
#define CUDA_CHECK(call)                                              \
do {                                                              \
cudaError_t err = (call);                                     \
if (err != cudaSuccess) {                                     \
spdlog::error("CUDA error at {}:{}: {} - {}",             \
__FILE__, __LINE__, #call,                            \
cudaGetErrorString(err));                             \
return false;                                             \
}                                                             \
} while (0)

    // NPP API용 — NppStatus는 0이 NPP_SUCCESS, 양수는 경고, 음수는 에러
#define NPP_CHECK(call)                                               \
do {                                                              \
NppStatus st = (call);                                        \
if (st < 0) {                                                 \
spdlog::error("NPP error at {}:{}: {} - status {}",       \
__FILE__, __LINE__, #call, static_cast<int>(st));     \
return false;                                             \
}                                                             \
} while (0)

    namespace {
        // ============================================================
        // 안전한 최대 입력 해상도 (init에서 미리 할당)
        // ============================================================
        // 1920×1080 FHD까지 무재할당으로 처리.
        // 더 큰 해상도는 ensure_input_buffer에서 재할당 트리거.
        constexpr int kInitialMaxWidth  = 1920;
        constexpr int kInitialMaxHeight = 1080;

        constexpr Npp8u kPadValue = 114;

        /**
         * letterbox parameter calculation
         *
         * 원본을 정사각에 비율 유지로 넣을 때
         *  - scale: 축소 비율 (가로 세로 동일)
         *  - new_w, new_h: 축소 후 영상 크기
         *  - pad_x, pad_y: 좌우/상하 패팅 (한쪽씩)
         */
        struct LetterboxParams {
            float scale;
            int new_w, new_h;
            int pad_x, pad_y;
        };

        LetterboxParams computeLetterbox(int src_w, int src_h, int dst_size){
            const float scale = std::min(static_cast<float>(dst_size) / src_w,
            static_cast<float>(dst_size) / src_h);
            const int new_w = static_cast<int>(scale * src_w);
            const int new_h = static_cast<int>(scale * src_h);
            const int pad_x = static_cast<int>(dst_size - new_w)/2;
            const int pad_y = static_cast<int>(dst_size - new_h)/2;
            return {scale, new_w, new_h,pad_x,pad_y};
        }


    }

    CudaPreprocessor::~CudaPreprocessor() {
        if (bgr_input_buffer_) {
            cudaError_t err = cudaFree(bgr_input_buffer_);
            if (err != cudaSuccess) {
                spdlog::warn("cudaFree(bgr_input) failed: {}",
                    cudaGetErrorString(err));
            }
        }

        if (resized_rgb_buffer_) {
            cudaError_t err = cudaFree(resized_rgb_buffer_);
            if (err != cudaSuccess) {
                spdlog::warn("cudaFree(resized_rgb) failed: {}",
                    cudaGetErrorString(err));
            }
        }


        if (output_buffer_) {
            cudaError_t err = cudaFree(output_buffer_);
            if (err != cudaSuccess) {
                spdlog::warn("cudaFree(output) failed: {}",
                             cudaGetErrorString(err));
            }
        }

        if (stream_) {
            cudaError_t err = cudaStreamDestroy(stream_);
            if (err != cudaSuccess) {
                spdlog::warn("cudaStreamDestroy failed: {}",
                             cudaGetErrorString(err));
            }
        }
    }

    bool CudaPreprocessor::init(const PreprocessTarget& target) {
        if (initialized_) {
            spdlog::warn("CudaPreprocessor::init called twice - ignored");
            return true;
        }
        target_ = target;

        // 1. CUDA stream 생성
        CUDA_CHECK(cudaStreamCreate(&stream_));

        // 2. 입력 버퍼 - 미리 안전한 최대 해상도로 할당
        if (!ensure_input_buffer(kInitialMaxWidth, kInitialMaxHeight)) {
            return false;
        }

        // 3. 중간 버퍼: resize + BGR -> RGB 결과
        const std::size_t resized_bytes =
            static_cast<std::size_t>(target_.size) * target_.size * 3;
        CUDA_CHECK(cudaMalloc(&resized_rgb_buffer_, resized_bytes));

        // 4. 출력 버퍼: CHW float
        const std::size_t output_bytes =
            3 * static_cast<std::size_t>(target_.size) * target_.size *
                sizeof(float);
        CUDA_CHECK(cudaMalloc(&output_buffer_, output_bytes));

        const double total_mb = (
            static_cast<std::size_t>(kInitialMaxWidth) * kInitialMaxHeight * 3
            +resized_bytes + output_bytes
            ) / 1024.0 / 1024.0;

        spdlog::info("CudaPreprocessor initialized: "
                 "size={}x{}, ",
                 target_.size, target_.size);
        spdlog::info("  GPU memory: total={:.2f}MB "
                     "(input={:.2f}MB, intermediate={:.2f}MB, output={:.2f}MB)",
                     total_mb,
                     (kInitialMaxWidth * kInitialMaxHeight * 3) / 1024.0 / 1024.0,
                     resized_bytes / 1024.0 / 1024.0,
                     output_bytes  / 1024.0 / 1024.0);

        initialized_ = true;
        return true;
    }

    bool CudaPreprocessor::supports(common::FrameType type) const {
        return type == common::FrameType::CPU_BGR;
    }

    bool CudaPreprocessor::process(const common::FrameHandle& in, PreprocessorOutput& out) {
        if (!initialized_) {
            spdlog::error("CudaPreprocessor::process called before init()");
            return false;
        }
        if (!supports(in.type)) {
            spdlog::error("CudaPreprocessor: unsupported FrameType (expected CPU_BGR)");
            return false;
        }
        if (in.cpu_mat.empty()) {
            spdlog::error("CudaPreprocessor: input cpu_mat is empty");
            return false;
        }

        const int in_w = in.cpu_mat.cols;
        const int in_h = in.cpu_mat.rows;

        if (!in.cpu_mat.isContinuous()) {
            spdlog::error("CudaPreprocessor: input cpu_mat is not continuous");
            return false;
        }

        if (!ensure_input_buffer(in_w, in_h)) {
            return false;
        }

        // ──────────────────────────────────────────────
        // 1. CPU → GPU: 원본 BGR uint8 복사
        // ──────────────────────────────────────────────
        const std::size_t in_bytes =
            static_cast<std::size_t>(in_w) * in_h * 3;

        CUDA_CHECK(cudaMemcpyAsync(
            bgr_input_buffer_,  // dst (GPU)
            in.cpu_mat.data,    // src (CPU)
            in_bytes,
            cudaMemcpyHostToDevice,
            stream_));

        // ──────────────────────────────────────────────
        // 2. NPP resize (BGR uint8)
        // ──────────────────────────────────────────────
        // NPP 좌표 타입:
        //   NppiSize: 이미지 크기 {width, height}
        //   NppiRect: 영역 {x, y, width, height}
        //
        // step (pitch) = 한 행의 바이트 수 = width * channels * sizeof(uint8)
        //   BGR이면 width * 3

        const NppiSize src_size = {in_w, in_h};
        const NppiRect src_roi = {0,0,in_w,in_h};
        const int src_step = in_w * 3;

        // YOLO letterbox resize
        LetterboxParams lb = computeLetterbox(in_w,in_h, target_.size);

        {
            const int dst_step = target_.size * 3;
            // 출력 버퍼 전체를 패팅으로 채우기
            const NppiSize full_size ={target_.size, target_.size};
            const Npp8u pad_bgr[3] = {kPadValue, kPadValue, kPadValue};
            NPP_CHECK(nppiSet_8u_C3R(pad_bgr, resized_rgb_buffer_, dst_step, full_size));

            // 비율 유지 축소
            const NppiSize dst_size_full = {target_.size, target_.size};
            const NppiRect dst_roi = {lb.pad_x,lb.pad_y, lb.new_w, lb.new_h};

            // 중간 버퍼를 임시로 BGR 저장소로 사용 (다음 단계에서 RGB로 덮어씀)
            NPP_CHECK(nppiResize_8u_C3R(
                bgr_input_buffer_,  src_step,
                src_size,                src_roi,
                resized_rgb_buffer_, dst_step,
                dst_size_full,                 dst_roi,
                NPPI_INTER_LINEAR));
        }

        // ──────────────────────────────────────────────
        // 3. NPP BGR → RGB (in-place, channel swap)
        // ──────────────────────────────────────────────
        // NPP의 nppiSwapChannels_8u_C3IR: 같은 버퍼에서 채널 순서 변경
        // [0,1,2] → [2,1,0]로 매핑 (BGR → RGB)
        {
            const int order_bgr2rgb[3] = {2, 1, 0};
            const NppiSize dst_size = {target_.size, target_.size};
            const int dst_step = target_.size * 3;

            NPP_CHECK(nppiSwapChannels_8u_C3IR(
                resized_rgb_buffer_, dst_step,
                dst_size, order_bgr2rgb));
        }

        // ──────────────────────────────────────────────
        // 4. CUDA 커널: normalize + HWC → CHW
        // ──────────────────────────────────────────────
        CUDA_CHECK(kernels::launch_normalize_hwc_to_chw(
            resized_rgb_buffer_,
            output_buffer_,
            target_.size, target_.size,
            target_.mean,
            target_.std,
            stream_));



        // ──────────────────────────────────────────────
        // 5. Stream sync — 모든 작업 완료 대기
        // ──────────────────────────────────────────────
        // 호출자가 결과를 바로 사용할 거라 가정.
        // 향후 inference 모듈이 같은 stream 쓰면 sync 생략 가능.
        CUDA_CHECK(cudaStreamSynchronize(stream_));

        out.tensor     = output_buffer_;
        out.frame_id        = in.frame_id;
        out.timestamp_ns    = in.timestamp_ns;
        out.original_frame  = in.cpu_mat;
        out.scale      = lb.scale;
        out.pad_x      = lb.pad_x;
        out.pad_y      = lb.pad_y;
        return true;
    }

    // ============================================================
    // ensure_input_buffer: 입력 버퍼 동적 재할당
    // ============================================================
    bool CudaPreprocessor::ensure_input_buffer(int width, int height) {
        if (width <= allocated_input_width_ &&
            height <= allocated_input_height_) {
            return true;
        }

        spdlog::info("CudaPreprocessor: resizing input buffer "
            "{}x{} -> {}x{}",
            allocated_input_width_, allocated_input_height_, width, height);

        if (bgr_input_buffer_) {
            CUDA_CHECK(cudaFree(bgr_input_buffer_));
            bgr_input_buffer_ = nullptr;
        }

        const std::size_t bytes =
            static_cast<std::size_t>(width) * height * 3;
        CUDA_CHECK(cudaMalloc(&bgr_input_buffer_, bytes));
        allocated_input_width_ = width;
        allocated_input_height_ = height;
        return true;
    }
}
