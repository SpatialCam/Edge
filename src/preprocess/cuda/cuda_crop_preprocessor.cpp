#include "preprocess/cuda/cuda_crop_preprocessor.hpp"
#include "preprocess/kernels/normalize.cuh"

#include <nppi_data_exchange_and_initialization.h>
#include <nppi_geometry_transforms.h>
#include <spdlog/spdlog.h>

#include <stdexcept>
#include <string>

namespace edge::preprocess {
    struct CudaCropPreprocessor::NppCtxStorage {
        NppStreamContext ctx{};
    };

    namespace {
        // 1920x1080 ROI 까지 재할당 없이 처리 (CudaPreprocessor 의 초기 최대치와 같음).
        // 박스는 보통 프레임보다 훨씬 작지만, 첫 crop 에서 cudaMalloc 이 일어나지
        // 않도록 생성 시 미리 잡는다 (orchestrator 지연 꼬리 방지). ~6MB.
        constexpr std::size_t kInitialCropBytes = 1920ULL * 1080ULL * 3ULL;

        void throwIfCuda(cudaError_t err, const char* what) {
            if (err != cudaSuccess) {
                throw std::runtime_error(std::string("CudaCropPreprocessor: ") + what +
                                         " failed: " + cudaGetErrorString(err));
            }
        }

        void throwIfNpp(NppStatus st, const char* what) {
            // NPP: 0 = 성공, 양수 = 경고, 음수 = 오류 (CudaPreprocessor 의 NPP_CHECK 와 같은 기준)
            if (st < 0) {
                throw std::runtime_error(std::string("CudaCropPreprocessor: ") + what +
                                         " failed: NppStatus " + std::to_string(static_cast<int>(st)));
            }
        }

        // NppStreamContext 를 장치 속성으로 채운다.
        void fillNppContext(NppStreamContext& c, cudaStream_t stream) {
            int dev = 0;
            throwIfCuda(cudaGetDevice(&dev), "cudaGetDevice");
            cudaDeviceProp prop{};
            throwIfCuda(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
            unsigned int flags = 0;
            throwIfCuda(cudaStreamGetFlags(stream, &flags), "cudaStreamGetFlags");

            c.hStream = stream;
            c.nCudaDeviceId = dev;
            c.nMultiProcessorCount = prop.multiProcessorCount;
            c.nMaxThreadsPerMultiProcessor = prop.maxThreadsPerMultiProcessor;
            c.nMaxThreadsPerBlock = prop.maxThreadsPerBlock;
            c.nSharedMemPerBlock = prop.sharedMemPerBlock;
            c.nCudaDevAttrComputeCapabilityMajor = prop.major;
            c.nCudaDevAttrComputeCapabilityMinor = prop.minor;
            c.nStreamFlags = flags;
        }
    }

    CudaCropPreprocessor::CudaCropPreprocessor(const CropTarget& target)
        : target_(target), npp_ctx_(std::make_unique<NppCtxStorage>()) {
        if (target_.width <= 0 || target_.height <= 0) {
            throw std::runtime_error("CudaCropPreprocessor: invalid target size");
        }
        // 생성자가 중간에 throw 하면 소멸자가 안 불리므로, 실패 시 직접 정리한다.
        try {
            throwIfCuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking),
                        "cudaStreamCreateWithFlags");
            fillNppContext(npp_ctx_->ctx, stream_);

            ensureCropBuffer(kInitialCropBytes);
            const std::size_t resized_bytes =
                static_cast<std::size_t>(target_.width) * target_.height * 3;
            throwIfCuda(cudaMalloc(&d_resized_, resized_bytes), "cudaMalloc(resized)");
            throwIfCuda(cudaMalloc(&d_output_, outputSizeBytes()), "cudaMalloc(output)");
        }
        catch (...) {
            if (d_output_)   cudaFree(d_output_);
            if (d_resized_)  cudaFree(d_resized_);
            if (d_crop_bgr_) cudaFree(d_crop_bgr_);
            if (stream_)     cudaStreamDestroy(stream_);
            throw;
        }

        spdlog::info("CudaCropPreprocessor ready: {}x{} (WxH, stretch), sm_{}{}, "
                     "GPU memory={:.2f}MB (crop={:.2f}, resized={:.2f}, output={:.2f})",
                     target_.width, target_.height,
                     npp_ctx_->ctx.nCudaDevAttrComputeCapabilityMajor,
                     npp_ctx_->ctx.nCudaDevAttrComputeCapabilityMinor,
                     static_cast<double>(crop_capacity_ +
                         static_cast<std::size_t>(target_.width) * target_.height * 3 +
                         outputSizeBytes()) / 1048576.0,
                     static_cast<double>(crop_capacity_) / 1048576.0,
                     static_cast<double>(target_.width * target_.height * 3) / 1048576.0,
                     static_cast<double>(outputSizeBytes()) / 1048576.0);
    }

    CudaCropPreprocessor::~CudaCropPreprocessor() {
        if (d_output_)   cudaFree(d_output_);
        if (d_resized_)  cudaFree(d_resized_);
        if (d_crop_bgr_) cudaFree(d_crop_bgr_);
        if (stream_)     cudaStreamDestroy(stream_);
    }

    void CudaCropPreprocessor::ensureCropBuffer(std::size_t bytes) {
        if (bytes <= crop_capacity_) return;
        if (d_crop_bgr_) {
            // 이전 crop 의 복사/커널이 이 버퍼를 아직 쓰고 있을 수 있다 -> 먼저 대기.
            throwIfCuda(cudaStreamSynchronize(stream_), "cudaStreamSynchronize(realloc)");
            throwIfCuda(cudaFree(d_crop_bgr_), "cudaFree(crop)");
            d_crop_bgr_ = nullptr;
            crop_capacity_ = 0;
            spdlog::info("CudaCropPreprocessor: growing crop buffer to {} bytes", bytes);
        }
        throwIfCuda(cudaMalloc(&d_crop_bgr_, bytes), "cudaMalloc(crop)");
        crop_capacity_ = bytes;
    }

    const float* CudaCropPreprocessor::crop(const cv::Mat& frame_bgr, const cv::Rect& box) {
        if (frame_bgr.empty() || frame_bgr.type() != CV_8UC3) {
            throw std::runtime_error("CudaCropPreprocessor::crop: frame must be non-empty CV_8UC3");
        }

        // ---- 1) 박스를 프레임 안으로 clamp ----
        // YOLO 후처리가 이미 clamp 하지만, 다른 호출자(테스트 도구, 이후 Lost 트랙 재검증)를
        // 위해 여기서도 보장한다. 교집합 연산자 & 는 겹침이 없으면 빈 Rect.
        const cv::Rect roi = box & cv::Rect(0, 0, frame_bgr.cols, frame_bgr.rows);
        last_roi_ = roi;
        if (roi.width < kMinSide || roi.height < kMinSide) {
            spdlog::debug("CudaCropPreprocessor: box ({},{} {}x{}) -> roi {}x{} too small, skipped",
                          box.x, box.y, box.width, box.height, roi.width, roi.height);
            return nullptr;
        }

        // ---- 2) ROI 만 H2D (2D 복사) ----
        // src pitch = frame.step (원본 한 행 바이트), dst pitch = roi.width*3 (빽빽하게).
        // 프레임 전체(720p 2.7MB)가 아니라 박스 영역만 옮긴다. continuous 아닌 Mat(ROI view)도 OK.
        const std::size_t row_bytes = static_cast<std::size_t>(roi.width) * 3;
        ensureCropBuffer(row_bytes * static_cast<std::size_t>(roi.height));
        throwIfCuda(cudaMemcpy2DAsync(d_crop_bgr_, row_bytes,
                                      frame_bgr.ptr<std::uint8_t>(roi.y) + roi.x * 3,
                                      frame_bgr.step[0],
                                      row_bytes, static_cast<std::size_t>(roi.height),
                                      cudaMemcpyHostToDevice, stream_),
                    "cudaMemcpy2DAsync(H2D roi)");

        // ---- 3) NPP stretch resize (비율 무시) ----
        // letterbox 와 달리 dst ROI = dst 전체. torchreid Resize((256,128)) 과 같은 기하.
        // NppiSize/NppiRect 는 {width, height} 순서 — H=256, W=128 을 뒤집지 말 것.
        const NppiSize src_size{roi.width, roi.height};
        const NppiRect src_rect{0, 0, roi.width, roi.height};
        const NppiSize dst_size{target_.width, target_.height};
        const NppiRect dst_rect{0, 0, target_.width, target_.height};
        const int dst_step = target_.width * 3;
        throwIfNpp(nppiResize_8u_C3R_Ctx(d_crop_bgr_, static_cast<int>(row_bytes), src_size, src_rect,
                                         d_resized_, dst_step, dst_size, dst_rect,
                                         NPPI_INTER_LINEAR, npp_ctx_->ctx),
                   "nppiResize_8u_C3R_Ctx");

        // ---- 4) BGR -> RGB (in-place) ----
        const int order_bgr2rgb[3] = {2, 1, 0};
        throwIfNpp(nppiSwapChannels_8u_C3IR_Ctx(d_resized_, dst_step, dst_size, order_bgr2rgb,
                                                npp_ctx_->ctx),
                   "nppiSwapChannels_8u_C3IR_Ctx");

        // ---- 5) normalize + HWC -> CHW (CudaPreprocessor 와 같은 커널, 비정사각 OK) ----
        throwIfCuda(kernels::launch_normalize_hwc_to_chw(d_resized_, d_output_,
                                                         target_.width, target_.height,
                                                         target_.mean, target_.std, stream_),
                    "launch_normalize_hwc_to_chw");

        // ---- 6) 완료 대기 ----
        // 소비자(ReIdInferencePipeline)는 다른 stream 이라 여기서 끝내 둔다
        // (ReIdInferencePipeline 헤더의 "생산자가 sync" 계약).
        throwIfCuda(cudaStreamSynchronize(stream_), "cudaStreamSynchronize");
        return d_output_;
    }
}