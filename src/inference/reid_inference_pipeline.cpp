#include "inference/reid_inference_pipeline.hpp"

#include <spdlog/spdlog.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace edge::inference {
    namespace {
        void throwIfCudaError(cudaError_t err, const char* what) {
            if (err != cudaSuccess) {
                throw std::runtime_error(std::string("ReIdInferencePipeline: ") + what +
                                         " failed: " + cudaGetErrorString(err));
            }
        }
    }

    ReIdInferencePipeline::ReIdInferencePipeline(const std::string& engine_path)
        : engine_(engine_path) {
        const std::size_t out_bytes = engine_.outputSizeBytes();

        throwIfCudaError(cudaMalloc(&d_output_, out_bytes), "cudaMalloc(output)");
        host_output_.resize(out_bytes / sizeof(float));

        // NonBlocking: 레거시 default stream 과 암묵 동기화 안 함 (헤더 주석 참고)
        const cudaError_t err = cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
        if (err != cudaSuccess) {
            cudaFree(d_output_);
            d_output_ = nullptr;
            throwIfCudaError(err, "cudaStreamCreateWithFlags");
        }
        spdlog::info("ReIdInferencePipeline ready (output buffer={} bytes, non-blocking stream)",
                     out_bytes);
    }

    ReIdInferencePipeline::~ReIdInferencePipeline() {
        if (stream_)   cudaStreamDestroy(stream_);
        if (d_output_) cudaFree(d_output_);
    }

    ReIdEmbedding ReIdInferencePipeline::run(const float* d_input) {
        engine_.infer(d_input, d_output_, stream_);

        // Depth 는 sync 후 동기 cudaMemcpy(= 레거시 default stream) 였지만, 여기선
        // 같은 stream 에 비동기 복사를 이어 큐잉하고 sync 를 한 번만 한다.
        // 출력이 2KB 라 pinned 메모리 없이도 비용은 무시 가능.
        throwIfCudaError(cudaMemcpyAsync(host_output_.data(), d_output_,
                                         engine_.outputSizeBytes(),
                                         cudaMemcpyDeviceToHost, stream_),
                         "cudaMemcpyAsync(D2H)");
        throwIfCudaError(cudaStreamSynchronize(stream_), "cudaStreamSynchronize");

        // L2 정규화 (호스트). 합은 double 로 누적 — 512 항이라 비용 무시, 정밀도 확보.
        double sq = 0.0;
        for (const float v : host_output_) sq += static_cast<double>(v) * v;

        ReIdEmbedding emb;
        emb.raw_norm = static_cast<float>(std::sqrt(sq));
        emb.values.assign(host_output_.begin(), host_output_.end());
        if (emb.raw_norm > ReIdEmbedding::kMinNorm) {
            const float inv = 1.0f / emb.raw_norm;
            for (float& v : emb.values) v *= inv;
        } else {
            // NaN/0 벡터를 정규화하면 NaN 이 퍼진다 -> 원시값 유지, valid()==false 로 표시
            spdlog::warn("ReIdInferencePipeline: degenerate embedding (norm={})", emb.raw_norm);
        }
        return emb;
    }
}