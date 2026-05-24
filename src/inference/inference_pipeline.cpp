#include "inference/inference_pipeline.hpp"

#include <spdlog/spdlog.h>

#include <stdexcept>

namespace edge::inference {
    InferencePipeline::InferencePipeline(const std::string& engine_path):engine_(engine_path) {

        const std::size_t out_bytes = engine_.outputSizeBytes();

        if (cudaMalloc(&d_output_, out_bytes) != cudaSuccess) {
            throw std::runtime_error("InferencePipeline: cudaMalloc for output buffer failed");
        }

        host_output_.resize(out_bytes / sizeof(float));

        if (cudaStreamCreate(&stream_) != cudaSuccess) {
            cudaFree(d_output_);
            throw std::runtime_error("InferencePipeline: cudaStreamCreate failed");
        }

        spdlog::info("InferencePipeline ready (output buffer={} bytes", out_bytes);
    }

    InferencePipeline::~InferencePipeline() {
        if (stream_) cudaStreamDestroy(stream_);
        if (d_output_) cudaFree(d_output_);
    }

    std::vector<Detection> InferencePipeline::run(const float* d_input, int orig_width, int orig_height) {

        engine_.infer(d_input,d_output_,stream_);

        if (cudaStreamSynchronize(stream_) != cudaSuccess) {
            throw std::runtime_error("InferencePipeline::run: stream sync failed");
        }

        if (cudaMemcpy(host_output_.data(), d_output_,
            engine_.outputSizeBytes(),
            cudaMemcpyDeviceToHost) != cudaSuccess) {
            throw std::runtime_error("InferencePipeline::run: D2H memcpy failed");
        }

        return postprocessYolo(host_output_.data(), orig_width, orig_height);
    }
}
