#include "inference/depth_inference_pipeline.hpp"

#include <spdlog/spdlog.h>

#include <stdexcept>

namespace edge::inference {
    DepthInferencePipeline::DepthInferencePipeline(const std::string& engine_path): engine_(engine_path) {
        const std::size_t out_bytes = engine_.outputSizeBytes();

        if(cudaMalloc(&d_output_, out_bytes) != cudaSuccess) {
            throw std::runtime_error("DepthInferencePipeline: cudaMalloc for output buffer failed");
        }

        host_output_.resize(out_bytes / sizeof(float));

        if (cudaStreamCreate(&stream_) != cudaSuccess) {
            cudaFree(d_output_);
            throw std::runtime_error("DepthInferencePipeline: cudaStreamCreate failed");
        }
        spdlog::info("DepthInferencePipeline ready (output buffer={} bytes)",  out_bytes);
    }

    DepthInferencePipeline::~DepthInferencePipeline() {
        if (stream_)    cudaStreamDestroy( stream_ );
        if (d_output_)  cudaFree(d_output_);
    }

    cv::Mat DepthInferencePipeline::run(const float* d_input) {
        engine_.infer(d_input, d_output_, stream_);

        if (cudaStreamSynchronize(stream_) != cudaSuccess) {
            throw std::runtime_error("DepthInferencePipeline::run stream sync failed");
        }

        if (cudaMemcpy(host_output_.data(), d_output_,
            engine_.outputSizeBytes(), cudaMemcpyDeviceToHost) != cudaSuccess) {
            throw std::runtime_error("DepthInferencePipeline::run D2H memcpy failed");
        }

        // host_output_ 을 view 한 임시 Mat -> clone으로 deep copy 반환
        // host_output_ 은 다음 run()에서 덮어쓰이므로, caller가
        // detection_queue 를 통해 비동기로 들고 있을 수 있게 deep copy
        const int h = TrtDepthEngine::OUTPUT_H;
        const int w = TrtDepthEngine::OUTPUT_W;
        return cv::Mat(h, w, CV_32FC1, host_output_.data()).clone();
    }

}
