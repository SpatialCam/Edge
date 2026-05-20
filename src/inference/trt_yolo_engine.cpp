#include <inference/trt_yolo_engine.hpp>

#include <NvInfer.h>
#include <spdlog/spdlog.h>

#include <stdexcept>

namespace edge::inference {
namespace {
    /**
     * TensorRT 의 ILogger 콜백 구현체.
     *
     * 목적:
     *   - TRT 내부 메시지를 spdlog 로 라우팅
     *   - severity 별 로그 레벨 매핑
     *
     * 제약:
     *   - log() 는 noexcept 보장 (부모 인터페이스가 강제)
     *   - 예외 던지면 std::terminate 호출됨
     */
    class TrtLogger: public nvinfer1::ILogger {
    public:
        void log(Severity severity, const char* msg) noexcept override {
            switch (severity) {
                case Severity::kINTERNAL_ERROR:
                case Severity::kERROR:
                    spdlog::error("[TRT] {}", msg);
                    break;
                case Severity::kWARNING:
                    spdlog::warn("[TRT] {}", msg);
                    break;
                case Severity::kINFO:
                    spdlog::info("[TRT] {}", msg);
                    break;
                case Severity::kVERBOSE:
                    spdlog::trace("[TRT] {}", msg);
            }
        }
    };
}

TrtYoloEngine::TrtYoloEngine(const std::string& engine_path) {

}

TrtYoloEngine::~TrtYoloEngine() = default;

void TrtYoloEngine::infer(const void* d_input, void* d_output, cudaStream_t stream) {
}
}
