#include <inference/trt_yolo_engine.hpp>

#include <NvInfer.h>
#include <spdlog/spdlog.h>

#include <fstream>
#include <stdexcept>
#include <vector>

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

    /**
     * 디스크의 engine 파일을 바이트 버퍼로 읽음
     * @param path engine 파일 경로
     * @return 파일 내용 전체 (바이너리)
     * @throws std::runtime_error 파일 열기 실패
     */
    std::vector<char> readEngineFile(const std::string& path) {
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file) {
            throw std::runtime_error("TrtYoloEngine: cannot open engine file: " + path);
        }

        const std::streamsize size = file.tellg();
        file.seekg(0, std::ios::beg);

        std::vector<char> buffer(size);
        if (!file.read(buffer.data(), size)) {
            throw std::runtime_error("TrtYoloEngine: failed to read engine file" + path);
        }
        return buffer;
    }
}

TrtYoloEngine::TrtYoloEngine(const std::string& engine_path) {
    spdlog::info("TrtYoloEngine: loading engine from {}", engine_path);

    const std::vector<char> engine_data = readEngineFile(engine_path);
    spdlog::debug("TrtYoloEngine: engine file size = {} bytes", engine_data.size());

    // logger 생성 - runtime 보다 오래 살아야 하므로 멤버로 보관
    logger_ = std::make_unique<TrtLogger>();

    // IRuntime 생성 - 직렬화 엔진을 역직렬화하는 진입점
    runtime_.reset(nvinfer1::createInferRuntime(*logger_));
    if (!runtime_) {
        throw std::runtime_error("TrtYoloEngine: failed to create Iruntime");
    }

    // ICudaEngine 역직렬화 - 모델 본체. weight + 최적화된 kernel 포함
    engine_.reset(runtime_->deserializeCudaEngine(
        engine_data.data(), engine_data.size()));
    if (!engine_) {
        throw std::runtime_error("TrtYoloEngine: failed to deserialize engine. "
            "GPU architecture mismatch? Engine must be built on this device.");
    }

    // IExecutionContext 생성 - 실제 추론 실행 단위
    context_.reset(engine_->createExecutionContext());
    if (!context_) {
        throw std::runtime_error("TrtYoloEngine: failed to create execution context");
    }

    spdlog::info("TrtYoloEngine: engine loaded successfully "
                 "(input={} bytes, output={} bytes)",
                 inputSizeBytes(), outputSizeBytes());
}

TrtYoloEngine::~TrtYoloEngine() = default;

void TrtYoloEngine::infer(const void* d_input, void* d_output, cudaStream_t stream) {
}
}
