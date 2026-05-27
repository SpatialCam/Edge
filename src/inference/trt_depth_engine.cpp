#include "inference/trt_depth_engine.hpp"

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
         *
         * 참고:
         *   - trt_yolo_engine.cpp 와 동일한 구현. 익명 namespace 라 TU 마다
         *     별도 복사본(내부 링키지) → 링크 충돌 없음. 모델이 늘어나면
         *     공용 trt_common 으로 추출 고려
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
                throw std::runtime_error("TrtDepthEngine: cannot open engine file: " + path);
            }

            const std::streamsize size = file.tellg();
            file.seekg(0, std::ios::beg);

            std::vector<char> buffer(size);
            if (!file.read(buffer.data(), size)) {
                throw std::runtime_error("TrtDepthEngine: failed to read engine file" + path);
            }
            return buffer;
        }
    }

    TrtDepthEngine::TrtDepthEngine(const std::string& engine_path) {
        spdlog::info("TrtDepthEngine: loading engine from {}", engine_path);

        const std::vector<char> engine_data = readEngineFile(engine_path);
        spdlog::debug("TrtDepthEngine: engine file size = {} bytes", engine_data.size());

        // logger 생성 - runtime 보다 오래 살아야 하므로 멤버로 보관
        logger_ = std::make_unique<TrtLogger>();

        // IRuntime 생성 - 직렬화 엔진을 역직렬화하는 진입점
        runtime_.reset(nvinfer1::createInferRuntime(*logger_));
        if (!runtime_) {
            throw std::runtime_error("TrtDepthEngine: failed to create IRuntime");
        }

        // ICudaEngine 역직렬화 - 모델 본체. weight + 최적화된 kernel 포함
        engine_.reset(runtime_->deserializeCudaEngine(
            engine_data.data(), engine_data.size()));
        if (!engine_) {
            throw std::runtime_error("TrtDepthEngine: failed to deserialize engine. "
                "GPU architecture mismatch? Engine must be built on this device.");
        }

        // IExecutionContext 생성 - 실제 추론 실행 단위
        context_.reset(engine_->createExecutionContext());
        if (!context_) {
            throw std::runtime_error("TrtDepthEngine: failed to create execution context");
        }

        spdlog::info("TrtDepthEngine: engine loaded successfully"
            "(input={} bytes, output={} bytes", inputSizeBytes(), outputSizeBytes());

        // ===== 바인딩 검증: 엔진이 기대한 입출력 텐서를 갖는지 확인 =====
        // ONNX 재export 나 잘못된 engine 으로 인한 불일치를 생성 시점에 차단한다.
        const int num_io = engine_->getNbIOTensors();
        if (num_io != 2) {
            throw std::runtime_error(
                "TrtDepthEngine: expected 2 IO tensors, got " +
                std::to_string(num_io));
        }

        bool has_input = false;
        bool has_output = false;
        for (int i = 0; i < num_io; ++i) {
            const char* name = engine_->getIOTensorName(i);
            const nvinfer1::Dims dims = engine_->getTensorShape(name);
            const bool is_input =
                engine_->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT;

            std::string shape_str = "[";
            for (int d = 0; d < dims.nbDims; ++d) {
                shape_str += std::to_string(dims.d[d]);
                if (d < dims.nbDims - 1) shape_str += ", ";
            }
            shape_str += "]";
            spdlog::debug("TrtDepthEngine: tensor[{}] '{}' {} shape={}",
                          i, name, is_input ? "INPUT" : "OUTPUT", shape_str);

            if (is_input && std::string(name) == "input")  has_input = true;
            if (!is_input && std::string(name) == "depth") has_output = true;
        }

        if (!has_input) {
            throw std::runtime_error(
                "TrtDepthEngine: input tensor 'input' not found in engine");
        }
        if (!has_output) {
            throw std::runtime_error(
                "TrtDepthEngine: output tensor 'depth' not found in engine");
        }
        // ===== 검증 끝 =====
    }

    TrtDepthEngine::~TrtDepthEngine() = default;

    void TrtDepthEngine::infer(const void* d_input, void* d_output, cudaStream_t stream) {
        if (!context_->setTensorAddress("input", const_cast<void*>(d_input))) {
            throw std::runtime_error("TrtDepthEngine::infer: failed to bind input 'input'");
        }
        if (!context_->setTensorAddress("output", d_output)) {
            throw std::runtime_error("TrtDepthEngine::infer: failed to bind output 'depth'");
        }

        // 추로늘 stream에 큐잉
        // enqueueV3는 stream에 작업만 등록하고 즉시 반환
        // GPU 작업 완료를 기다리지 않음 - 호출자가 cudaStreamSynchronize 책임
        if (!context_->enqueueV3(stream)) {
            throw std::runtime_error("TrtDepthEngine::infer: enqueueV3 failed");
        }
    }

    std::size_t TrtDepthEngine::inputSizeBytes() const {
    }

    std::size_t TrtDepthEngine::outputSizeBytes() const {
    }
}
