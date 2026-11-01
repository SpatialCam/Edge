#include "inference/trt_reid_engine.hpp"

#include <NvInfer.h>
#include <spdlog/spdlog.h>

#include <fstream>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

namespace edge::inference {
    namespace {
        // ONNX export 시 고정한 텐서 이름 (export_reid_onnx.py input_names/output_names)
        constexpr const char* kInputName = "input";
        constexpr const char* kOutputName = "embedding";

        /**
         * TensorRT ILogger -> spdlog 라우팅.
         * trt_yolo_engine.cpp / trt_depth_engine.cpp 와 동일한 구현 (익명 namespace,
         * TU 별 내부 링키지라 링크 충돌 없음). 이것으로 세 번째 복사본 ->
         * 공용 trt_common 추출 후보 (별도 정리 커밋으로).
         */
        class TrtLogger : public nvinfer1::ILogger {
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

        std::vector<char> readEngineFile(const std::string& path) {
            std::ifstream file(path, std::ios::binary | std::ios::ate);
            if (!file) {
                throw std::runtime_error("TrtReIdEngine: cannot open engine file: " + path);
            }
            const std::streamsize size = file.tellg();
            file.seekg(0, std::ios::beg);

            std::vector<char> buffer(static_cast<std::size_t>(size));
            if (!file.read(buffer.data(), size)) {
                throw std::runtime_error("TrtReIdEngine: failed to read engine file: " + path);
            }
            return buffer;
        }

        std::string dimsToString(const nvinfer1::Dims& dims) {
            std::string s = "[";
            for (int d = 0; d < dims.nbDims; ++d) {
                s += std::to_string(dims.d[d]);
                if (d < dims.nbDims - 1) s += ", ";
            }
            return s + "]";
        }

        // 엔진 텐서가 기대 shape 와 정확히 같은지 (정적 shape 계약)
        bool dimsEqual(const nvinfer1::Dims& dims, std::initializer_list<long long> expect) {
            if (dims.nbDims != static_cast<int>(expect.size())) return false;
            int i = 0;
            for (const long long e : expect) {
                if (dims.d[i++] != e) return false;
            }
            return true;
        }
    }

    TrtReIdEngine::TrtReIdEngine(const std::string& engine_path) {
        spdlog::info("TrtReIdEngine: loading engine from {}", engine_path);

        const std::vector<char> engine_data = readEngineFile(engine_path);
        spdlog::debug("TrtReIdEngine: engine file size = {} bytes", engine_data.size());

        // logger 는 runtime 보다 오래 살아야 하므로 멤버로 보관 (선언 순서 = 해제 역순)
        logger_ = std::make_unique<TrtLogger>();

        runtime_.reset(nvinfer1::createInferRuntime(*logger_));
        if (!runtime_) {
            throw std::runtime_error("TrtReIdEngine: failed to create IRuntime");
        }

        engine_.reset(runtime_->deserializeCudaEngine(engine_data.data(), engine_data.size()));
        if (!engine_) {
            throw std::runtime_error("TrtReIdEngine: failed to deserialize engine. "
                "GPU architecture mismatch? Engine must be built on this device.");
        }

        context_.reset(engine_->createExecutionContext());
        if (!context_) {
            throw std::runtime_error("TrtReIdEngine: failed to create execution context");
        }

        // ===== IO 계약 검증: 이름 + shape + dtype =====
        // Depth/YOLO 엔진은 이름만 확인했지만, 여기선 shape/dtype 까지 본다.
        // INPUT_BYTES/OUTPUT_BYTES 상수로 호출자가 버퍼를 잡으므로, 다른 arch 나
        // --inputIOFormats=fp16 으로 빌드된 엔진이 들어오면 범위 밖 쓰기가 된다.
        // 그걸 첫 infer() 가 아니라 생성 시점에 막는다.
        const int num_io = engine_->getNbIOTensors();
        if (num_io != 2) {
            throw std::runtime_error(
                "TrtReIdEngine: expected 2 IO tensors, got " + std::to_string(num_io));
        }

        bool has_input = false;
        bool has_output = false;
        for (int i = 0; i < num_io; ++i) {
            const char* name = engine_->getIOTensorName(i);
            const nvinfer1::Dims dims = engine_->getTensorShape(name);
            const bool is_input =
                engine_->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT;
            const bool is_float =
                engine_->getTensorDataType(name) == nvinfer1::DataType::kFLOAT;

            spdlog::debug("TrtReIdEngine: tensor[{}] '{}' {} shape={} fp32={}",
                          i, name, is_input ? "INPUT" : "OUTPUT", dimsToString(dims), is_float);

            const std::string n(name);
            if (is_input && n == kInputName) {
                if (!dimsEqual(dims, {1, INPUT_C, INPUT_H, INPUT_W}) || !is_float) {
                    throw std::runtime_error("TrtReIdEngine: input '" + n + "' must be FP32 "
                        "[1, 3, 256, 128], got " + dimsToString(dims));
                }
                has_input = true;
            }
            if (!is_input && n == kOutputName) {
                if (!dimsEqual(dims, {1, FEATURE_DIM}) || !is_float) {
                    throw std::runtime_error("TrtReIdEngine: output '" + n + "' must be FP32 "
                        "[1, 512], got " + dimsToString(dims));
                }
                has_output = true;
            }
        }
        if (!has_input) {
            throw std::runtime_error("TrtReIdEngine: input tensor 'input' not found in engine");
        }
        if (!has_output) {
            throw std::runtime_error("TrtReIdEngine: output tensor 'embedding' not found in engine");
        }
        // ===== 검증 끝 =====

        spdlog::info("TrtReIdEngine: engine loaded (input={} bytes, output={} bytes)",
                     inputSizeBytes(), outputSizeBytes());
    }

    TrtReIdEngine::~TrtReIdEngine() = default;

    void TrtReIdEngine::infer(const void* d_input, void* d_output, cudaStream_t stream) {
        if (!context_->setTensorAddress(kInputName, const_cast<void*>(d_input))) {
            throw std::runtime_error("TrtReIdEngine::infer: failed to bind input 'input'");
        }
        if (!context_->setTensorAddress(kOutputName, d_output)) {
            throw std::runtime_error("TrtReIdEngine::infer: failed to bind output 'embedding'");
        }
        // stream 에 큐잉만 하고 즉시 반환. 완료 대기는 호출자 책임.
        if (!context_->enqueueV3(stream)) {
            throw std::runtime_error("TrtReIdEngine::infer: enqueueV3 failed");
        }
    }
}