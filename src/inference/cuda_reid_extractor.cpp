#include "inference/cuda_reid_extractor.hpp"
#include "inference/reid_inference_pipeline.hpp"
#include "preprocess/cuda/cuda_crop_preprocessor.hpp"

#include <spdlog/spdlog.h>

#include <stdexcept>

namespace edge::inference {
    namespace {
        // 전처리 출력 = 엔진 입력이어야 한다. CropTarget 을 바꿔 넣으면 여기서 막힌다.
        void checkContract(const preprocess::CropTarget& t) {
            if (t.width != TrtReIdEngine::INPUT_W || t.height != TrtReIdEngine::INPUT_H) {
                throw std::runtime_error(
                    "CudaReIdExtractor: crop target " + std::to_string(t.width) + "x" +
                    std::to_string(t.height) + " != engine input " +
                    std::to_string(TrtReIdEngine::INPUT_W) + "x" +
                    std::to_string(TrtReIdEngine::INPUT_H) + " (WxH)");
            }
        }
    }

    CudaReIdExtractor::CudaReIdExtractor(const std::string& engine_path)
        : CudaReIdExtractor(engine_path, preprocess::CropTarget{}) {}

    CudaReIdExtractor::CudaReIdExtractor(const std::string& engine_path,
                                         const preprocess::CropTarget& target) {
        // 계약 검사를 GPU 할당보다 먼저 → 잘못된 설정이면 아무것도 잡지 않고 실패.
        checkContract(target);
        // 엔진 먼저: 엔진 파일 누락이 가장 흔한 실패라, 그때 전처리 버퍼(~6MB)를 헛되이
        // 잡지 않는다. 실패하면 unique_ptr 이 이미 만든 쪽을 정리 (생성자 예외 안전).
        pipeline_ = std::make_unique<ReIdInferencePipeline>(engine_path);
        cropper_ = std::make_unique<preprocess::CudaCropPreprocessor>(target);
        spdlog::info("CudaReIdExtractor ready (engine={}, input {}x{} WxH)",
                     engine_path, target.width, target.height);
    }

    CudaReIdExtractor::~CudaReIdExtractor() = default;

    std::optional<ReIdEmbedding> CudaReIdExtractor::extract(const cv::Mat& frame_bgr,
                                                            const cv::Rect& box) {
        // crop(): 박스가 기하적으로 불가능하면 nullptr (예외 아님 → nullopt)
        const float* d_in = cropper_->crop(frame_bgr, box);
        if (!d_in) return std::nullopt;

        ReIdEmbedding emb = pipeline_->run(d_in);
        if (!emb.valid()) return std::nullopt;  // 계약: 반환값이 있으면 valid()
        return emb;
    }
}