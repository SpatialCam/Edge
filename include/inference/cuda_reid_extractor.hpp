#pragma once

#include "graph/i_reid_extractor.hpp"

#include <memory>
#include <optional>
#include <string>

namespace edge::preprocess {
    class CudaCropPreprocessor;
    struct CropTarget;
}

namespace edge::inference {
    class ReIdInferencePipeline;

    // 헤더는 forward declaration 만 — cuda_runtime/NppStreamContext/TRT 는 .cpp 에서만.
    // main 이 이 헤더를 include 해도 CUDA 헤더가 번지지 않는다 (프로젝트 컨벤션).

    /**
     * IReIdExtractor 의 CUDA 구현 = CudaCropPreprocessor + ReIdInferencePipeline.
     *
     * 역할: Adapter. graph 가 정한 계약(프레임+박스 -> 정규화 임베딩)을
     *  (crop 전처리, TRT 엔진)으로 이어 붙이기만 한다. 정책(언제·누구를)은 graph 가,
     *  계산(어떻게)은 이 클래스가 — 정책은 CUDA 없이 테스트되고, 계산은
     *  reid_check 로 따로 검증됐다.
     *
     * 의존 방향: inference(하위) -> graph 의 인터페이스(상위 추상). graph 는 이 클래스를
     *  모른다 (DIP). main 이 생성해 SpatioTemporalGraph 에 포인터로 주입한다.
     *
     * 소유: 전처리기(버퍼 ~6.4MB + stream), 파이프라인(엔진 + stream). 둘 다 RAII.
     * 스레드: thread-safe 아님. orchestrator 단일 스레드 (graph 와 같음).
     *
     * 예외:
     *  - 생성자: 엔진 로드/CUDA 할당 실패 시 std::runtime_error -> main 이 Re-ID OFF 폴백
     *  - extract(): CUDA/NPP/TRT 오류는 전파 (graph 가 잡아 Re-ID 를 끈다)
     */
    class CudaReIdExtractor : public graph::IReIdExtractor {
    public:
        // CropTarget 기본값(OSNet 256x128 ImageNet)은 cuda_crop_preprocessor.hpp 가 단일 출처.
        explicit CudaReIdExtractor(const std::string& engine_path);
        CudaReIdExtractor(const std::string& engine_path, const preprocess::CropTarget& target);
        ~CudaReIdExtractor() override;

        CudaReIdExtractor(const CudaReIdExtractor&) = delete;
        CudaReIdExtractor& operator=(const CudaReIdExtractor&) = delete;
        CudaReIdExtractor(CudaReIdExtractor&&) = delete;
        CudaReIdExtractor& operator=(CudaReIdExtractor&&) = delete;

        std::optional<ReIdEmbedding> extract(const cv::Mat& frame_bgr,
                                             const cv::Rect& box) override;

    private:
        std::unique_ptr<preprocess::CudaCropPreprocessor> cropper_;
        std::unique_ptr<ReIdInferencePipeline> pipeline_;
    };
}