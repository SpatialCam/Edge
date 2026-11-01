#pragma once

#include "inference/reid_embedding.hpp"

#include <opencv2/core.hpp>

#include <optional>

namespace edge::graph {
    /**
     * Re-ID 특징 추출 계약 — SpatioTemporalGraph 가 의존하는 추상 (DIP).
     *
     * 왜 graph 쪽(소비자)에 두는가:
     *  추상은 그걸 쓰는 쪽이 소유한다. graph 는 "박스 → 정규화 임베딩"이라는
     *  계약만 알고, crop 전처리·TRT 엔진·CUDA stream 은 모른다. 그래서 graph 모듈은
     *  CUDA 없이 빌드·테스트되고(가짜 구현 주입), 구현(R3b, inference 모듈)은
     *  OSNet 이 아닌 다른 모델로 교체돼도 graph 수정이 없다 (OCP).
     *
     * 계약:
     *  - 동기 호출. 반환 시점에 결과가 완성돼 있다 (설계 문서: "워커 스레드가 아닌
     *    SpatioTemporalGraph 가 동기 호출").
     *  - 박스는 원본 프레임 좌표. 구현이 프레임 안으로 clamp 한다.
     *  - 실패(박스 거부, 무효 임베딩)는 nullopt. 반환값이 있으면 valid() 보장.
     *  - CUDA/엔진 오류는 예외 — 호출자(graph)가 잡아서 Re-ID 를 끈다.
     *  - thread-safe 아님. orchestrator 단일 스레드 전제 (graph 와 같음).
     */
    class IReIdExtractor {
    public:
        virtual ~IReIdExtractor() = default;

        virtual std::optional<inference::ReIdEmbedding> extract(const cv::Mat& frame_bgr,
                                                               const cv::Rect& box) = 0;
    };
}