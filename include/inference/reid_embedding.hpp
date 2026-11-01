#pragma once

#include <vector>

namespace edge::inference {
    /**
     * Re-ID 임베딩 1개 (사람 crop 1장의 결과).
     *
     * values:   L2 정규화된 512-d 벡터 → 두 임베딩의 내적 = cosine 유사도.
     * raw_norm: 정규화 전 L2 norm. 품질 진단용(가림·흐림 crop 은 작게 나오는 경향,
     *           임계값은 R4 에서 실측 분포로 결정). 0 근처면 values 는 무효.
     *
     * 별도 헤더인 이유: graph 모듈(CUDA 무관)이 IReIdExtractor 계약으로 이 타입을
     * 받는다. reid_inference_pipeline.hpp 는 TRT/cuda_runtime 을 끌고 오므로 거기
     * 두면 graph 가 CUDA 헤더에 묶인다.
     */
    struct ReIdEmbedding {
        std::vector<float> values;
        float raw_norm = 0.0f;

        bool valid() const { return !values.empty() && raw_norm > kMinNorm; }

        static constexpr float kMinNorm = 1e-6f;
    };
}