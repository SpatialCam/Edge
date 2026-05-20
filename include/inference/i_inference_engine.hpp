#pragma once

#include <cstddef>
#include <cuda_runtime.h>

namespace edge::inference {
    /**
     * GPU 상주 추론 엔진의 추상 인터페이스.
     *
     * 목적:
     *   - 다양한 AI 모델 (YOLO, Depth, Re-ID 등) 의 추론 동작을 통일된 계약으로 추상화
     *   - 호출자가 모델 종류와 무관하게 동일한 패턴으로 사용 가능 (DIP)
     *
     * 사용 계약:
     *   - 입출력 GPU 버퍼는 호출자가 inputSizeBytes() / outputSizeBytes() 만큼
     *     cudaMalloc 해서 넘긴다. 인터페이스는 버퍼를 직접 만들지 않는다.
     *   - infer() 는 주어진 CUDA 스트림에 작업을 큐잉만 하고 즉시 반환한다.
     *     호출자가 결과를 읽기 전에 cudaStreamSynchronize 를 직접 호출해야 한다.
     *   - 구현체는 모델 가중치와 추론 컨텍스트를 RAII 로 소유한다.
     *     생성자에서 로드, 소멸자에서 해제. init() / load() 메서드는 두지 않는다.
     *   - 구현체는 thread-safe 하지 않다. 하나의 인스턴스는 하나의 워커에서만 사용한다.
     *
     * 제약:
     *   - 입출력은 GPU 메모리. 호스트 메모리는 받지 않음.
     *   - 정적 shape 만 지원. 동적 batch / 가변 해상도는 다루지 않음.
     */
    class IInferenceEngine {
    public:
        virtual ~IInferenceEngine() = default;

        /**
         * 추론 1회 실행 (비동기).
         *
         * @param d_input  device pointer. inputSizeBytes() 만큼 할당돼야 함.
         *                 레이아웃은 구현체가 정의 (예: NCHW FP32).
         * @param d_output device pointer. outputSizeBytes() 만큼 할당돼야 함.
         * @param stream   작업을 큐잉할 CUDA 스트림.
         *                 함수 반환 시점에 GPU 작업은 아직 끝나지 않았을 수 있음.
         */
        virtual void infer(const void* d_input,
            void* d_output,
            cudaStream_t stream) = 0;

        virtual std::size_t inputSizeBytes() const = 0;
        virtual std::size_t outputSizeBytes() const = 0;
    };
}