#pragma once

#include "common/frame_handle.hpp"

#include <opencv2/core.hpp>

#include <cstdint>

namespace edge::preprocess {

    /**
     * 전처리 백엔드 공통 설정.
     *
     * 각 백엔드(CPU/CUDA/VIC)가 동일하게 받음.
     * 모델 입력 크기와 normalize 파라미터를 외부에서 주입.
     */
    struct PreprocessorConfig {
        int yolo_size=640;
        int depth_size=518;

        float yolo_mean[3]={0.0f, 0.0f, 0.0f};
        float yolo_std[3]={255.0f, 255.0f, 255.0f};

        float depth_mean[3] = {123.675f, 116.28f, 103.53f};
        float depth_std[3] = {58.395f, 57.12f, 57.375f};
    };

    /**
     * 전처리 결과.
     *
     * 소유권: yolo_tensor / depth_tensor 메모리는 Preprocessor가 소유.
     *        다음 process() 호출까지만 유효. 추론 모듈은 이 포인터를
     *        TensorRT에 즉시 넘기거나, 필요하면 복사해야 함.
     *
     * 위치: 모든 백엔드에서 GPU 메모리 (device pointer)로 통일.
     *      CPU 백엔드도 출력은 GPU에 올림 (TensorRT가 GPU에서만 추론하므로).
     *
     * 레이아웃: NCHW, FP32.
     *          YOLO:  (1, 3, yolo_size, yolo_size)
     *          Depth: (1, 3, depth_size, depth_size)
     */

    struct PreprocessorOutput {
        float* yolo_tensor = nullptr;
        float* depth_tensor = nullptr;
        cv::Mat original_frame; // 원본 프레임. 박스 대상 + 이벤트 저장용

        float yolo_scale = 1.0f;   // 축소 비율
        int yolo_pad_x = 0;     // 좌우 패팅
        int yolo_pad_y = 0;     // 상하 패딩

        float depth_scale = 1.0f;   // 축소 비율
        int depth_pad_x = 0;        // 좌우 패딩
        int depth_pad_y = 0;        // 상하 패딩

        int frame_id = -1;
        std::uint64_t timestamp_ns = 0;
    };

    /**
     * 전처리 추상 인터페이스.
     *
     * 구현체 (다음 단계에서 추가될 예정):
     *   - CpuPreprocessor:  OpenCV 기반. 검증/디버깅용. 모든 환경에서 동작.
     *   - CudaPreprocessor: CUDA 커널. PC + Jetson 둘 다 동작.
     *   - VicPreprocessor:  VIC 하드웨어 가속. Jetson 전용.
     *
     * 생명주기: init() 한 번 → process() 여러 번 → 소멸자.
     */

    class IPreprocessor {
    public:
        virtual ~IPreprocessor() = default;

        // 초기화. GPU 메모리 할당
        // 실패 시 false, 한 번만 호출
        virtual bool init(const PreprocessorConfig& config) = 0;


        // 주어진 입력 타입을 처리할 수 있는지
        // Factory
        virtual bool supports(common::FrameType type) const = 0;

        // 핵심 처리
        // 성공 시 true, out에 GPU 텐서 포인터 채워서 반환
        // 실패 시 false
        virtual bool process(const common::FrameHandle& in,
                PreprocessorOutput& out) = 0;

        // 로깅/디버깅용 이름
        virtual const char* name() const = 0;


    };

}