#pragma once

#include "inference/detection.hpp"
#include "inference/trt_yolo_engine.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace edge::inference {

    /**
     * YOLO 추론 한 프레임을 처리하는 파이프라인
     * 목적:
     *  - TrtYoloEngine + 출력 버퍼 + stream + 후처리를 한 단위로 묶음
     *  - 전처리된 GPU 텐서를 받아 최종 Detection 리스트까지 반환
     *
     * 소유 자원 (RAII):
     *  - TrtYoloEngine
     *  - GPU 출력 버퍼
     *  - host 출력 버퍼
     *  - CUDA stream
     *
     * run() 한 번:
     *  infer -> stream sync -> D2H memcpy -> postprocessYolo
     *
     * 제약:
     *  - thread-safe 아님. 하나의 inference worker에서만 사용
     *  - input은 호출자가 소유. 레이아웃은 NCHW FP32 640x640
     */
    class InferencePipeline {
       public:
        /**
         * engine 로드 + 출력 버퍼/stream 할당
         * @param engine_path TRT engine 파일 경로
         * @throws std::runtime_error engine 로드  또는 자원 할당 실패
         */
        explicit InferencePipeline(const std::string& engine_path,
            float conf_thresh = 0.3f, float nms_thresh = 0.3f);

        ~InferencePipeline();

        InferencePipeline(const InferencePipeline&) = delete;
        InferencePipeline& operator=(const InferencePipeline&) = delete;
        InferencePipeline(const InferencePipeline&&) = delete;
        InferencePipeline& operator=(const InferencePipeline&&) = delete;

        /**
         * 추론 1회 + 후처리
         * @param d_input       전처리된 입력 텐서 (device pointer, 호출자 소유)
         * @param orig_width    원본 영상 가로
         * @param orig_height   원본 영상 세로
         * @return 원폰 좌표계의 Detection 리스트
         */
        std::vector<Detection> run(const float* d_input,
            float scale, int pad_x, int pad_y,
            int orig_width,
            int orig_height);

    private:
        TrtYoloEngine engine_;
        void* d_output_ = nullptr;          // GPU 출력 버퍼
        std::vector<float> host_output_;    // D2H 복사 대상
        cudaStream_t stream_ = nullptr;
        float conf_thresh_;
    float nms_thresh_;
    };
}