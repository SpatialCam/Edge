#pragma once

#include "inference/trt_depth_engine.hpp"

#include <opencv2/core.hpp>

#include <cuda_runtime.h>

#include <cstddef>
#include <string>
#include <vector>

namespace edge::inference {
    /**
     * Depth Anything V2 추론 한 프레임을 처리하는 파이프라인.
     *
     * 목적:
     *  - TrtDepthEngine + GPU 출력 버퍼 + host 버퍼 + stream 을
     *    하나의 RAII 단위로 묶음
     *  - 전처리된 GPU 텐서를 받아 cv::Mat depth map 한 장으로 반환.
     *
     * 소유 자원 (RAII):
     *  - TrtDepthEngine
     *  - GPU 출력 버퍼 (518×518 float)
     *  - host 출력 버퍼
     *  - CUDA stream
     *
     * run() 한 번:
     *  infer -> stream sync -> D2H memcpy -> cv::Mat clone
     *
     * 후처리: 없음.
     *  YOLO 와 달리 NMS / 좌표 역변환이 불필요. 출력 텐서가 그대로 깊이 맵.
     *
     * 출력 의미:
     *  - shape: 518×518, CV_32FC1
     *  - inverse depth (disparity): 값이 클수록 카메라에 가까움
     *  - letterbox 회색 띠 영역은 무의미한 깊이값.
     *
     * 제약:
     *  - thread-safe 아님. 하나의 inference worker 에서만 사용.
     *  - 입력 텐서 레이아웃: NCHW FP32 518×518, 호출자 소유.
     */
    class DepthInferencePipeline {
    public:
        /**
         * engine 로드 + 출력 버퍼/stream 할당
         * @param engine_path TRT engine 파일 경로
         * @throw std::runtime_error engine 로드 또는 자원 할당 실패
         */
        explicit DepthInferencePipeline(const std::string& engine_path);

        ~DepthInferencePipeline();

        DepthInferencePipeline(const DepthInferencePipeline&) = delete;
        DepthInferencePipeline& operator=(const DepthInferencePipeline&) = delete;
        DepthInferencePipeline(DepthInferencePipeline&&) = delete;
        DepthInferencePipeline& operator=(DepthInferencePipeline&&) = delete;

        /**
         * 추론 1회 (후처리 없음)
         * @param d_input 전처리된 입력 텐서 (device pointer, 호출자 소유, NCHW FP32 518 x 518)
         * @return shape (518, 518) CV_32FC1 깊이 맵. host_output_의 deep copy
         *              호출자가 자유롭게 소유 - 다음 run() 호출에 영향 안 받음
         */
        cv::Mat run(const float* d_input);

    private:
        TrtDepthEngine engine_;
        void* d_output_ = nullptr;      // GPU 출력 버퍼
        std::vector<float> host_output_;// D2H 복사 대상
        cudaStream_t stream_ = nullptr;
    };
}