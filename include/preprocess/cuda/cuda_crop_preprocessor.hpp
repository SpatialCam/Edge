#pragma once

#include <opencv2/core.hpp>

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>

namespace edge::preprocess {
    /**
     * crop 전처리 출력 규격.
     *
     * 기본값 = OSNet(torchreid) 학습 전처리:
     *  - 256x128 (H x W) 로 stretch (비율 무시, letterbox 아님)
     *  - RGB, ImageNet mean/std (0~255 스케일)
     */
    struct CropTarget {
        int width = 128;
        int height = 256;
        float mean[3] = {123.675f, 116.28f, 103.53f};
        float std[3] = {58.395f, 57.12f, 57.375f};
    };

    /**
     * 원본 프레임의 bbox 1개 -> 모델 입력 텐서 (설계 문서의 cropBoundingBox()).
     *
     * 흐름 (전부 전용 stream 1개):
     *  cv::Mat BGR (host) 의 ROI 만 H2D (cudaMemcpy2DAsync, 프레임 전체 업로드 없음)
     *   -> NPP resize (stretch, INTER_LINEAR) -> NPP BGR->RGB (in-place)
     *   -> normalize + HWC->CHW 커널 (CudaPreprocessor 와 같은 커널 재사용)
     *   -> stream sync
     *
     * IPreprocessor 를 구현하지 않는 이유:
     *  IPreprocessor 계약은 "프레임 전체 -> 정사각 letterbox 텐서 + scale/pad".
     *  crop 은 입력이 (프레임, 박스) 쌍이고 출력은 비정사각 stretch 라 scale/pad 가
     *  의미 없다. 억지로 맞추면 FrameHandle 에 박스를 끼우거나 의미 없는 필드를
     *  채워야 한다 (ISP/LSP 위반). 그래서 별도 클래스.
     *
     * CudaPreprocessor 의 메서드가 아닌 이유 (설계 문서와의 차이):
     *  CudaPreprocessor 인스턴스는 yolo/depth 워커가 하나씩 독점한다 (thread-safe 아님).
     *  crop 은 orchestrator 스레드(SpatioTemporalGraph)에서 불리므로, 기존 인스턴스에
     *  붙이면 스레드 간 공유 -> 락 또는 race. "인스턴스 1개 = 스레드 1개" 규칙을
     *  지키려고 버퍼/stream 을 따로 가진 클래스로 분리했다.
     *
     * stream:
     *  cudaStreamNonBlocking + NPP *_Ctx API. 기존 CudaPreprocessor 의 NPP 호출은
     *  stream context 없는 API 라 레거시 default stream 에서 돌고(nppcore.h: "the NULL
     *  stream if nppSetStream() has never been called"), 다른 blocking stream 과
     *  암묵 동기화된다. 이 클래스는 그 결합을 새로 만들지 않는다.
     *
     * 제약:
     *  - thread-safe 아님. 하나의 스레드에서만 사용.
     *  - 입력은 CV_8UC3 BGR. continuous 일 필요 없음 (행 pitch 로 2D 복사).
     *  - 반환 포인터는 이 객체 소유, 다음 crop() 호출 전까지만 유효.
     *  - 품질 판단(너무 작은 박스, 가림)은 하지 않는다 — 호출자(R3 정책) 책임.
     *    여기선 기하적으로 불가능한 박스만 거른다.
     *
     * 예외:
     *  - 생성자: CUDA 자원 할당 실패 시 std::runtime_error
     *  - crop(): CUDA/NPP 오류 시 std::runtime_error (박스 문제는 예외 아님, nullptr)
     */
    class CudaCropPreprocessor {
    public:
        explicit CudaCropPreprocessor(const CropTarget& target = CropTarget{});
        ~CudaCropPreprocessor();

        CudaCropPreprocessor(const CudaCropPreprocessor&) = delete;
        CudaCropPreprocessor& operator=(const CudaCropPreprocessor&) = delete;
        CudaCropPreprocessor(CudaCropPreprocessor&&) = delete;
        CudaCropPreprocessor& operator=(CudaCropPreprocessor&&) = delete;

        /**
         * 박스 1개 crop + 전처리 (완료까지 동기).
         * @param frame_bgr 원본 프레임 (CV_8UC3, host memory)
         * @param box       원본 좌표계 박스. 프레임 밖 부분은 잘라낸다(clamp).
         * @return device pointer, NCHW FP32 [1, 3, height, width].
         *         clamp 후 박스가 kMinSide 미만이면 nullptr.
         * @throws std::runtime_error CUDA/NPP 오류, frame 타입 불일치
         */
        const float* crop(const cv::Mat& frame_bgr, const cv::Rect& box);

        // 마지막 crop() 이 실제로 사용한 (clamp 된) 영역. 로그/디버그용.
        const cv::Rect& lastRoi() const { return last_roi_; }

        std::size_t outputSizeBytes() const {
            return 3 * static_cast<std::size_t>(target_.width) * target_.height * sizeof(float);
        }

        // NPP linear resize 가 정의되는 최소 변 (픽셀). 품질 기준이 아니라 기하 기준.
        static constexpr int kMinSide = 2;

    private:
        void ensureCropBuffer(std::size_t bytes);

        CropTarget target_;
        cudaStream_t stream_ = nullptr;

        std::uint8_t* d_crop_bgr_ = nullptr;   // ROI 원본 BGR (가변 크기)
        std::size_t crop_capacity_ = 0;
        std::uint8_t* d_resized_ = nullptr;    // width*height*3 uint8
        float* d_output_ = nullptr;            // 3*height*width float (CHW)

        cv::Rect last_roi_{};

        // NPP *_Ctx 호출용 stream context (생성자에서 장치 속성으로 1회 구성).
        // nppdefs.h 를 헤더에 노출하지 않으려고 pimpl (소멸자는 .cpp 에서 정의).
        struct NppCtxStorage;
        std::unique_ptr<NppCtxStorage> npp_ctx_;
    };
}