/**
 * Re-ID 검증 도구.
 *
 * 모드 1 (R2a, tensor): 엔진 + 파이프라인만 검증 — 전처리 배제
 *   reid_check <engine> <input.bin> <output.bin> [bench_iters]
 *     input.bin : float32 raw, 1*3*256*128 개 (393,216 bytes), NCHW
 *                 (compare_reid_trt.py prepare 가 만든 파일)
 *     output.bin: float32 raw, 512 개 (L2 정규화된 임베딩)
 *   → compare_reid_trt.py compare 로 ORT(FP32) vs TRT(FP16) = 순수 엔진 오차
 *
 * 모드 2 (R2b, crop): C++ crop 전처리까지 포함한 실제 경로
 *   reid_check crop <engine> <image> <x,y,w,h> <tensor_out.bin> <emb_out.bin> [bench_iters]
 *     tensor_out.bin: C++ 전처리가 만든 입력 텐서 (D2H 덤프)
 *     emb_out.bin   : 그 텐서의 TRT 임베딩
 *   → compare_reid_trt.py compare-pre 로 C++ 전처리 vs cv2 / PIL 비교
 *   → bench = crop 1개당 (전처리 + 추론) wall time = R3 발동 정책 근거
 *
 * edge_capture 와 별도 실행 파일. main 파이프라인은 건드리지 않는다.
 */
#include "inference/reid_inference_pipeline.hpp"
#include "preprocess/cuda/cuda_crop_preprocessor.hpp"

#include <cuda_runtime.h>
#include <opencv2/imgcodecs.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

using edge::inference::ReIdEmbedding;
using edge::inference::ReIdInferencePipeline;
using edge::inference::TrtReIdEngine;
using edge::preprocess::CudaCropPreprocessor;

namespace {
    constexpr std::size_t kInputFloats = TrtReIdEngine::INPUT_BYTES / sizeof(float);

    bool readFloats(const std::string& path, std::vector<float>& out, std::size_t expect) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) {
            spdlog::error("cannot open {}", path);
            return false;
        }
        const auto bytes = static_cast<std::size_t>(f.tellg());
        if (bytes != expect * sizeof(float)) {
            spdlog::error("{}: size {} bytes, expected {} (= {} floats)",
                          path, bytes, expect * sizeof(float), expect);
            return false;
        }
        f.seekg(0);
        out.resize(expect);
        return static_cast<bool>(f.read(reinterpret_cast<char*>(out.data()),
                                        static_cast<std::streamsize>(bytes)));
    }

    bool writeFloats(const std::string& path, const std::vector<float>& v) {
        std::ofstream f(path, std::ios::binary);
        return f && f.write(reinterpret_cast<const char*>(v.data()),
                            static_cast<std::streamsize>(v.size() * sizeof(float)));
    }

    bool parseBox(const std::string& s, cv::Rect& box) {
        int x = 0, y = 0, w = 0, h = 0;
        if (std::sscanf(s.c_str(), "%d,%d,%d,%d", &x, &y, &w, &h) != 4) return false;
        box = cv::Rect(x, y, w, h);
        return true;
    }

    void logEmbedding(const ReIdEmbedding& emb) {
        spdlog::info("embedding: dim={}, raw_norm={:.4f}, valid={}",
                     emb.values.size(), emb.raw_norm, emb.valid());
    }

    // 호스트 관점 wall time 분포. warm-up 20회 후 iters 회.
    void bench(const char* label, int iters, const std::function<void()>& fn) {
        if (iters <= 0) return;
        for (int i = 0; i < 20; ++i) fn();
        std::vector<double> ms;
        ms.reserve(static_cast<std::size_t>(iters));
        for (int i = 0; i < iters; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            fn();
            const auto t1 = std::chrono::steady_clock::now();
            ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        std::sort(ms.begin(), ms.end());
        double sum = 0.0;
        for (const double v : ms) sum += v;
        const auto pct = [&](double p) {
            return ms[static_cast<std::size_t>(p * static_cast<double>(ms.size() - 1))];
        };
        spdlog::info("bench[{}]: iters={}, mean={:.3f}ms, p50={:.3f}ms, p90={:.3f}ms, "
                     "p99={:.3f}ms, max={:.3f}ms",
                     label, iters, sum / static_cast<double>(ms.size()),
                     pct(0.50), pct(0.90), pct(0.99), ms.back());
    }

    int benchIters(int argc, char** argv, int idx) {
        return (argc > idx) ? std::max(0, std::atoi(argv[idx])) : 200;
    }

    // ---------------- 모드 1: tensor (R2a) ----------------
    int runTensorMode(int argc, char** argv) {
        const std::string engine_path = argv[1];
        const std::string input_path = argv[2];
        const std::string output_path = argv[3];
        const int iters = benchIters(argc, argv, 4);

        std::vector<float> host_in;
        if (!readFloats(input_path, host_in, kInputFloats)) return 1;

        ReIdInferencePipeline pipeline(engine_path);

        float* d_in = nullptr;
        if (cudaMalloc(&d_in, TrtReIdEngine::INPUT_BYTES) != cudaSuccess ||
            cudaMemcpy(d_in, host_in.data(), TrtReIdEngine::INPUT_BYTES,
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            spdlog::error("input upload failed");
            cudaFree(d_in);
            return 1;
        }

        const auto emb = pipeline.run(d_in);
        logEmbedding(emb);
        int rc = 0;
        if (writeFloats(output_path, emb.values)) {
            spdlog::info("wrote {}", output_path);
            bench("infer", iters, [&] { pipeline.run(d_in); });
        } else {
            spdlog::error("cannot write {}", output_path);
            rc = 1;
        }
        cudaFree(d_in);
        return rc;
    }

    // ---------------- 모드 2: crop (R2b) ----------------
    int runCropMode(int argc, char** argv) {
        const std::string engine_path = argv[2];
        const std::string image_path = argv[3];
        const std::string box_str = argv[4];
        const std::string tensor_out = argv[5];
        const std::string emb_out = argv[6];
        const int iters = benchIters(argc, argv, 7);

        cv::Rect box;
        if (!parseBox(box_str, box)) {
            spdlog::error("box must be x,y,w,h (got '{}')", box_str);
            return 2;
        }
        const cv::Mat frame = cv::imread(image_path, cv::IMREAD_COLOR);
        if (frame.empty()) {
            spdlog::error("cannot read image {}", image_path);
            return 1;
        }
        spdlog::info("image {}x{}, box ({},{} {}x{})",
                     frame.cols, frame.rows, box.x, box.y, box.width, box.height);

        CudaCropPreprocessor cropper;  // 기본 CropTarget = OSNet 256x128 ImageNet
        ReIdInferencePipeline pipeline(engine_path);

        const float* d_in = cropper.crop(frame, box);
        if (!d_in) {
            spdlog::error("crop rejected (roi {}x{})",
                          cropper.lastRoi().width, cropper.lastRoi().height);
            return 1;
        }
        spdlog::info("roi used: ({},{} {}x{})", cropper.lastRoi().x, cropper.lastRoi().y,
                     cropper.lastRoi().width, cropper.lastRoi().height);

        // 전처리 결과를 그대로 덤프 → Python 이 cv2/PIL 기준 텐서와 비교
        std::vector<float> host_tensor(kInputFloats);
        if (cudaMemcpy(host_tensor.data(), d_in, TrtReIdEngine::INPUT_BYTES,
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            spdlog::error("tensor D2H failed");
            return 1;
        }
        const auto emb = pipeline.run(d_in);
        logEmbedding(emb);
        if (!writeFloats(tensor_out, host_tensor) || !writeFloats(emb_out, emb.values)) {
            spdlog::error("cannot write outputs");
            return 1;
        }
        spdlog::info("wrote {} (tensor), {} (embedding)", tensor_out, emb_out);

        // 전처리 단독 / 전처리+추론 (= R3 에서 crop 1개가 orchestrator 에 주는 비용)
        bench("crop", iters, [&] { cropper.crop(frame, box); });
        bench("crop+infer", iters, [&] { pipeline.run(cropper.crop(frame, box)); });
        return 0;
    }
}

int main(int argc, char** argv) {
    const bool crop_mode = argc >= 2 && std::string(argv[1]) == "crop";
    if ((crop_mode && argc < 7) || (!crop_mode && argc < 4)) {
        spdlog::error("usage:\n"
                      "  {0} <engine> <input.bin> <output.bin> [bench_iters]\n"
                      "  {0} crop <engine> <image> <x,y,w,h> <tensor_out.bin> <emb_out.bin> "
                      "[bench_iters]", argv[0]);
        return 2;
    }
    try {
        return crop_mode ? runCropMode(argc, argv) : runTensorMode(argc, argv);
    }
    catch (const std::exception& e) {
        spdlog::error("reid_check failed: {}", e.what());
        return 1;
    }
}