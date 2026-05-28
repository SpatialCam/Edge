#include "config/pipeline_config.hpp"
#include "capture/frame_grabber.hpp"
#include "common/dotenv.hpp"
#include "common/bounded_queue.hpp"
#include "common/worker.hpp"
#include "common/logger.hpp"
#include "common/frame_handle.hpp"
#include "preprocess/i_preprocessor.hpp"
#include "preprocess/preprocessor_factory.hpp"
#include "inference/inference_pipeline.hpp"
#include "inference/depth_inference_pipeline.hpp"
#include "inference/detection.hpp"

#include <opencv2/opencv.hpp>
#include <atomic>
#include <csignal>
#include <chrono>
#include <thread>
#include <spdlog/spdlog.h>


// main.cpp는 진입점이라 using 허용
using namespace edge;

std::atomic<bool> g_running{true};
void on_signal(int) { g_running.store(false); }

int main() {
    common::load_dotenv();
    common::init_logger();

    auto cfg = config::PipelineConfig::from_env();

    std::signal(SIGINT, on_signal);

    // ----------------------------------------------
    // 1. Preprocessor 생성 + init
    // ----------------------------------------------
    auto preprocessor = preprocess::PreprocessorFactory::create(
        cfg.preprocessor_backend);
    if (!preprocessor) {
        spdlog::error("Failed to create preprocessor backend '{}'",
                      cfg.preprocessor_backend);
        return 1;
    }

    preprocess::PreprocessorConfig pp_cfg{}; // 기본값 (yolo=640, depth=518)
    if (!preprocessor->init(pp_cfg)) {
        spdlog::error("Preprocessor init failed");
        return 1;
    }
    spdlog::info("Preprocessor ready: {}", preprocessor->name());

    // ----------------------------------------------
    // 1.5. InferencePipeline 생성 (engine 로드)
    // ----------------------------------------------
    std::unique_ptr<inference::InferencePipeline> pipeline;
    try {
        pipeline = std::make_unique<inference::InferencePipeline>(
            cfg.yolo_engine_path,
            cfg.yolo_conf_thresh,
            cfg.yolo_nms_thresh);
    }
    catch (const std::exception& e) {
        spdlog::error("Failed to create inference pipeline: {}", e.what());
        return 1;
    }
    spdlog::info("Inference pipeline ready");

    //
    // ----------------------------------------------
    // 1.6. DepthInferencePipeline 생성
    // ----------------------------------------------
    std::unique_ptr<inference::DepthInferencePipeline> depth_pipeline;
    try {
        // 불러오는 방식은 나중에 변경
        const char* depth_engine_path = std::getenv("DEPTH_ENGINE_PATH");
        depth_pipeline = std::make_unique<inference::DepthInferencePipeline>(depth_engine_path);
    } catch (const std::exception& e) {
        spdlog::error("Failed to create depth inference pipeline: {}", e.what());
        return 1;
    }
    spdlog::info("Depth inference pipeline ready");

    // ----------------------------------------------
    // 2. 큐 두 개
    // ----------------------------------------------
    // frame_queue: capture -> preprocess
    common::BoundedQueue<common::FrameHandle> frame_queue(
        2,
        common::BoundedQueue<common::FrameHandle>::DropPolicy::DropOldest);

    // output_queue: preprocess -> display
    // NOTE: PreprocessorOutput의 텐서 포인터는 Preprocessor 내부 버퍼라
    //       다음 process() 호출 시 invalidate됨. 큐 크기 1로 즉시 소비 강제.
    common::BoundedQueue<preprocess::PreprocessorOutput> output_queue(
        1,
        common::BoundedQueue<preprocess::PreprocessorOutput>::DropPolicy::DropOldest);

    // detection_queue: inference -> display
    common::BoundedQueue<inference::InferenceOutput> detection_queue(
        2,
        common::BoundedQueue<inference::InferenceOutput>::DropPolicy::DropOldest);

    // ----------------------------------------------
    // 3. preprocess worker
    // ----------------------------------------------
    int preprocessed = 0;
    auto t0 = std::chrono::steady_clock::now();

    common::Worker<common::FrameHandle> preprocess_worker(
        "preprocess", frame_queue,
        [&](common::FrameHandle fh) {
            preprocess::PreprocessorOutput out;
            if (!preprocessor->process(fh, out)) {
                spdlog::warn("preprocess failed for frame_id={}", fh.frame_id);
                return;
            }
            output_queue.push(out);

            if (++preprocessed % 30 == 0) {
                auto now = std::chrono::steady_clock::now();
                double sec = std::chrono::duration<double>(now - t0).count();
                spdlog::info("preprocessed={}, fps={:.2f}, "
                             "frame_queue={}, output_queue={}, "
                             "drop_frame={}, drop_output={}",
                             preprocessed, preprocessed / sec,
                             frame_queue.size(), output_queue.size(),
                             frame_queue.dropped(), output_queue.dropped());
            }
        });

    // ----------------------------------------------
    // inference worker
    // ----------------------------------------------
    int inferred = 0;
    common::Worker<preprocess::PreprocessorOutput> inference_worker(
        "inference", output_queue,
        [&](preprocess::PreprocessorOutput out) {
            // 텐서 invalidate 전에 즉시 추론 (output_queue 크기 1 정책)
            auto detections = pipeline->run(
                out.yolo_tensor,
                out.yolo_scale,
                out.yolo_pad_x,
                out.yolo_pad_y,
                out.original_frame.cols, // 원본 가로
                out.original_frame.rows); // 원본 세로
            cv::Mat depth_map = depth_pipeline->run(out.depth_tensor);

            inference::InferenceOutput inf_out;
            inf_out.frame = out.original_frame; // ref-count
            inf_out.detections = std::move(detections);
            inf_out.depth_map = std::move(depth_map);
            inf_out.frame_id = out.frame_id;
            inf_out.timestamp_ns = out.timestamp_ns;
            detection_queue.push(std::move(inf_out));

            if (++inferred % 30 == 0) {
                spdlog::info("inferred={}, detections={}, "
                             "output_queue={}, detection_queue={}",
                             inferred, inf_out.detections.size(),
                             output_queue.size(), detection_queue.size());
            }
        });

    // ----------------------------------------------
    // 4. display worker — 시각화는 ENABLE_VISUALIZATION 빌드에서만
    // ----------------------------------------------
    int displayed = 0;
    common::Worker<inference::InferenceOutput> display_worker(
        "display", detection_queue,
        [&](inference::InferenceOutput inf_out) {
#ifdef ENABLE_VISUALIZATION
            inference::drawDetections(inf_out.frame, inf_out.detections);
            cv::imshow("detections", inf_out.frame);

            if (!inf_out.depth_map.empty()) {
                cv::Mat depth_u8, depth_color;
                cv::normalize(inf_out.depth_map, depth_u8, 0, 255, cv::NORM_MINMAX, CV_8UC1);
                cv::applyColorMap(depth_u8, depth_color, cv::COLORMAP_INFERNO);
                cv::imshow("depth", depth_color);
            }

            cv::waitKey(1);
#endif
            if (++displayed % 30 == 0) {
                spdlog::info("display: frame_id={}, detections={}",
                             inf_out.frame_id, inf_out.detections.size());
            }
        });

    // ----------------------------------------------
    // 5. Capture
    // ----------------------------------------------
    capture::FrameGrabber grabber(cfg.pipeline_str);
    grabber.set_callback([&](const common::FrameHandle& fh) {
        frame_queue.push(fh);
    });

    // ----------------------------------------------
    // 6. 시작
    // ----------------------------------------------
    display_worker.start();
    inference_worker.start();
    preprocess_worker.start();
    if (!grabber.start()) {
        spdlog::error("grabber start failed");
        return 1;
    }

    spdlog::info("running.. Ctrl+C to quit");
    while (g_running.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }

    // ----------------------------------------------
    // 7. 종료
    // ----------------------------------------------
    spdlog::info("shutting down");
    grabber.stop();
    preprocess_worker.stop();
    inference_worker.stop();
    display_worker.stop();

    spdlog::info("totals: preprocessed={}, displayed={}, "
                 "drop_frame={}, drop_output={}",
                 preprocessed, displayed,
                 frame_queue.dropped(), output_queue.dropped());

    return 0;
}
