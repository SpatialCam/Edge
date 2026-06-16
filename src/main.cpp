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

namespace {
    struct LatestDepth {
        std::mutex mu;
        cv::Mat depth_map;     // cv::Mat 은 ref-count → mutex 안에서 헤더만 복사
        int frame_id = -1;

        void set(const cv::Mat& dm, int fid) {
            std::lock_guard<std::mutex> lk(mu);
            depth_map = dm;
            frame_id = fid;
        }

        cv::Mat get(int& fid_out) {
            std::lock_guard<std::mutex> lk(mu);
            fid_out = frame_id;
            return depth_map;  // ref-count copy. 비어있으면 empty Mat 반환.
        }
    };
}

int main() {
    common::load_dotenv();
    common::init_logger();

    auto cfg = config::PipelineConfig::from_env();

    std::signal(SIGINT, on_signal);

    // ----------------------------------------------
    // 1. Preprocessor 생성 + init
    // ----------------------------------------------
    auto pp_yolo = preprocess::PreprocessorFactory::create(cfg.preprocessor_backend);
    auto pp_depth = preprocess::PreprocessorFactory::create(cfg.preprocessor_backend);
    if (!pp_yolo || !pp_depth) {
        spdlog::error("Failed to create preprocessor backend '{}'",
                      cfg.preprocessor_backend);
        return 1;
    }

    preprocess::PreprocessTarget yolo_target;
    yolo_target.size = 640;
    yolo_target.mean[0] = 0.0f;   yolo_target.mean[1] = 0.0f;   yolo_target.mean[2] = 0.0f;
    yolo_target.std[0]  = 255.0f; yolo_target.std[1]  = 255.0f; yolo_target.std[2]  = 255.0f;

    preprocess::PreprocessTarget depth_target;
    depth_target.size = 518;
    depth_target.mean[0] = 123.675f; depth_target.mean[1] = 116.28f; depth_target.mean[2] = 103.53f;
    depth_target.std[0]  = 58.395f;  depth_target.std[1]  = 57.12f;  depth_target.std[2]  = 57.375f;

    if (!pp_yolo->init(yolo_target)) {
        spdlog::error("YOLO preprocessor init failed");
        return 1;
    }
    if (!pp_depth->init(depth_target)) {
        spdlog::error("Depth preprocessor init failed");
        return 1;
    }
    spdlog::info("Preprocessors ready: {} (yolo=640, depth=518)", pp_yolo->name());


    // ----------------------------------------------
    // 1.5. InferencePipeline 생성 (engine 로드)
    // ----------------------------------------------
    std::unique_ptr<inference::InferencePipeline> yolo_pipeline;
    try {
        yolo_pipeline = std::make_unique<inference::InferencePipeline>(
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
    common::BoundedQueue<common::FrameHandle> yolo_frame_queue(
        2,
        common::BoundedQueue<common::FrameHandle>::DropPolicy::DropOldest);

    common::BoundedQueue<common::FrameHandle> depth_frame_queue(
        2,
        common::BoundedQueue<common::FrameHandle>::DropPolicy::DropOldest);

    // detection_queue: inference -> display
    common::BoundedQueue<inference::InferenceOutput> detection_queue(
        2,
        common::BoundedQueue<inference::InferenceOutput>::DropPolicy::DropOldest);

    LatestDepth latest_depth;

     // ----------------------------------------------
    // 3. YOLO worker — preprocess + inference 한 워커가 독점 소유
    // ----------------------------------------------
    // 인스턴스 분리로 pp_yolo / yolo_pipeline 의 내부 stream 도 분리.
    // depth_worker 와 다른 스레드 + 다른 stream → GPU 작업 자연 병렬화.
    //
    // 텐서 수명: pp.tensor 는 pp_yolo 내부 버퍼, 같은 워커가 다음
    // process() 부르기 전에 yolo_pipeline->run() 이 sync 까지 끝낸다.
    // 같은 워커 안의 순차 실행이라 안전. W2-F 의 "즉시 소비" 제약은
    // 이 fan-out 으로 인스턴스 분리되면서 사실상 소멸.
    int yolo_inferred = 0;
    auto t0 = std::chrono::steady_clock::now();
    common::Worker<common::FrameHandle> yolo_worker(
        "yolo", yolo_frame_queue,
        [&](common::FrameHandle fh) {
            preprocess::PreprocessorOutput pp;
            if (!pp_yolo->process(fh, pp)) {
                spdlog::warn("yolo preprocess failed for frame_id={}", fh.frame_id);
                return;
            }
            auto detections = yolo_pipeline->run(
                pp.tensor,
                pp.scale, pp.pad_x, pp.pad_y,
                pp.original_frame.cols, pp.original_frame.rows);

            // [W5-1 임시 fan-in] 최근 depth_map 을 갖다붙임.
            // depth 가 아직 한 번도 안 돌았으면 empty Mat → display 가 알아서 스킵.
            int latest_depth_fid = -1;
            cv::Mat depth_map = latest_depth.get(latest_depth_fid);

            inference::InferenceOutput inf_out;
            inf_out.frame        = pp.original_frame;  // ref-count
            inf_out.detections   = std::move(detections);
            inf_out.depth_map    = std::move(depth_map);
            inf_out.frame_id     = pp.frame_id;        // yolo frame_id 기준
            inf_out.timestamp_ns = pp.timestamp_ns;
            detection_queue.push(std::move(inf_out));

            if (++yolo_inferred % 30 == 0) {
                auto now = std::chrono::steady_clock::now();
                double sec = std::chrono::duration<double>(now - t0).count();
                spdlog::info("yolo: inferred={}, fps={:.2f}, "
                             "yolo_frame_q={}, drop_yolo_frame={}, "
                             "detection_q={}, drop_detection={}",
                             yolo_inferred, yolo_inferred / sec,
                             yolo_frame_queue.size(), yolo_frame_queue.dropped(),
                             detection_queue.size(), detection_queue.dropped());
            }
        });

    // ----------------------------------------------
    // 4. Depth worker — preprocess + inference 한 워커가 독점 소유
    // ----------------------------------------------
    // MX450 진단 기준 ~8qps memory-bound. yolo_worker 와 별도 스레드 +
    // 별도 stream 에서 동시에 GPU 작업 진행.
    int depth_inferred = 0;
    common::Worker<common::FrameHandle> depth_worker(
        "depth", depth_frame_queue,
        [&](common::FrameHandle fh) {
            preprocess::PreprocessorOutput pp;
            if (!pp_depth->process(fh, pp)) {
                spdlog::warn("depth preprocess failed for frame_id={}", fh.frame_id);
                return;
            }
            cv::Mat depth_map = depth_pipeline->run(pp.tensor);

            // [W5-1 임시 fan-in] 공유 latest 갱신.
            // W5-4 에서 depth_q.push(InferenceOutput-like) 로 교체.
            latest_depth.set(depth_map, pp.frame_id);

            if (++depth_inferred % 10 == 0) {
                spdlog::info("depth: inferred={}, "
                             "depth_frame_q={}, drop_depth_frame={}",
                             depth_inferred,
                             depth_frame_queue.size(),
                             depth_frame_queue.dropped());
            }
        });


    // ----------------------------------------------
    // 5. display worker — 시각화는 ENABLE_VISUALIZATION 빌드에서만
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
    // 6. Capture
    // ----------------------------------------------
    capture::FrameGrabber grabber(cfg.pipeline_str);
    grabber.set_callback([&](const common::FrameHandle& fh) {
        yolo_frame_queue.push(fh);
        depth_frame_queue.push(fh);
    });

    // ----------------------------------------------
    // 7. 시작
    // ----------------------------------------------
    display_worker.start();
    yolo_worker.start();
    depth_worker.start();
    if (!grabber.start()) {
        spdlog::error("grabber start failed");
        return 1;
    }

    spdlog::info("running.. Ctrl+C to quit");
    while (g_running.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }

    // ----------------------------------------------
    // 8. 종료
    // ----------------------------------------------
    spdlog::info("shutting down");
    grabber.stop();
    yolo_worker.stop();
    depth_worker.stop();
    display_worker.stop();

    spdlog::info("totals: yolo_inferred={}, depth_inferred={}, displayed={}, "
                 "drop_yolo_frame={}, drop_depth_frame={}, drop_detection={}",
                 yolo_inferred, depth_inferred, displayed,
                 yolo_frame_queue.dropped(),
                 depth_frame_queue.dropped(),
                 detection_queue.dropped());

    return 0;
}
