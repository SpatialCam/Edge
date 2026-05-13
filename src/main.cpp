#include "config/pipeline_config.hpp"
#include "capture/frame_grabber.hpp"
#include "common/dotenv.hpp"
#include "common/bounded_queue.hpp"
#include "common/worker.hpp"
#include "common/logger.hpp"
#include "common/frame_handle.hpp"
#include "preprocess/i_preprocessor.hpp"
#include "preprocess/preprocessor_factory.hpp"

#include <opencv2/opencv.hpp>
#include <atomic>
#include <csignal>
#include <chrono>
#include <thread>
#include <spdlog/spdlog.h>

// main.cpp는 진입점이라 using 허용
using namespace edge;

std::atomic<bool> g_running{true};
void on_signal(int) {g_running.store(false);}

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

    preprocess::PreprocessorConfig pp_cfg{};   // 기본값 (yolo=640, depth=518)
    if (!preprocessor->init(pp_cfg)) {
        spdlog::error("Preprocessor init failed");
        return 1;
    }
    spdlog::info("Preprocessor ready: {}", preprocessor->name());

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
                             preprocessed, preprocessed/sec,
                             frame_queue.size(), output_queue.size(),
                             frame_queue.dropped(), output_queue.dropped());
            }
        });

    // ----------------------------------------------
    // 4. display worker (텐서 메타데이터 로그)
    // ----------------------------------------------
    int displayed = 0;
    common::Worker<preprocess::PreprocessorOutput> display_worker(
        "display", output_queue,
        [&](preprocess::PreprocessorOutput out) {
            // 실제 텐서 데이터 읽기는 W3 추론 모듈의 일.
            // 여기선 메타데이터만 로그로 흐름 검증.
            if (++displayed % 30 == 0) {
                spdlog::info("display: frame_id={}, ts_ns={}, "
                             "yolo_tensor={}, depth_tensor={}",
                             out.frame_id, out.timestamp_ns,
                             (void*)out.yolo_tensor, (void*)out.depth_tensor);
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
    display_worker.stop();

    spdlog::info("totals: preprocessed={}, displayed={}, "
                 "drop_frame={}, drop_output={}",
                 preprocessed, displayed,
                 frame_queue.dropped(), output_queue.dropped());

    return 0;
}