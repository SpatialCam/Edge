#include "config/pipeline_config.hpp"
#include "capture/frame_grabber.hpp"
#include "common/dotenv.hpp"
#include "common/bounded_queue.hpp"
#include "common/worker.hpp"
#include "common/logger.hpp"

#include <opencv2/opencv.hpp>
#include <atomic>
#include <csignal>
#include <iostream>
#include <chrono>
#include <thread>
#include <spdlog/spdlog.h>

std::atomic<bool> g_running{true};
void on_signal(int) {g_running.store(false);}

int main() {
    load_dotenv();
    init_logger();

    auto cfg = PipelineConfig::from_env();

    std::signal(SIGINT, on_signal);

    BoundedQueue<cv::Mat> frame_queue(2, BoundedQueue<cv::Mat>::DropPolicy::DropOldest);

    int processed = 0;
    auto t0 = std::chrono::steady_clock::now();

    Worker<cv::Mat> display_worker("display", frame_queue,
    [&](cv::Mat frame) {
            cv::imshow("preview", frame);
            cv::waitKey(1);

            if (++processed % 30 == 0) {
                auto now = std::chrono::steady_clock::now();
                double sec = std::chrono::duration<double>(now - t0).count();

                spdlog::info("processed={}, fps={.2f}, queue={}, dropped={}",
                    processed, processed/sec, frame_queue.size(), frame_queue.dropped());
            }
        });

    FrameGrabber grabber(cfg.pipeline_str);
    grabber.set_callback([&](const cv::Mat& frame) {
        // 여기에 나중에 YOLO/Depth 추론 붙일 거임
        frame_queue.push(frame.clone());
    });

    display_worker.start();
    if (!grabber.start()) {
        spdlog::error("grabber start failed");
        return 1;
    }

    spdlog::info("running.. Ctrl+C to quit");
    while (g_running.load()) {
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }

    spdlog::info("shutting down");
    grabber.stop();
    display_worker.stop();   // 큐 shutdown + 스레드 join

    spdlog::info("total processed={}, dropped={}", processed, frame_queue.dropped());

    return 0;
}