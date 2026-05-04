#include "pipeline_config.hpp"
#include "frame_grabber.hpp"
#include "dotenv.hpp"
#include <opencv2/opencv.hpp>
#include <iostream>
#include <chrono>
#include <thread>

int main() {
    load_dotenv();
    auto cfg = PipelineConfig::from_env();
    FrameGrabber grabber(cfg.pipeline_str);

    int frame_count = 0;
    auto t0 = std::chrono::steady_clock::now();

    grabber.set_callback([&](const cv::Mat& frame) {
        // 여기에 나중에 YOLO/Depth 추론 붙일 거임
        cv::imshow("preview", frame);
        cv::waitKey(1);

        if (++frame_count % 30 == 0) {
            auto now = std::chrono::steady_clock::now();
            double sec = std::chrono::duration<double>(now - t0).count();
            std::cout << "[fps] " << frame_count / sec << "\n";
        }
    });

    if (!grabber.start()) return 1;

    std::cout << "press Ctrl+C to quit\n";
    while (true) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    return 0;
}