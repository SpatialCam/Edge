#pragma once
#include <gst/gst.h>
#include <gst/app/gstappsink.h>
#include <opencv2/opencv.hpp>
#include <atomic>
#include <functional>
#include <string>

namespace edge::capture {

class FrameGrabber {
public:
    using FrameCallback = std::function<void(const cv::Mat&)>;

    explicit FrameGrabber(const std::string& pipeline_str);
    ~FrameGrabber();

    bool start();
    void stop();
    void set_callback(FrameCallback cb) { on_frame_ = std::move(cb); }

private:
    static GstFlowReturn on_new_sample(GstAppSink* sink, gpointer user_data);

    std::string pipeline_str_;
    GstElement* pipeline_ = nullptr;
    GstElement* appsink_  = nullptr;
    FrameCallback on_frame_;
    std::atomic<bool> running_{false};
};

} // namespace edge::capture