#pragma once
#include <gst/gst.h>
#include <gst/app/gstappsink.h>
#include <opencv2/opencv.hpp>
#include <atomic>
#include <functional>
#include <string>

#include "common/frame_handle.hpp"

namespace edge::capture {

class FrameGrabber {
public:
    using FrameCallback = std::function<void(const common::FrameHandle&)>;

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

    std::atomic<int> frame_counter_{0};//frame_id 부여용
};

} // namespace edge::capture