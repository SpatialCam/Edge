#include "capture/frame_grabber.hpp"
#include "common/frame_handle.hpp"

#include <spdlog/spdlog.h>
#include <chrono>

namespace edge::capture {

FrameGrabber::FrameGrabber(const std::string& pipeline_str)
    : pipeline_str_(pipeline_str) {
    gst_init(nullptr, nullptr);
}

FrameGrabber::~FrameGrabber() {
    stop();
}

bool FrameGrabber::start() {
    GError* err = nullptr;
    pipeline_ = gst_parse_launch(pipeline_str_.c_str(), &err);
    if (!pipeline_) {
        spdlog::error("gst parse failed: {}", err ? err->message : "unknown");
        if (err) g_error_free(err);
        return false;
    }

    appsink_ = gst_bin_get_by_name(GST_BIN(pipeline_), "sink");
    if (!appsink_) {

        spdlog::error("gst appsink 'sink' not found in pipeline");
        return false;
    }

    g_signal_connect(appsink_, "new-sample",
                     G_CALLBACK(&FrameGrabber::on_new_sample), this);

    GstStateChangeReturn ret = gst_element_set_state(pipeline_, GST_STATE_PLAYING);
    if (ret == GST_STATE_CHANGE_FAILURE) {
        spdlog::error("gst failed to set PLAYING");
        return false;
    }

    running_ = true;
    return true;
}

void FrameGrabber::stop() {
    running_ = false;
    if (pipeline_) {
        gst_element_set_state(pipeline_, GST_STATE_NULL);
        gst_object_unref(pipeline_);
        pipeline_ = nullptr;
    }
}

GstFlowReturn FrameGrabber::on_new_sample(GstAppSink* sink, gpointer user_data) {
    auto* self = static_cast<FrameGrabber*>(user_data);
    GstSample* sample = gst_app_sink_pull_sample(sink);
    if (!sample) return GST_FLOW_ERROR;

    GstBuffer* buf = gst_sample_get_buffer(sample);
    GstCaps*   caps = gst_sample_get_caps(sample);
    GstStructure* s = gst_caps_get_structure(caps, 0);

    int width = 0, height = 0;
    gst_structure_get_int(s, "width",  &width);
    gst_structure_get_int(s, "height", &height);

    GstMapInfo map;
    if (gst_buffer_map(buf, &map, GST_MAP_READ)) {
       //Gstreamer 버퍼를 가리키는 임시 Mat
        cv::Mat frame(height, width, CV_8UC3, (void *)map.data);

        if (self->on_frame_) {
            common::FrameHandle fh;
            fh.type = common::FrameType::CPU_BGR;
            fh.cpu_mat = frame.clone();
            fh.width = width;
            fh.height = height;
            fh.frame_id = self->frame_counter_.fetch_add(1);
            fh.timestamp_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()
                ).count();

            self->on_frame_(fh);
        }

        gst_buffer_unmap(buf, &map);

    }
    gst_sample_unref(sample);
    return GST_FLOW_OK;
}

} // namespace edge::capture