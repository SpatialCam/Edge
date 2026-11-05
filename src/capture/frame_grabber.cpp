#include "capture/frame_grabber.hpp"
#include "common/frame_handle.hpp"

#include <spdlog/spdlog.h>
#include <chrono>

namespace edge::capture {

namespace {
    std::uint64_t steadyNowNs() {
        return static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count());
    }
}

FrameGrabber::FrameGrabber(const std::string& pipeline_str, const std::string& fallback_str)
    : pipeline_str_(pipeline_str), fallback_str_(fallback_str) {
    gst_init(nullptr, nullptr);
}

FrameGrabber::~FrameGrabber() {
    stop();
}

bool FrameGrabber::launch(const std::string& desc) {
    GError* err = nullptr;
    GstElement* p = gst_parse_launch(desc.c_str(), &err);
    // gst_parse_launch 는 오류가 있어도 부분 구성된 bin 을 돌려줄 수 있다 → err 가 있으면 실패로 본다
    if (err || !p) {
        spdlog::error("gst parse failed: {}", err ? err->message : "unknown");
        if (err) g_error_free(err);
        if (p) gst_object_unref(p);
        return false;
    }

    GstElement* sink = gst_bin_get_by_name(GST_BIN(p), "sink");
    if (!sink) {
        spdlog::error("gst appsink 'sink' not found in pipeline");
        gst_object_unref(p);
        return false;
    }
    pipeline_ = p;
    appsink_ = sink;
    clipsink_ = gst_bin_get_by_name(GST_BIN(p), "clipsink");   // 없어도 됨 (클립 끔)
    return true;
}

bool FrameGrabber::start() {
    bool ok = launch(pipeline_str_);
    if (!ok && !fallback_str_.empty()) {
        // 클립 분기만 문제인 경우(x264enc 미설치 = gst-plugins-ugly 없음 등) 추론은 살린다.
        spdlog::warn("gst: primary pipeline failed -> retrying without clip branch "
                     "(clips disabled; check gstreamer1.0-plugins-ugly for x264enc)");
        ok = launch(fallback_str_);
    }
    if (!ok) return false;

    g_signal_connect(appsink_, "new-sample",
                     G_CALLBACK(&FrameGrabber::on_new_sample), this);
    if (clipsink_) {
        g_signal_connect(clipsink_, "new-sample",
                         G_CALLBACK(&FrameGrabber::on_new_packet), this);
        spdlog::info("gst: clip branch present (appsink 'clipsink')");
    } else {
        spdlog::warn("gst: no 'clipsink' in pipeline -> event clips disabled");
    }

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
        // NULL 상태 전이가 끝나면 streaming thread 가 멈춰 콜백이 더 오지 않는다
        gst_element_set_state(pipeline_, GST_STATE_NULL);
        if (clipsink_) { gst_object_unref(clipsink_); clipsink_ = nullptr; }
        if (appsink_)  { gst_object_unref(appsink_);  appsink_  = nullptr; }
        gst_object_unref(pipeline_);
        pipeline_ = nullptr;
    }
}

std::optional<std::uint64_t> FrameGrabber::ptsToSteadyNs(GstSample* sample,
                                                         std::uint64_t steady_now_ns) const {
    // PTS(스트림 시간) → running time → pipeline clock 시각(base_time + running).
    // 그 시각이 "지금 clock" 보다 얼마나 과거인가(age)를 steady 현재에서 빼서 환산한다.
    // clock 종류(system monotonic / 오디오 / 네트워크)에 의존하지 않는다 — 간격만 쓰므로.
    GstBuffer* buf = gst_sample_get_buffer(sample);
    const GstSegment* seg = gst_sample_get_segment(sample);
    if (!buf || !seg || !GST_BUFFER_PTS_IS_VALID(buf)) return std::nullopt;

    const GstClockTime running =
        gst_segment_to_running_time(seg, GST_FORMAT_TIME, GST_BUFFER_PTS(buf));
    if (!GST_CLOCK_TIME_IS_VALID(running)) return std::nullopt;

    GstClock* clk = gst_element_get_clock(pipeline_);   // ref 반환
    if (!clk) return std::nullopt;
    const GstClockTime now_clock = gst_clock_get_time(clk);
    gst_object_unref(clk);

    const GstClockTime at_clock = gst_element_get_base_time(pipeline_) + running;
    // 부호 있는 차: sync=false 분기(clipsink)는 파일 소스처럼 다른 분기가 재생 속도를 맞출 때
    // 자기 PTS 시각보다 먼저 도착한다(미래). 0 으로 자르면 그만큼 도착 시각으로 뭉개진다.
    const std::int64_t age = static_cast<std::int64_t>(now_clock) - static_cast<std::int64_t>(at_clock);
    const std::int64_t steady = static_cast<std::int64_t>(steady_now_ns) - age;
    return steady > 0 ? static_cast<std::uint64_t>(steady) : 0;
}

FrameGrabber::AgeStats FrameGrabber::take_age_stats() {
    AgeStats s;
    const std::int64_t fs = frame_age_sum_ns_.exchange(0);
    const std::uint64_t fn = frame_age_n_.exchange(0);
    const std::int64_t ps = packet_age_sum_ns_.exchange(0);
    const std::uint64_t pn = packet_age_n_.exchange(0);
    s.frames = fn;
    s.packets = pn;
    s.frame_ms = fn ? static_cast<double>(fs) / static_cast<double>(fn) / 1e6 : 0.0;
    s.packet_ms = pn ? static_cast<double>(ps) / static_cast<double>(pn) / 1e6 : 0.0;
    return s;
}

GstFlowReturn FrameGrabber::on_new_sample(GstAppSink* sink, gpointer user_data) {
    auto* self = static_cast<FrameGrabber*>(user_data);
    GstSample* sample = gst_app_sink_pull_sample(sink);
    if (!sample) return GST_FLOW_ERROR;

    // 이벤트 시각의 기준은 기존대로 콜백 도착 시각(now). PTS 환산은 정렬 오차 계측에만 쓴다.
    const std::uint64_t now_ns = steadyNowNs();
    if (const auto pts = self->ptsToSteadyNs(sample, now_ns)) {
        self->frame_age_sum_ns_ += static_cast<std::int64_t>(now_ns) - static_cast<std::int64_t>(*pts);
        ++self->frame_age_n_;
    }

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
            fh.timestamp_ns = now_ns;

            self->on_frame_(fh);
        }

        gst_buffer_unmap(buf, &map);

    }
    gst_sample_unref(sample);
    return GST_FLOW_OK;
}

GstFlowReturn FrameGrabber::on_new_packet(GstAppSink* sink, gpointer user_data) {
    auto* self = static_cast<FrameGrabber*>(user_data);
    GstSample* sample = gst_app_sink_pull_sample(sink);
    if (!sample) return GST_FLOW_ERROR;

    const std::uint64_t now_ns = steadyNowNs();
    GstBuffer* buf = gst_sample_get_buffer(sample);
    if (buf && self->on_packet_) {
        EncodedPacket pkt;
        // PTS 가 없으면(비정상 — x264enc 는 입력 PTS 를 보존) 도착 시각으로 대체
        const auto pts = self->ptsToSteadyNs(sample, now_ns);
        pkt.pts_steady_ns = pts.value_or(now_ns);
        if (pts) {
            self->packet_age_sum_ns_ += static_cast<std::int64_t>(now_ns) - static_cast<std::int64_t>(*pts);
            ++self->packet_age_n_;
        }
        pkt.duration_ns = GST_BUFFER_DURATION_IS_VALID(buf) ? GST_BUFFER_DURATION(buf) : 0;
        pkt.keyframe = !GST_BUFFER_FLAG_IS_SET(buf, GST_BUFFER_FLAG_DELTA_UNIT);

        GstMapInfo map;
        if (gst_buffer_map(buf, &map, GST_MAP_READ)) {
            pkt.data.assign(map.data, map.data + map.size);
            gst_buffer_unmap(buf, &map);
            self->on_packet_(std::move(pkt));
        }
    }
    gst_sample_unref(sample);
    return GST_FLOW_OK;
}

} // namespace edge::capture