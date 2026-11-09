#include "capture/frame_grabber.hpp"
#include "capture/jpeg_sof.hpp"
#include "common/frame_handle.hpp"

#include <spdlog/spdlog.h>
#include <algorithm>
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
    bus_ = gst_element_get_bus(p);
    return true;
}

bool FrameGrabber::start() {
    // 재시작(입력 끊김 후 메인 루프가 다시 부름)에도 쓰인다 → 이전 파이프라인이 남아 있으면 먼저 정리.
    // 새 파이프라인은 문자열에서 처음부터 다시 만든다: 오류를 낸 파이프라인을 NULL→PLAYING 으로
    // 되돌리는 것보다 장치 재열기·caps 재협상이 확실하다.
    stop();
    bool ok = launch(pipeline_str_);
    if (!ok && !fallback_str_.empty()) {
        // 클립 분기만 문제인 경우(x264enc 미설치 = gst-plugins-ugly 없음 등) 추론은 살린다.
        spdlog::warn("gst: primary pipeline failed -> retrying without clip branch "
                     "(clips disabled; check gstreamer1.0-plugins-ugly for x264enc)");
        ok = launch(fallback_str_);
    }
    if (!ok) return false;

    // PLAYING 전에 건다: 첫 프레임(가장 caps 를 어기기 쉬운 프레임)부터 검사해야 한다
    install_guard();

    g_signal_connect(appsink_, "new-sample",
                     G_CALLBACK(&FrameGrabber::on_new_sample), this);
    if (clipsink_) {
        g_signal_connect(clipsink_, "new-sample",
                         G_CALLBACK(&FrameGrabber::on_new_packet), this);
        spdlog::info("gst: clip branch present (appsink 'clipsink')");
    } else {
        spdlog::warn("gst: no 'clipsink' in pipeline -> event clips disabled");
    }

    // watchdog 기준 시각: 첫 프레임 전까지는 start 시각부터 센다. PLAYING 전에 찍어야
    // 곧바로 도착하는 첫 프레임이 이 값보다 뒤가 된다(has_frame_since_start).
    started_ns_ = steadyNowNs();

    GstStateChangeReturn ret = gst_element_set_state(pipeline_, GST_STATE_PLAYING);
    if (ret == GST_STATE_CHANGE_FAILURE) {
        // 원인은 bus 의 ERROR 메시지에 있다(예: v4l2src "Cannot identify device") → 꺼내서 남긴다.
        std::string why = "unknown";
        if (bus_) {
            if (GstMessage* m = gst_bus_pop_filtered(bus_, GST_MESSAGE_ERROR)) {
                GError* e = nullptr;
                gst_message_parse_error(m, &e, nullptr);
                why = std::string(GST_OBJECT_NAME(GST_MESSAGE_SRC(m))) + ": " + (e ? e->message : "?");
                if (e) g_error_free(e);
                gst_message_unref(m);
            }
        }
        // warn: 호출자(main 입력 감시)가 첫 실패는 error, 재시도 실패는 warn 으로 따로 보고한다.
        // 여기서 error 를 찍으면 장치가 빠진 동안 5 s 마다 error 가 쌓인다.
        spdlog::warn("gst failed to set PLAYING ({})", why);
        stop();   // 재시도할 수 있게 반쯤 연 파이프라인을 남기지 않는다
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
        // streaming thread 가 멈춘 뒤라 카운터가 확정값. probe 는 pipeline 과 함께 사라진다.
        if (guard_installed_) log_guard_summary("at stop");
        if (clipsink_) { gst_object_unref(clipsink_); clipsink_ = nullptr; }
        if (appsink_)  { gst_object_unref(appsink_);  appsink_  = nullptr; }
        if (bus_)      { gst_object_unref(bus_);      bus_      = nullptr; }
        gst_object_unref(pipeline_);
        pipeline_ = nullptr;
        guard_installed_ = false;
    }
}

void FrameGrabber::install_guard() {
    // 카운터는 run 단위: 재시작마다 "이번 시작에서 몇 장 버렸나"를 따로 본다
    guard_passed_ = 0;
    guard_no_sof_ = 0;
    guard_size_ = 0;
    guard_mid_warned_ = false;
    guard_installed_ = false;

    GstElement* g = gst_bin_get_by_name(GST_BIN(pipeline_), "mjpeg_guard");
    if (!g) return;   // MJPEG 소스가 아님 — 가드 없음이 정상
    GstPad* pad = gst_element_get_static_pad(g, "sink");
    if (pad) {
        // BUFFER 만: caps/segment 이벤트는 그대로 통과. v4l2src 는 버퍼를 한 장씩 push 한다(리스트 아님).
        gst_pad_add_probe(pad, GST_PAD_PROBE_TYPE_BUFFER, &FrameGrabber::on_guard_probe, this, nullptr);
        gst_object_unref(pad);
        guard_installed_ = true;
        spdlog::info("gst: mjpeg guard on (drop frames with no SOF or SOF size != caps)");
    } else {
        spdlog::warn("gst: 'mjpeg_guard' has no sink pad -> guard off");
    }
    gst_object_unref(g);
}

GstPadProbeReturn FrameGrabber::on_guard_probe(GstPad* pad, GstPadProbeInfo* info, gpointer user_data) {
    auto* self = static_cast<FrameGrabber*>(user_data);
    GstBuffer* buf = GST_PAD_PROBE_INFO_BUFFER(info);
    if (!buf) return GST_PAD_PROBE_OK;

    // 기대 크기 = 이 패드에 협상된 image/jpeg caps. sticky caps 의 ref 만 얻는 것이라 프레임당 비용 미미.
    // caps 에 크기가 없으면(사용자 PIPELINE_STR 이 크기를 안 박은 경우) SOF 유무만 본다.
    int exp_w = 0, exp_h = 0;
    if (GstCaps* caps = gst_pad_get_current_caps(pad)) {
        if (const GstStructure* s = gst_caps_get_structure(caps, 0)) {
            gst_structure_get_int(s, "width", &exp_w);
            gst_structure_get_int(s, "height", &exp_h);
        }
        gst_caps_unref(caps);
    }

    // 헤더만 보면 되지만 v4l2src MJPEG 버퍼는 system memory(mmap) → map 은 복사 없음
    JpegSof sof;
    GstMapInfo map;
    if (gst_buffer_map(buf, &map, GST_MAP_READ)) {
        sof = probe_jpeg_sof(map.data, map.size);
        gst_buffer_unmap(buf, &map);
    }

    const bool no_sof = sof.status != JpegSof::Status::Ok;
    const bool bad_size = !no_sof && exp_w > 0 && exp_h > 0 &&
                          (sof.width != exp_w || sof.height != exp_h);
    if (!no_sof && !bad_size) {
        // 첫 통과 프레임: 이번 시작에서 버린 게 있으면 한 줄로 보고
        if (self->guard_passed_.fetch_add(1, std::memory_order_relaxed) == 0)
            self->log_guard_summary("at stream start");
        return GST_PAD_PROBE_OK;
    }

    if (no_sof) {
        ++self->guard_no_sof_;
    } else {
        ++self->guard_size_;
        self->guard_bad_w_ = sof.width;  self->guard_bad_h_ = sof.height;
        self->guard_exp_w_ = exp_w;      self->guard_exp_h_ = exp_h;
    }
    // 통과 이후 drop = 시작 결함이 아닌 스트림 중간 손상(케이블/전원 등). 반복되면 로그 폭주 → run 당 1회
    if (self->guard_passed_.load(std::memory_order_relaxed) > 0 &&
        !self->guard_mid_warned_.exchange(true)) {
        if (no_sof)
            spdlog::warn("mjpeg guard: mid-stream frame without SOF dropped (further drops counted, logged at stop)");
        else
            spdlog::warn("mjpeg guard: mid-stream frame {}x{} != caps {}x{} dropped "
                         "(further drops counted, logged at stop)", sof.width, sof.height, exp_w, exp_h);
    }
    // DROP: 버퍼를 unref → v4l2src 풀로 돌아간다. 디코더는 이 프레임을 보지 않는다.
    return GST_PAD_PROBE_DROP;
}

void FrameGrabber::log_guard_summary(const char* when) const {
    const std::uint64_t ns = guard_no_sof_.load(), sz = guard_size_.load();
    if (ns + sz == 0) return;
    std::string detail = "no SOF " + std::to_string(ns) + ", size mismatch " + std::to_string(sz);
    if (sz > 0)
        detail += " (last " + std::to_string(guard_bad_w_.load()) + "x" + std::to_string(guard_bad_h_.load())
                + ", expected " + std::to_string(guard_exp_w_.load()) + "x" + std::to_string(guard_exp_h_.load()) + ")";
    spdlog::info("mjpeg guard: dropped {} frame(s) {}: {}; passed {}", ns + sz, when, detail,
                 guard_passed_.load());
}

FrameGrabber::GuardStats FrameGrabber::guard_stats() const {
    GuardStats s;
    s.installed = guard_installed_;
    s.passed = guard_passed_.load();
    s.dropped_no_sof = guard_no_sof_.load();
    s.dropped_size = guard_size_.load();
    return s;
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

FrameGrabber::InputCheck FrameGrabber::poll(std::uint64_t stall_ns) {
    InputCheck r;
    if (!pipeline_ || !bus_) return r;

    // ERROR/EOS 만 꺼낸다. pop_filtered 는 그 앞의 다른 메시지를 버린다 → bus 가 쌓이지 않는다.
    // 한 번에 하나만 보고: 오류가 나면 호출자가 곧 stop() 하므로 뒤 메시지는 의미가 없다.
    if (GstMessage* m = gst_bus_pop_filtered(
            bus_, static_cast<GstMessageType>(GST_MESSAGE_ERROR | GST_MESSAGE_EOS))) {
        const char* src = GST_OBJECT_NAME(GST_MESSAGE_SRC(m));
        if (GST_MESSAGE_TYPE(m) == GST_MESSAGE_EOS) {
            r.status = InputStatus::Eos;
            r.detail = std::string("end of stream from ") + (src ? src : "?");
        } else {
            GError* e = nullptr;
            gchar* dbg = nullptr;
            gst_message_parse_error(m, &e, &dbg);
            r.status = InputStatus::Error;
            r.detail = std::string(src ? src : "?") + ": " + (e ? e->message : "?");
            if (dbg) {
                // debug 문자열은 소스 경로·함수명이 붙어 길다 → 진단에 충분한 앞부분만
                std::string d(dbg);
                if (d.size() > 200) d = d.substr(0, 200) + "...";
                r.detail += " (" + d + ")";
            }
            if (e) g_error_free(e);
            g_free(dbg);
        }
        gst_message_unref(m);
        return r;
    }

    const std::uint64_t now = steadyNowNs();
    const std::uint64_t last = std::max(last_frame_ns_.load(std::memory_order_relaxed), started_ns_);
    if (now > last && now - last > stall_ns) {
        r.status = InputStatus::Stalled;
        r.detail = "no frame for " + std::to_string((now - last) / 1'000'000) + " ms"
                 + (has_frame_since_start() ? "" : " since start");
    }
    return r;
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
    self->last_frame_ns_.store(now_ns, std::memory_order_relaxed);   // 입력 watchdog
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