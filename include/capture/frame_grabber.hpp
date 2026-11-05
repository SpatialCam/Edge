#pragma once
#include <gst/gst.h>
#include <gst/app/gstappsink.h>
#include <opencv2/opencv.hpp>
#include <atomic>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>

#include "capture/encoded_packet.hpp"
#include "common/frame_handle.hpp"

namespace edge::capture {

class FrameGrabber {
public:
    using FrameCallback = std::function<void(const common::FrameHandle&)>;
    // 클립 분기 패킷. GStreamer streaming thread 에서 호출 — 빨리 반환할 것
    // (오래 잡으면 clipsink → 인코더가 막히고, 그 앞 leaky queue 가 raw 프레임을 버린다).
    using PacketCallback = std::function<void(EncodedPacket&&)>;

    /**
     * @param pipeline_str  기본 파이프라인. appsink "sink"(추론) 필수, "clipsink"(클립) 선택.
     * @param fallback_str  기본 파이프라인 생성 실패 시 재시도할 파이프라인(클립 분기 없는 것).
     *                      x264enc(gst-plugins-ugly) 미설치처럼 클립 분기만 문제일 때
     *                      추론까지 멈추지 않게 한다. 빈 값 = 재시도 없음.
     */
    explicit FrameGrabber(const std::string& pipeline_str,
                          const std::string& fallback_str = "");
    ~FrameGrabber();

    bool start();
    void stop();
    void set_callback(FrameCallback cb) { on_frame_ = std::move(cb); }
    void set_packet_callback(PacketCallback cb) { on_packet_ = std::move(cb); }

    // start() 후 유효. 실제 실행 중인 파이프라인에 "clipsink" 가 있는가.
    bool has_clip_branch() const { return clipsink_ != nullptr; }

    /**
     * 프레임/패킷 "나이" = 콜백 도착 시각 − PTS 환산 캡처 시각 (평균, 호출 시 리셋, 음수 = PTS 보다 먼저 도착).
     *   frame_ms  : 추론 분기 — FrameHandle.timestamp_ns(=콜백 now) 가 실제 캡처보다 늦은 정도.
     *               이벤트 시각(프레임 기준)과 클립 패킷 시각(PTS 기준)의 정렬 오차가 이 값이다.
     *   packet_ms : 클립 분기 — 변환 + 인코더 지연.
     */
    struct AgeStats {
        double frame_ms = 0.0;
        double packet_ms = 0.0;
        std::uint64_t frames = 0;
        std::uint64_t packets = 0;
    };
    AgeStats take_age_stats();

private:
    static GstFlowReturn on_new_sample(GstAppSink* sink, gpointer user_data);
    static GstFlowReturn on_new_packet(GstAppSink* sink, gpointer user_data);
    bool launch(const std::string& desc);
    // 샘플 PTS → steady_clock ns. PTS/clock 이 없으면 nullopt.
    std::optional<std::uint64_t> ptsToSteadyNs(GstSample* sample, std::uint64_t steady_now_ns) const;

    std::string pipeline_str_;
    std::string fallback_str_;
    GstElement* pipeline_ = nullptr;
    GstElement* appsink_  = nullptr;
    GstElement* clipsink_ = nullptr;
    FrameCallback on_frame_;
    PacketCallback on_packet_;
    std::atomic<bool> running_{false};

    std::atomic<int> frame_counter_{0};//frame_id 부여용

    // 나이 합은 부호 있음: 다른 분기가 재생 속도를 맞추면 PTS 보다 먼저 도착(음수)할 수 있다
    std::atomic<std::int64_t> frame_age_sum_ns_{0};
    std::atomic<std::uint64_t> frame_age_n_{0};
    std::atomic<std::int64_t> packet_age_sum_ns_{0};
    std::atomic<std::uint64_t> packet_age_n_{0};
};

} // namespace edge::capture