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
     * 입력 상태 점검 (REQ-01 예외: 영상 입력 끊김 감지). 메인 루프가 주기적으로 호출한다.
     *   Error   : bus ERROR (장치 분리, 협상 실패, 디코드 오류 등). detail = 원인 element + 메시지
     *   Eos     : bus EOS (파일 끝, 소스가 스트림을 닫음)
     *   Stalled : stall_ns 동안 추론 분기 프레임이 없음. bus 메시지 없이 조용히 멈추는 소스
     *             (USB 케이블 분리 일부, 네트워크 소스 hang) 대비. start() 직후엔 start 시각부터 센다.
     * bus 는 별도 스레드(GMainLoop) 없이 여기서 비운다: 빈 bus pop + 시각 비교 = 수십 ns [실측-컨테이너].
     * ERROR/EOS 외 메시지(state-changed 등)는 버린다 — 읽는 쪽이 없으면 bus 에 남아 있던 것들.
     * 파이프라인이 없으면(stop 후) Ok. 상태를 바꾸지 않는다 — 재시작은 호출자가 stop()/start() 로.
     */
    enum class InputStatus { Ok, Error, Eos, Stalled };
    struct InputCheck {
        InputStatus status = InputStatus::Ok;
        std::string detail;
    };
    InputCheck poll(std::uint64_t stall_ns);

    // start() 이후 추론 분기 프레임이 한 장이라도 왔는가 (재시작 성공 판정용).
    bool has_frame_since_start() const {
        return last_frame_ns_.load(std::memory_order_relaxed) > started_ns_;
    }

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

    /**
     * MJPEG 프레임 가드 (usb_mjpeg). 파이프라인에 `identity name=mjpeg_guard` 가 있으면 start() 가
     * 그 sink 패드에 buffer probe 를 건다 → 디코더 앞에서 JPEG SOF 를 읽어
     *   SOF 없음(깨진 프레임) 또는 크기 ≠ 패드 caps(image/jpeg width/height) 이면 DROP.
     * 카메라가 시작 프레임에서 caps 를 어기면(이전 모드 1080p, 깨진 JPEG) nvv4l2decoder 가 잘못된
     * 크기로 출력 표면을 잡아 NVMM 이 샌다 [실측-Jetson A7C II] — 장치 설정과 무관한 방어선.
     * 이름으로 찾으므로 PIPELINE_STR 사용자도 같은 identity 를 넣으면 가드가 걸린다.
     * 카운터는 start() 마다 0 으로. 값은 streaming thread 가 쓰고 아무 스레드에서나 읽는다.
     */
    struct GuardStats {
        bool installed = false;
        std::uint64_t passed = 0;
        std::uint64_t dropped_no_sof = 0;     // SOI 없음 / SOF 없음 / 잘린 헤더
        std::uint64_t dropped_size = 0;       // SOF 크기 ≠ caps
    };
    GuardStats guard_stats() const;

private:
    static GstPadProbeReturn on_guard_probe(GstPad* pad, GstPadProbeInfo* info, gpointer user_data);
    void install_guard();
    void log_guard_summary(const char* when) const;
    static GstFlowReturn on_new_sample(GstAppSink* sink, gpointer user_data);
    static GstFlowReturn on_new_packet(GstAppSink* sink, gpointer user_data);
    bool launch(const std::string& desc);
    // 샘플 PTS → steady_clock ns. PTS/clock 이 없으면 nullopt.
    std::optional<std::uint64_t> ptsToSteadyNs(GstSample* sample, std::uint64_t steady_now_ns) const;

    std::string pipeline_str_;
    std::string fallback_str_;
    GstElement* pipeline_ = nullptr;
    GstBus* bus_ = nullptr;           // pipeline_ 의 bus (ref 보유, stop 에서 해제)
    GstElement* appsink_  = nullptr;
    GstElement* clipsink_ = nullptr;
    FrameCallback on_frame_;
    PacketCallback on_packet_;
    std::atomic<bool> running_{false};

    std::atomic<int> frame_counter_{0};//frame_id 부여용

    // 입력 watchdog. streaming thread 가 프레임마다 store(relaxed 1회), 메인 루프가 poll 에서 load.
    // started_ns_ 는 start() 에서만 쓰고 poll 은 같은 메인 스레드라 atomic 불필요.
    std::atomic<std::uint64_t> last_frame_ns_{0};
    std::uint64_t started_ns_ = 0;

    // 나이 합은 부호 있음: 다른 분기가 재생 속도를 맞추면 PTS 보다 먼저 도착(음수)할 수 있다
    std::atomic<std::int64_t> frame_age_sum_ns_{0};
    std::atomic<std::uint64_t> frame_age_n_{0};
    std::atomic<std::int64_t> packet_age_sum_ns_{0};
    std::atomic<std::uint64_t> packet_age_n_{0};

    // MJPEG 가드. installed 는 start()(메인 스레드)에서만 바뀐다 — probe 가 걸리기 전.
    bool guard_installed_ = false;
    std::atomic<std::uint64_t> guard_passed_{0};
    std::atomic<std::uint64_t> guard_no_sof_{0};
    std::atomic<std::uint64_t> guard_size_{0};
    // 마지막으로 버린 크기 불일치 프레임의 SOF 크기 / 그때의 기대 크기 (로그용, 정확한 동기화 불필요)
    std::atomic<int> guard_bad_w_{0}, guard_bad_h_{0}, guard_exp_w_{0}, guard_exp_h_{0};
    std::atomic<bool> guard_mid_warned_{false};   // 첫 통과 이후 drop 은 run 당 warn 1회
};

} // namespace edge::capture