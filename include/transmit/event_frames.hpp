#pragma once

#include "graph/spatio_temporal_graph.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <new>
#include <string>
#include <utility>
#include <variant>
#include <vector>

// 이벤트에 싣는 프레임(클립 대표 이미지 keyframe, UnknownDetected 의 장면 scene) — 축소·JPEG 규칙을 한곳에 둔다.
// 두 이미지가 같은 축소·같은 품질이어야 한다(Proto UnknownData.scene_jpeg 주석) → 같은 함수를 쓴다.
// header-only: orchestrator(main)·매퍼·자가 검증이 같은 코드를 쓴다. proto·gRPC 무관.
// 이미지는 엣지의 파일·로그에 쓰지 않는다(로그는 크기만). 직렬화된 레코드에 실려 보낼 때까지 Redis outbox 에
// 머물고(Redis 의 AOF 가 디스크에 쓴다), 서버가 받으면 지워진다. dead-letter 로 가는 레코드에서는 장면을 뺀다
// (transmit::stripSceneForDeadLetter).
// 한계(AOF): 원본 bytes 는 append 때 이미 AOF 에 기록된다. 전송 뒤 제거·dead-letter 로 옮기며 장면을 빼는 것은
// Redis 의 메모리(자료구조)에서만 지우는 것이고, AOF 파일에는 다음 AOF rewrite(BGREWRITEAOF, 또는
// auto-aof-rewrite-percentage/min-size 조건)까지 그 bytes 가 남는다. Jetson 의 Redis 는 6.0.16(단일 AOF 파일).
// 디스크에서 확실히 없애려면 rewrite 가 돌아야 한다 — 운영 설정의 몫(Redis 설정은 이 코드가 바꾸지 않는다).
namespace edge::transmit {

    // 대표 이미지·장면 JPEG 품질. 640x360 에서 대략 30–80 KB.
    inline constexpr int kFrameJpegQuality = 80;

    // scene_jpeg 에 크기 상한은 없다(사용자 결정 12-04): 장면을 비우는 경우는 프레임 없음·인코딩 실패뿐이다.
    // 크기는 CLIP_WIDTH/HEIGHT 가 정한다(640x360 에서 30–110 KB). 수신 쪽 상한(12-04 확인): 서버 gRPC 16 MiB —
    // 넘으면 RESOURCE_EXHAUSTED 가 돌아오고 EventForwarder 의 큰 레코드 안전망이 다룬다. nginx edge 블록은 600m —
    // 넘으면 413 이고 grpc-status 로 바뀌지 않아 Permanent(바로 dead-letter)가 된다.

    // 클립 해상도 안에 비율 유지 축소(원본보다 키우지 않음). 결과는 새 버퍼라 원본 프레임(display 가 그 위에
    // 박스를 그림)과 공유하지 않는다. 빈 입력·잘못된 크기 → 빈 Mat.
    inline cv::Mat downscaleToFit(const cv::Mat& frame, int max_w, int max_h) {
        if (frame.empty() || max_w <= 0 || max_h <= 0) return {};
        const double s = std::min({1.0, static_cast<double>(max_w) / frame.cols,
                                   static_cast<double>(max_h) / frame.rows});
        if (s >= 1.0) return frame.clone();
        cv::Mat out;
        cv::resize(frame, out, cv::Size(), s, s, cv::INTER_AREA);
        return out;
    }

    // BGR → JPEG bytes. 빈 입력·인코딩 실패(예외 포함) → 빈 문자열 + warn(what = 로그 접두어). 던지지 않는다.
    inline std::string encodeFrameJpeg(const cv::Mat& m, const char* what) {
        if (m.empty()) return {};
        try {
            std::vector<uchar> buf;
            if (cv::imencode(".jpg", m, buf, {cv::IMWRITE_JPEG_QUALITY, kFrameJpegQuality}))
                return std::string(buf.begin(), buf.end());
            spdlog::warn("{}: JPEG encode failed ({}x{})", what, m.cols, m.rows);
        } catch (const cv::Exception& e) {
            spdlog::warn("{}: JPEG encode failed ({}x{}, {})", what, m.cols, m.rows, e.err);
        }
        return {};
    }

    /**
     * outbox 가 밀렸을 때 새 UnknownDetected 의 장면(scene_jpeg)을 싣지 않게 하는 판단(사용자 결정 12-04).
     * 장면이 붙은 레코드는 50–110 KB 다. 서버가 오래 끊기면 outbox(개수 상한 10000)가 그 크기로 차서 Jetson 의
     * 메모리·디스크(Redis AOF)를 먹는다 → 대기 수가 skip_pending 이상이면 장면 없이 넣는다(이벤트·snapshot 은 그대로).
     * 이미 들어간 레코드는 건드리지 않는다. skip_pending 0 = 끔.
     *
     * 부르는 곳: 전송 워커 스레드의 인코더(장면이 있는 UnknownDetected 를 직렬화하기 직전). 대기 수는 저장소의
     * pendingCount()(같은 스레드) — 음수(저장소 사용 불가)면 판단을 미루고 싣는다: 그때 레코드는 메모리 보관(상한 256)으로
     * 간다. 상태 해제는 다음 UnknownDetected 가 올 때 본다(그 사이에는 판단할 일이 없다).
     * 해제는 기준의 90% 아래로 내려와야 한다(hysteresis): 대기 수가 기준 근처에서 오르내릴 때(보내는 속도 ≈ 쌓이는
     * 속도) 건마다 켜짐·꺼짐이 바뀌어 warn/info 가 번갈아 찍히는 것을 막는다. 90%–100% 사이에서는 직전 상태를 유지한다.
     * 로그: 첫 건 warn 1회, 이어지면 log_every 마다 warn 요약(건수), 해제될 때 info 1회.
     * 한 스레드(전송 워커)에서만 쓴다. 누적 건수는 부르는 쪽이 센다(SceneCounters::backlog_skipped).
     */
    class SceneBacklogGuard {
    public:
        using Clock = std::chrono::steady_clock;
        struct Params {
            std::int64_t skip_pending = 1000;
            std::chrono::milliseconds log_every{60000};
        };
        SceneBacklogGuard() = default;
        explicit SceneBacklogGuard(Params p) : p_(p) {}

        // 이번 UnknownDetected 의 장면을 빼야 하는가. pending = 지금 outbox 대기 수(음수 = 모름).
        bool shouldSkip(std::int64_t pending, Clock::time_point now = Clock::now()) {
            if (p_.skip_pending <= 0 || pending < 0) return false;
            if (!active_ && pending < p_.skip_pending) return false;
            if (active_ && pending * 10 < p_.skip_pending * 9) {   // 기준의 90% 아래 = 해제
                active_ = false;
                spdlog::info("scene: outbox backlog is down to {} (< 90% of {}) -> UnknownDetected carries scene_jpeg "
                             "again ({} sent without it)", pending, p_.skip_pending, episode_);
                return false;
            }
            ++episode_;
            ++since_log_;
            if (!active_) {
                active_ = true;
                episode_ = 1;
                since_log_ = 0;
                last_log_ = now;
                spdlog::warn("scene: outbox backlog {} >= {} -> new UnknownDetected events are stored without scene_jpeg "
                             "until it drains (EVENT_SCENE_SKIP_PENDING)", pending, p_.skip_pending);
            } else if (now - last_log_ >= p_.log_every) {
                spdlog::warn("scene: outbox backlog still {} (>= {}), {} more UnknownDetected without scene_jpeg ({} in "
                             "this backlog)", pending, p_.skip_pending, since_log_, episode_);
                since_log_ = 0;
                last_log_ = now;
            }
            return true;
        }
        bool active() const { return active_; }

    private:
        Params p_{};
        bool active_ = false;
        std::uint64_t episode_ = 0, since_log_ = 0;
        Clock::time_point last_log_{};
    };

    // UnknownDetected 장면(scene_jpeg) 계측 — 이 프로세스 누적. 장면 없이 나간 이유를 따로 센다.
    // 쓰는 스레드가 다르다(no_frame·frame_failed = orchestrator, 나머지 = 전송 워커) → atomic.
    struct SceneCounters {
        std::atomic<std::uint64_t> with_scene{0};        // scene_jpeg 를 실어 직렬화한 UnknownDetected
        std::atomic<std::uint64_t> no_frame{0};          // 실을 프레임이 없었다(프레임 없이 닫힘·판정 프레임이 지금 프레임이 아님)
        std::atomic<std::uint64_t> frame_failed{0};      // 축소(resize·clone)가 예외로 실패
        std::atomic<std::uint64_t> encode_failed{0};     // JPEG 인코딩 실패
        std::atomic<std::uint64_t> backlog_skipped{0};   // outbox 가 밀려 일부러 뺌(SceneBacklogGuard)
    };

    /**
     * 인코더가 방금 만든 UnknownDetected 장면 JPEG 을 같은 이벤트의 수용 훅(클립 대표 이미지)이 다시 쓰게 잠깐 들고 있는다.
     * 대표 이미지와 장면은 같은 축소본 버퍼라(attachEventFrames) JPEG 도 같다 → 인코딩 1회.
     *
     * 쓰는 법(EventForwarder::accept 가 이벤트마다 인코더 → 훅 순서로 부른다. 둘 다 전송 워커 스레드 → 잠금 불필요):
     *   인코더: clear() 로 시작 → 직렬화에 성공한 뒤 store(scene, jpeg)
     *   훅    : takeFor(ev.keyframe) — 같은 버퍼면 그 bytes, 아니면 빈 값(호출자가 직접 인코딩). 항상 비운다.
     * 같은 버퍼인지는 픽셀 포인터로만 본다(역참조 안 함). 포인터는 버퍼가 풀리면 다른 이벤트에 다시 쓰일 수 있다 →
     * 인코더가 매번 clear() 로 시작해야 한다: 앞 이벤트의 훅이 불리지 않았어도(인코딩 예외·훅 없음) 남은 것이 다음
     * 이벤트에 쓰이지 않는다. 이미지 bytes 를 이벤트 한 건 처리보다 오래 들고 있지 않는다.
     */
    class SceneJpegMemo {
    public:
        void clear() {
            pixels_ = nullptr;
            jpeg_.clear();
        }
        // scene = 인코딩한 축소본(UnknownData.scene), jpeg = 그 JPEG(빈 값이면 아무것도 기억하지 않는다).
        void store(const cv::Mat& scene, std::string jpeg) {
            clear();
            if (scene.empty() || jpeg.empty()) return;
            pixels_ = scene.data;
            jpeg_ = std::move(jpeg);
        }
        std::string takeFor(const cv::Mat& keyframe) {
            std::string out;
            if (!keyframe.empty() && pixels_ != nullptr && keyframe.data == pixels_) out = std::move(jpeg_);
            clear();
            return out;
        }
        bool empty() const { return pixels_ == nullptr; }

    private:
        const unsigned char* pixels_ = nullptr;
        std::string jpeg_;
    };

    // orchestrator 가 graph 이벤트 1개에 프레임을 싣는다(이벤트마다 1회, graph 가 낸 직후).
    //   current / current_ts_ns : 지금 update() 에 넣은 프레임과 그 시각. 프레임 없이 닫힌 이벤트(endObservation)는 빈 Mat.
    //   clip_wanted             : 이 이벤트가 클립 대상인가(클립 켜짐 + CLIP_EVENT_TYPES).
    //   max_w / max_h           : 클립 해상도(CLIP_WIDTH/HEIGHT) — 대표 이미지·장면의 축소 한계.
    // 규칙:
    //  - graph 가 keyframe 을 넣었으면(얼굴 사진을 기다린 UnknownDetected 의 사진 프레임 원본) 그 프레임을 쓴다.
    //    frame_width/height 도 그 프레임 크기(box 좌표계). 지금 프레임이 아니다.
    //  - 아니면 지금 프레임을 쓰되 이 프레임에서 판정된 이벤트만(judged == current_ts). 늦게 판정된 이벤트
    //    (트랙 소멸 뒤 ENDED·ExitedFrame, F2 보류 ENDED)는 지금 프레임에 주체가 없다 → 싣지 않는다.
    //  - UnknownDetected 는 클립 대상이 아니어도 축소본을 UnknownData.scene 에 싣는다(scene_jpeg). 즉시 보낸 것은
    //    해석 프레임(= snapshot 을 자른 프레임), 기다린 것은 graph 가 고른 사진 프레임 → snapshot·box 와 항상 같은 프레임.
    //  - keyframe 과 scene 은 같은 축소본 버퍼를 공유한다(복사 없음). 클립 대상이 아니면 keyframe 은 비운다.
    //  - 축소(resize·clone)가 예외를 던지면(OpenCV 오류·메모리 부족) 잡아서 warn 만 남기고 장면·대표 이미지를 비운다
    //    — 이벤트는 그대로 나가고, 실시간 경로(orchestrator)는 멈추지 않는다.
    // 원본 해상도 프레임은 여기서 놓는다 → event_queue 에는 축소본만 쌓인다.
    // counters(없어도 됨): UnknownDetected 에 장면을 싣지 못한 이유를 센다.
    inline void attachEventFrames(graph::Event& ev, const cv::Mat& current, std::uint64_t current_ts_ns,
                                  bool clip_wanted, int max_w, int max_h, SceneCounters* counters = nullptr) {
        auto* unknown = std::get_if<graph::UnknownData>(&ev.payload);
        const bool want = clip_wanted || unknown != nullptr;
        cv::Mat small;
        bool failed = false;
        auto shrink = [&](const cv::Mat& frame) {
            try {
                small = downscaleToFit(frame, max_w, max_h);
            } catch (const cv::Exception& e) {
                failed = true;
                small.release();
                spdlog::warn("event frame: downscale failed ({}x{} -> {}x{}, {}) -> event sent without image", frame.cols,
                             frame.rows, max_w, max_h, e.err);
            } catch (const std::bad_alloc&) {
                failed = true;
                small.release();
                spdlog::warn("event frame: out of memory while downscaling {}x{} -> event sent without image", frame.cols,
                             frame.rows);
            }
        };
        if (!ev.keyframe.empty()) {
            ev.frame_width = ev.keyframe.cols;
            ev.frame_height = ev.keyframe.rows;
            if (want) shrink(ev.keyframe);
        } else if (!current.empty()) {
            ev.frame_width = current.cols;
            ev.frame_height = current.rows;
            if (want && ev.judgedNs() == current_ts_ns) shrink(current);
        }
        if (unknown) {
            unknown->scene = small;
            if (small.empty()) {
                if (counters) ++(failed ? counters->frame_failed : counters->no_frame);
                if (!failed)
                    spdlog::debug("scene: no frame for UnknownDetected {} -> scene_jpeg left empty", unknown->profile_id);
            }
        }
        ev.keyframe = clip_wanted ? small : cv::Mat();
    }
}
