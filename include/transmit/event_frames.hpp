#pragma once

#include "graph/spatio_temporal_graph.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <variant>
#include <vector>

// 이벤트에 싣는 프레임(클립 대표 이미지 keyframe, UnknownDetected 의 장면 scene) — 축소·JPEG 규칙을 한곳에 둔다.
// 두 이미지가 같은 축소·같은 품질이어야 한다(Proto UnknownData.scene_jpeg 주석) → 같은 함수를 쓴다.
// header-only: orchestrator(main)·매퍼·자가 검증이 같은 코드를 쓴다. proto·gRPC 무관.
// 이미지는 메모리에서만 다룬다 — 디스크·로그에 쓰지 않는다(로그는 크기만).
namespace edge::transmit {

    // 대표 이미지·장면 JPEG 품질. 640x360 에서 대략 30–80 KB.
    inline constexpr int kFrameJpegQuality = 80;

    // scene_jpeg 상한. 넘으면 장면만 비우고 이벤트는 그대로 보낸다(수신 측은 가까운 이벤트 대표 프레임으로 후퇴).
    // 근거: 이벤트는 unary RPC 1건 = 메시지 1개. gRPC 수신 기본 상한 4 MiB, nginx client_max_body_size 기본 1 MiB
    // 보다 충분히 작게(snapshot·embedding 을 더해도 1 MiB 미만). CLIP_WIDTH/HEIGHT 를 크게 잡은 경우의 방어.
    inline constexpr std::size_t kSceneJpegMaxBytes = 512u * 1024u;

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
    // 원본 해상도 프레임은 여기서 놓는다 → event_queue 에는 축소본만 쌓인다.
    inline void attachEventFrames(graph::Event& ev, const cv::Mat& current, std::uint64_t current_ts_ns,
                                  bool clip_wanted, int max_w, int max_h) {
        auto* unknown = std::get_if<graph::UnknownData>(&ev.payload);
        const bool want = clip_wanted || unknown != nullptr;
        cv::Mat small;
        if (!ev.keyframe.empty()) {
            ev.frame_width = ev.keyframe.cols;
            ev.frame_height = ev.keyframe.rows;
            if (want) small = downscaleToFit(ev.keyframe, max_w, max_h);
        } else if (!current.empty()) {
            ev.frame_width = current.cols;
            ev.frame_height = current.rows;
            if (want && ev.judgedNs() == current_ts_ns) small = downscaleToFit(current, max_w, max_h);
        }
        if (unknown) {
            unknown->scene = small;
            if (small.empty())
                spdlog::debug("scene: no frame for UnknownDetected {} -> scene_jpeg left empty", unknown->profile_id);
        }
        ev.keyframe = clip_wanted ? small : cv::Mat();
    }
}
