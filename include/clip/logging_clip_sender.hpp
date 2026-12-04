#pragma once

#include "clip/i_clip_sender.hpp"

#include <spdlog/spdlog.h>

#include <string>

namespace edge::clip {

    /**
     * USE_GRPC=OFF 빌드용 클립 sender — LoggingTransmitter 와 같은 취급: 보내지 않고 로그만 남긴 뒤 Ok.
     * 그래서 OFF 빌드에서도 링 → 세션 → mux → 스풀 → 업로더 경로 전체가 그대로 돈다(스풀 파일은 곧 지워짐).
     *
     * meta 는 사람이 읽는 한 줄 텍스트(형식은 sender 가 정한다는 IClipSender 계약 그대로).
     */
    class LoggingClipSender final : public IClipSender {
    public:
        std::string encodeMeta(const ClipMeta& m) const override {
            return m.event_id + " cam=" + m.camera_id + " " + m.content_type + " " + std::to_string(m.width) +
                   "x" + std::to_string(m.height) + "@" + std::to_string(m.fps) + " " +
                   std::to_string(m.end_wall_ms - m.start_wall_ms) + "ms event_at=+" +
                   std::to_string(m.event_wall_ms - m.start_wall_ms) + "ms keyframe=" +
                   std::to_string(m.keyframe_jpeg.size()) + "B" + (m.truncated ? " truncated" : "") +
                   (m.extra_event_ids.empty() ? "" : " +" + std::to_string(m.extra_event_ids.size()) + " merged") +
                   (m.isSegment() ? " segment run=" + m.recording_run_id + " index=" + std::to_string(m.segment_index) +
                                        " end=" + std::to_string(static_cast<int>(m.segment_end)) + " episodes=" +
                                        std::to_string(m.episode_ids.size()) + " init=" +
                                        std::to_string(m.segment_init_size) + "B"
                                  : "");
        }

        ClipSendResult sendOnce(const std::string& meta, const std::string& payload) override {
            spdlog::info("clip (not sent, built without USE_GRPC): {} payload={} KB", meta, payload.size() / 1024);
            return {ClipOutcome::Ok, ""};
        }

        void cancel() override {}
    };

}