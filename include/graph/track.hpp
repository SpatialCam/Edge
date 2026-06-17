#pragma once

#include "spatial/point3d.hpp"

#include <opencv2/core/types.hpp>

#include <cstdint>
#include <string>

namespace edge::graph {

    enum class TrackState {
        Pending,          // 갓 생성, Re-ID 미해석
        ResolvedKnown,    // Re-ID: 등록 프로필과 매칭 (future: REQ-02)
        ResolvedUnknown,  // Re-ID: 신규 Unknown 으로 확정 (future)
        Registered,       // 사용자가 이름 부여해 등록됨 (future)
        Lost              // 소실 — prune 대상 (future)
    };

    struct Track {
        int track_id = -1;
        TrackState state = TrackState::Pending;

        // 최근 관측 (association 갱신 시 덮어씀)
        cv::Rect box;
        int class_id = -1;
        float confidence = 0.0f;
        spatial::Point3D position{};
        bool has_position = false;

        // 생애 관리
        std::uint64_t first_seen_ns = 0;  // 최초 관측 (track age 기준)
        std::uint64_t last_seen_ns = 0;   // 최근 관측 (staleness/prune 기준)
        int hits = 0;          // 매칭 누적 횟수(연속성 신뢰도)
        int missed_frames = 0; // 연속 미매칭 횟수(prune 트리거)

        // 정체성 (Re-ID) — 지금은 placeholder
        std::string profile_id;  // 빈 문자열 = 미해석
    };
}