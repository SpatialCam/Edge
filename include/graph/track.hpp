#pragma once

#include "spatial/point3d.hpp"

#include <opencv2/core/types.hpp>

#include <cstdint>
#include <string>
#include <vector>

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
        std::uint64_t last_seen_ns = 0;   // 최근 관측 (prune 기준: 이로부터 max_missed_sec 를 넘으면 제거)
        // 관측 누적 시간: 매칭된 프레임마다 직전 처리 프레임과의 간격을 더한다(미관측 구간 제외, 프레임당 상한 0.5 s).
        // 끊김 없이 보인 트랙은 나이(last_seen − first_seen)와 같다. Re-ID warm-up(ReIdPolicy::min_track_sec) 기준.
        std::uint64_t seen_ns = 0;
        int hits = 0;          // 매칭 누적 횟수(연속성 신뢰도)
        int missed_frames = 0; // 연속 미매칭 횟수 (관측 게이트: >0 이면 이번 프레임 미관측 — prune 은 시간 기준)

        // ---- 정체성 (Re-ID, REQ-02) ----
        // 샘플 누적: 정규화된 임베딩 여러 장(정책 ReIdPolicy::samples)의 평균 방향.
        //   reid_sum       = 단위 벡터 합 (누적기, 직접 쓰지 말 것)
        //   reid_embedding = normalize(reid_sum) — 매칭에 쓰는 값. 비면 샘플 없음.
        // 쓰기는 ObjectTracker::attachEmbedding / markReIdAttempt 만 (불변식 유지).
        std::vector<float> reid_sum;
        std::vector<float> reid_embedding;
        int reid_samples = 0;               // 누적된 유효 샘플 수
        std::uint64_t reid_last_try_ns = 0; // 마지막 추출 시도 시각 (성공/실패 무관, 0 = 없음)

        std::string profile_id;  // 빈 문자열 = 미해석. R4: 갤러리 매칭 결과 (known id 또는 unknown-N)
    };
}