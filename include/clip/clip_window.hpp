#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>

// 이벤트 종류별 클립 창(PRE/POST)과 그것을 덮는 링 window 계산. 순수 함수 — main 이 설정으로 채워 쓰고,
// clip_merge_check 가 graph·GStreamer 없이 검증한다.
namespace edge::clip {

    // 창이 공통값과 다른 이벤트 종류. graph 헤더를 모르게 따로 둔다(main 이 graph::Event 에서 고른다).
    enum class ClipKind {
        Other,           // Transit · Loitering ENDED · UnknownDetected — 공통 PRE/POST
        Fall,            // POST 가 길다(넘어진 뒤 상황)
        LoiterStarted,   // PRE 가 짧다(머무는 장면 위주)
    };

    struct ClipWindowConfig {
        double pre_sec = 8.0;                  // CLIP_PRE_SEC  (ClipRecorder::Params::pre_ns)
        double post_sec = 2.0;                 // CLIP_POST_SEC (ClipRecorder::Params::post_ns)
        double pre_loiter_started_sec = 3.0;   // CLIP_PRE_LOITER_SEC
        // CLIP_POST_FALL_SEC (사용자 결정 12-04: Fall 클립 = PRE 8 / POST 5). 공통 POST 2 s 면 넘어진 직후에서 끊겨
        // 일어나는지·움직이는지가 보이지 않았다. Fall 클립 길이 = PRE 8 + (window 1 + lead 1) + POST 5 = 약 15 s.
        double post_fall_sec = 5.0;
    };

    inline std::uint64_t clipSecToNs(double s) { return s > 0.0 ? static_cast<std::uint64_t>(s * 1e9) : 0; }

    // 요청 한 건의 PRE/POST. nullopt = 공통값(ClipRecorder::Params) — ClipRequest.pre_ns / post_ns 에 그대로 넣는다.
    struct ClipWindow {
        std::optional<std::uint64_t> pre_ns;
        std::optional<std::uint64_t> post_ns;
    };
    inline ClipWindow clipWindowFor(const ClipWindowConfig& c, ClipKind kind) {
        ClipWindow w;
        switch (kind) {
        case ClipKind::Fall:          w.post_ns = clipSecToNs(c.post_fall_sec); break;
        case ClipKind::LoiterStarted: w.pre_ns = clipSecToNs(c.pre_loiter_started_sec); break;
        case ClipKind::Other:         break;
        }
        return w;
    }
    // 모든 종류 중 가장 긴 PRE / POST — 링은 이 값으로 잡는다(공통값만 보면 종류별 값이 더 길 때 클립 앞·뒤가 잘린다).
    inline double clipMaxPreSec(const ClipWindowConfig& c) { return std::max(c.pre_sec, c.pre_loiter_started_sec); }
    inline double clipMaxPostSec(const ClipWindowConfig& c) { return std::max(c.post_sec, c.post_fall_sec); }

    // 링이 더 거슬러 올라가야 하는 양을 정하는 값들(초). main 이 graph·tracker 설정에서 채운다.
    struct ClipRingInputs {
        double max_missed_sec = 2.0;      // 트랙 소멸 판정 지연 (TRACKER_MAX_MISSED_SEC)
        double loiter_merge_sec = 10.0;   // F2 보류 (0 = 끔)
        double loiter_leave_sec = 1.0;
        double loiter_back_sec = 3.5;     // Loitering STARTED 발생 = 판정 − (dwell + lead)
        double fall_back_sec = 2.0;       // Fall 발생 = 판정 − (window + lead)
        double transit_back_sec = 1.5;    // Transit 발생 = 판정(Settled)·마지막 관측(Exited) − 이 값
        double face_late_sec = 0.0;       // UnknownDetected 가 클립 대상일 때 얼굴 사진 대기 (0 = 해당 없음)
    };

    // 링 window(초) = 가장 긴 PRE + 가장 긴 POST + GOP 1 s + 늦은 이벤트 여유.
    //  - 트랙 소멸로 닫히는 이벤트는 마지막 관측 시각으로 찍혀 max_missed_sec(+ 다음 graph 갱신 간격)만큼 늦게 온다 → +1 s, 최소 6 s.
    //  - F2: 떠남 Ended 는 보류(merge) + 떠남 확정(leave) 뒤에 마지막 반경 내 시각으로 나온다. 보류 중 트랙이 사라지면
    //    소멸 판정(max_missed_sec)까지 더 늦다 → 그것까지.
    //  - 발생 시각 앞당김: STARTED·Fall·Settled 는 판정보다 loiter_back/fall_back/transit_back 만큼, ExitedFrame 은 마지막
    //    관측보다 transit_back 만큼(그리고 max_missed_sec 늦게 판정) 이르다.
    //  - 얼굴 사진 대기(F): 해석 순간보다 face_late_sec 늦게 수용된다.
    inline double clipRingWindowSec(const ClipWindowConfig& c, const ClipRingInputs& in) {
        const double merge_late = in.loiter_merge_sec > 0.0
                                      ? in.loiter_merge_sec + in.loiter_leave_sec + in.max_missed_sec + 1.0
                                      : 0.0;
        const double onset_late = std::max({in.loiter_back_sec, in.fall_back_sec, in.transit_back_sec}) + 1.0;
        const double exit_late = in.max_missed_sec + in.transit_back_sec + 1.0;
        const double late = std::max({6.0, in.max_missed_sec + 1.0, merge_late, onset_late, exit_late, in.face_late_sec});
        return clipMaxPreSec(c) + clipMaxPostSec(c) + 1.0 + late;
    }

}
