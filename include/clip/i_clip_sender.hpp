#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace edge::clip {

    // 카메라 연속 녹화 조각의 마감 사유 (proto SegmentEnd 와 같은 값). 이벤트 클립은 None.
    enum class SegmentEnd {
        None = 0,          // 조각이 아님(이벤트 클립)
        Continues = 1,     // 조각 길이 경계에서 자름 — 같은 run 의 다음 index 가 이어진다(그 start == 이 end)
        RunEnd = 2,        // run 의 마지막 조각 — 녹화가 필요한 동안이 끝남
        Interrupted = 3,   // run 의 마지막 조각 — 입력 끊김·재시작·종료로 중간에 끝남
    };

    // 클립 1개의 메타데이터 (wire 형식과 무관한 평범한 값). 직렬화는 sender 가 한다.
    struct ClipMeta {
        std::string event_id;
        std::string camera_id;
        std::int64_t start_wall_ms = 0;
        std::int64_t end_wall_ms = 0;
        std::int64_t event_wall_ms = 0;
        std::string content_type;     // "video/mp4" | "video/h264" | 조각: "video/mp2t" | "video/mp4"(fragmented)
        int width = 0, height = 0, fps = 0;
        bool truncated = false;
        std::string keyframe_jpeg;
        std::vector<std::string> extra_event_ids;   // 병합된 다른 이벤트 (ClipHeader.extra_event_ids, 비면 없음)

        // ---- 카메라 연속 녹화 조각 (ClipHeader 14–18). recording_run_id 가 비어 있으면 이벤트 클립이고 아래는 쓰지 않는다 ----
        // 조각일 때: event_id = "<recording_run_id>-s<segment_index>", event_wall_ms = start_wall_ms,
        // keyframe_jpeg·extra_event_ids 는 비운다(채워져 있어도 sender 가 싣지 않는다).
        std::string recording_run_id;               // "<camera>-<process_start_ms>-r<seq>"
        int segment_index = 0;                      // run 안 순번, 0 부터
        SegmentEnd segment_end = SegmentEnd::None;
        std::vector<std::string> episode_ids;       // 이 조각을 녹화하는 동안 열려 있던 체류(LoiteringData.episode_id)
        std::uint32_t segment_init_size = 0;        // fMP4 조각의 init 길이, TS 는 0

        bool isSegment() const { return !recording_run_id.empty(); }
    };

    enum class ClipOutcome {
        Ok,           // 서버 저장 완료(재전송 덮어쓰기 포함)
        Transient,    // 일시 오류 → 보관, backoff 후 재시도
        Unsupported,  // 서버에 클립 메서드가 없음(UNIMPLEMENTED: 구 서버/클립 미구현) → 보관, 긴 간격으로 재시도
        Permanent,    // 형식 위반 등 결정적 거부 → dead-letter
        Unauthorized, // 기기 자격 증명 거부(UNAUTHENTICATED) → 보관, 긴 간격으로 재시도 (클립 잘못이 아님)
    };

    struct ClipSendResult {
        ClipOutcome outcome = ClipOutcome::Transient;
        std::string detail;
        bool server_authenticated = false;   // SendResult 와 같은 의미 (인증 보류 해제 신호)
    };

    /**
     * 클립 1개를 서버로 "한 번" 보내는 추상화. 재시도/보관/순서는 ClipUploader 가 결정한다
     * (IEventSender 와 같은 분리). 이벤트와 별도 인터페이스인 이유: 결과에 Unsupported 가 필요하고
     * (이벤트 경로 분류는 그대로 두기 위해) 전송 형태가 스트림이라 취소가 필요하다.
     *
     * 스레드: encodeMeta/sendOnce 는 업로더 스레드(또는 클립 워커가 encodeMeta), cancel 은 어느 스레드에서나.
     */
    class IClipSender {
    public:
        virtual ~IClipSender() = default;

        // 스풀에 저장할 meta bytes. 형식은 구현이 정한다(gRPC 구현 = 직렬화된 ClipHeader).
        virtual std::string encodeMeta(const ClipMeta& m) const = 0;

        // meta(encodeMeta 결과) + payload 를 1회 전송. 예외를 던지지 않는다.
        virtual ClipSendResult sendOnce(const std::string& meta, const std::string& payload) = 0;

        // 종료용: 진행 중인 sendOnce 를 즉시 끝내고, 이후 sendOnce 도 보내지 않고 Transient 로 반환한다
        // (sticky — 진행 중 여부와 경합해도 마지막 전송이 deadline 까지 매달리지 않게). 취소 후 재사용하지 않음.
        virtual void cancel() = 0;
    };

}