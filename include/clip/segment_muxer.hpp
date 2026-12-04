#pragma once

#include "clip/clip_ring.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace edge::clip {

    /**
     * 카메라 연속 녹화 조각(체류 전체 영상, proto ClipHeader 14–18)의 컨테이너 mux.
     *
     * 조각 = run(끊김 없는 녹화 한 번) 안의 키프레임으로 시작하는 연속 구간. 형식은 설정(CLIP_STAY_FORMAT)으로 고른다:
     *   Ts   — MPEG-TS("video/mp2t", 기본). 조각마다 PAT/PMT 로 시작하고 PTS 는 run 기준이라 조각끼리 이어진다
     *          → 서버가 그대로 HLS 미디어 세그먼트로 나열한다. init 이 없다(segment_init_size = 0).
     *   Fmp4 — fragmented MP4("video/mp4", 조각 앞에 init = ftyp + moov, segment_init_size = 그 길이).
     * 이벤트 클립(mp4_muxer.hpp 의 faststart MP4)과 다른 형식이다 — 조각은 이어 붙여 재생하고, 이벤트 클립은 혼자 재생한다.
     *
     * 형식별 구현은 파일을 나눈다(ts: segment_muxer.cpp, fmp4: fmp4_segment_muxer.cpp). 호출자는 muxSegment 만 쓴다.
     * 재인코딩 없음. 호출마다 작은 파이프라인을 만들어 동기로 끝까지 돌린다 — GStreamer streaming thread 에서 부르지 말 것
     * (조각 워커 스레드용). 인스턴스 상태 없음.
     */
    enum class SegmentFormat { Ts, Fmp4 };

    // "ts" | "fmp4" (config 가 이미 소문자로 검증한 값). 모르는 이름은 nullopt.
    std::optional<SegmentFormat> parseSegmentFormat(const std::string& name);
    const char* segmentFormatName(SegmentFormat f);

    struct SegmentMuxRequest {
        // 첫 패킷이 키프레임(IDR, SPS/PPS 포함)인 연속 구간. PTS 오름차순.
        const std::vector<PacketPtr>* packets = nullptr;
        // run 의 첫 패킷 PTS(steady). 조각 안 타임스탬프 = 패킷 PTS − 이 값 → run 의 조각끼리 시간축이 이어진다.
        std::uint64_t run_base_ns = 0;
        // run 안 순번(0 부터). fMP4 의 fragment 번호용 — TS 는 쓰지 않는다.
        std::uint32_t segment_index = 0;
        // 조각의 끝(steady) = 다음 조각 첫 패킷의 PTS. 마지막 패킷의 길이를 모를 때(duration 0) 이것으로 채운다.
        // 0 = 모름(run 의 마지막 조각) → 직전 프레임 간격을 쓴다.
        std::uint64_t end_ns = 0;
    };

    struct MuxedSegment {
        std::string bytes;
        std::string content_type;   // "video/mp2t" | "video/mp4" → ClipHeader.content_type
        std::string ext;            // 스풀 파일 확장자 ".ts" | ".mp4"
        std::uint32_t init_size = 0;   // fMP4 의 init(ftyp + moov) 길이. TS 는 0 → ClipHeader.segment_init_size
    };

    /**
     * 조각 하나를 mux 한다. 실패하면 nullopt + error. 조각은 raw H.264 로 후퇴하지 않는다(proto: 조각의 content_type 은
     * 두 형식뿐) — 호출자는 그 조각을 버린다(서버는 빠진 index 를 "그 구간 없음"으로 본다).
     */
    std::optional<MuxedSegment> muxSegment(SegmentFormat format, const SegmentMuxRequest& req, std::string* error = nullptr);

    // 형식별 구현(직접 부르지 말고 muxSegment 로). 반환 = 컨테이너 bytes, fMP4 는 init_size 도 채운다.
    std::optional<std::string> muxTsSegment(const SegmentMuxRequest& req, std::string* error);
    std::optional<std::string> muxFmp4Segment(const SegmentMuxRequest& req, std::uint32_t* init_size, std::string* error);

    // verifyTsSegment 결과.
    struct TsCheck {
        std::size_t frames = 0;          // 비디오 PES 수 = access unit 수
        std::uint64_t first_pts_90k = 0; // 첫·마지막 프레임의 PTS (90 kHz)
        std::uint64_t last_pts_90k = 0;
    };

    /**
     * MPEG-TS 조각 구조 검사 (외부 도구 없이): 188 바이트 패킷·sync 0x47, PAT → PMT → H.264 비디오 PID 1개,
     * 그 PID 의 continuity counter 가 조각 안에서 이어짐, PES 마다 PTS 가 있고 늘어남, 첫 프레임에 SPS·PPS·IDR 이
     * 모두 있음(조각 단독 디코드 조건 — HLS 세그먼트 조건과 같다).
     * 입력은 신뢰하지 않는다 — 길이는 넘침 없이 본다.
     * @return 프레임 수와 첫·마지막 PTS. 구조가 틀리면 nullopt + why. 패킷 수·기대 PTS 와의 비교는 호출자가 한다.
     */
    std::optional<TsCheck> verifyTsSegment(const std::string& ts, std::string* why = nullptr);

    // steady ns 간격 → 90 kHz (mux 가 쓰는 것과 같은 내림).
    inline std::uint64_t nsTo90k(std::uint64_t ns) { return ns / 100'000ULL * 9ULL + (ns % 100'000ULL) * 9ULL / 100'000ULL; }

}
