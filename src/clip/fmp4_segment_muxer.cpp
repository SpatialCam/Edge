#include "clip/segment_muxer.hpp"

namespace edge::clip {

    // fragmented MP4 조각(CLIP_STAY_FORMAT=fmp4) — 아직 구현되지 않았다. muxSegment 가 이 오류를 그대로 돌려주고
    // 호출자는 조각을 버린다. 구현할 때 이 파일만 바꾼다: 반환 = init(ftyp + moov) + moof + mdat, *init_size = init 길이,
    // tfdt = 조각 첫 패킷 PTS − req.run_base_ns, 마지막 샘플 길이는 req.end_ns 로.
    std::optional<std::string> muxFmp4Segment(const SegmentMuxRequest&, std::uint32_t* init_size, std::string* error) {
        if (init_size) *init_size = 0;
        if (error) *error = "fmp4 segments are not implemented (use CLIP_STAY_FORMAT=ts)";
        return std::nullopt;
    }

}
