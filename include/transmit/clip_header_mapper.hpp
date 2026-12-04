#pragma once

// clip::ClipMeta(평범한 값) → 직렬화된 ClipHeader(wire). GrpcClipSender::encodeMeta 의 본체.
//
// sender 에서 떼어 둔 이유: 순수 함수라 gRPC 채널 없이 시험할 수 있다(event_mapper 와 같은 분리) — 조각 필드
// (ClipHeader 14–18)의 계약 위반은 서버가 조용히 잘못 연결하는 종류라 round-trip 으로 고정한다(scene_check).

#include "clip/i_clip_sender.hpp"

#include <string>

namespace edge::transmit {

    /**
     * @return 직렬화된 ClipHeader. total_bytes 는 채우지 않는다(보낼 때 실제 payload 크기로 채운다).
     * 이벤트 클립: extra_event_ids 에서 빈 값·대표와 중복·앞에 나온 것과 중복을 뺀다.
     * 조각(recording_run_id 가 있음): 14–18 을 싣고 keyframe_jpeg·extra_event_ids 는 싣지 않는다,
     *   event_wall_ms = start_wall_ms(계약), episode_ids 는 빈 값·중복을 뺀다. 이벤트 클립은 14–18 을 싣지 않는다.
     */
    std::string encodeClipHeader(const clip::ClipMeta& m);

}
