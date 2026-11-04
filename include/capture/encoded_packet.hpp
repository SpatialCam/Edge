#pragma once

#include <cstdint>
#include <vector>

namespace edge::capture {

    /**
     * 클립 분기(tee → x264enc → h264parse → appsink "clipsink")가 내보내는 인코딩 패킷 1개.
     *
     * 형식: H.264 Annex-B access unit 1개(= 프레임 1장). h264parse config-interval=-1 로
     * SPS/PPS 가 매 키프레임 앞에 반복되므로, 아무 키프레임에서 시작해 이어 붙여도
     * 그 자체로 디코딩 가능한 스트림이 된다 → 링버퍼에서 임의 GOP 경계로 자를 수 있다.
     *
     * GStreamer 타입(GstBuffer)을 들고 있지 않고 bytes 로 복사한다. 비용은 360p15 ~800 kbps
     * 기준 초당 ~100 KB 복사로 무시할 수준이고, 대신 링버퍼/세션/스풀이 GStreamer 없이
     * 단위 테스트된다(헤더 의존성 격리).
     */
    struct EncodedPacket {
        std::vector<std::uint8_t> data;
        // 캡처 시각 — FrameHandle.timestamp_ns(→ graph::Event.timestamp_ns) 와 같은 시계
        // (steady_clock ns). 콜백 도착 시각이 아니라 PTS 에서 환산한 값이라 인코더 지연이
        // 섞이지 않는다.
        std::uint64_t pts_steady_ns = 0;
        std::uint64_t duration_ns = 0;   // 0 = 미상
        bool keyframe = false;           // IDR (GST_BUFFER_FLAG_DELTA_UNIT 아님)
    };

}