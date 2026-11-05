#pragma once

#include "clip/clip_ring.hpp"

#include <optional>
#include <string>
#include <vector>

namespace edge::clip {

    /**
     * Annex-B H.264 패킷 → fragmented MP4 bytes (결정 ③: content_type "video/mp4").
     *
     * 메모리 안에서 끝난다: appsrc ! h264parse ! mp4mux(fragment, streamable) ! appsink.
     * 재인코딩 없음(mux 만). fragmented + streamable 이라 seek 가능한 출력(파일)이 필요 없고
     * faststart 처럼 임시 파일도 쓰지 않는다 — 디스크 I/O 는 스풀(전송 신뢰성 계층)에서만.
     *
     * 호출마다 작은 파이프라인을 만들고 동기로 끝까지 돌린다(클립 ~1 MB, 수~수십 ms).
     * GStreamer streaming thread(패킷 콜백)에서 부르지 말 것 — 클립 워커 스레드용.
     * 스레드: 인스턴스 상태 없음 → 여러 스레드에서 동시에 불러도 됨.
     *
     * @param packets  첫 패킷이 키프레임인 연속 구간 (RawClip.packets).
     * @param error    실패 시 사유 (nullable).
     * @return fMP4 bytes. 실패하면 nullopt — 호출자는 annexB() 로 후퇴(content_type "video/h264").
     */
    std::optional<std::string> muxFragmentedMp4(const std::vector<PacketPtr>& packets,
                                                std::string* error = nullptr);

    // 후퇴 경로: 패킷을 그대로 이어 붙인 Annex-B 스트림 (SPS/PPS 가 매 IDR 앞 → 단독 디코딩 가능).
    std::string concatAnnexB(const std::vector<PacketPtr>& packets);

}