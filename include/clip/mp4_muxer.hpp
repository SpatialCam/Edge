#pragma once

#include "clip/clip_ring.hpp"

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace edge::clip {

    /**
     * Annex-B H.264 패킷 → MP4 bytes (결정 ③: content_type "video/mp4").
     * (post-freeze B: 파일 이름 fmp4_muxer → mp4_muxer — 12-03 b2906e0 부터 fragment 없는 faststart MP4.)
     *
     * appsrc ! h264parse ! mp4mux(faststart) ! appsink. 재인코딩 없음(mux 만).
     * 출력은 fragment 없는 보통 MP4: ftyp → moov(전체 샘플 표·정확한 duration) → mdat. 모든 플레이어가 읽고
     * moov 가 앞이라 받는 대로 재생·seek 된다.
     * 왜 fMP4 가 아닌가(12-03 실측-Jetson): GStreamer 1.20 mp4mux 의 fragment 출력은 샘플마다 trun 을 하나씩
     * 쓰고 data_offset 은 첫 trun 에만 둔다. 규격상 합법이지만 FFmpeg 계열 demuxer(Chrome <video> 포함)는
     * 나머지 trun 을 moof 시작에서 읽어, GOP 마다 키프레임 1장만 디코드됐다(210 패킷 중 7 프레임).
     *
     * faststart 는 mdat 를 임시 파일에 모았다가 EOS 에 순서대로 내보낸다(출력 seek 불필요 → appsink 그대로).
     * 임시 파일 = $TMPDIR(없으면 /tmp)/spatialcam-mux-<euid>/mux-XXXXXX: 디렉터리 0700(소유자·링크 확인),
     * 파일 0600(mkstemp) — 클립은 가족 영상이라 다른 사용자가 읽지 못하게. 호출마다 지우고, 프로세스가 처음
     * 부를 때 10분 넘은 잔여 파일(SIGKILL·전원 차단으로 남은 것)을 지운다. 클립 1개 ≈ 1.5 MB 쓰기·읽기 1회.
     * 부모($TMPDIR)는 sticky bit 가 있거나(/tmp 1777), 소유자가 실행 사용자·root 이고 group/other 쓰기가 없어야
     * 한다 — 아니면 확인과 사용 사이에 남이 디렉터리를 바꿔치기할 수 있어(TOCTOU) 실패로 돌려준다.
     *
     * 파이프라인 오류(임시 파일 쓰기 실패 = 디스크 가득 등)는 bus 에서 바로 알아채 돌려주고, 그 밖에 멈춘
     * 경우는 전체 5 s 에서 끊는다. 어느 경로로 나가든(예외 포함) 파이프라인을 내리고 임시 파일을 지운다.
     *
     * 호출마다 작은 파이프라인을 만들고 동기로 끝까지 돌린다. GStreamer streaming thread(패킷 콜백)에서
     * 부르지 말 것 — 클립 워커 스레드용. 인스턴스 상태 없음 → 여러 스레드에서 동시에 불러도 됨.
     *
     * @param packets  첫 패킷이 키프레임인 연속 구간 (RawClip.packets).
     * @param error    실패 시 사유 (nullable).
     * @return MP4 bytes. 실패하면 nullopt — 호출자는 concatAnnexB() 로 후퇴(content_type "video/h264").
     */
    std::optional<std::string> muxMp4(const std::vector<PacketPtr>& packets, std::string* error = nullptr);

    // verifyMp4Samples 결과: 검사를 통과한 샘플 수와 재생 길이(stts 의 Σ count × delta ÷ mdhd timescale).
    struct Mp4Check {
        std::size_t samples = 0;
        double duration_sec = 0;
    };

    /**
     * MP4 구조 검사 (외부 도구 없이): ftyp 다음 moov 가 mdat 보다 앞, fragment(moof) 없음, 비디오 트랙 1개.
     * stbl(stsz·stco/co64·stsc)로 샘플마다 파일 위치를 계산하고, 그 위치의 NAL 길이 사슬(stsd → avc1/avc3 →
     * avcC 의 길이 바이트 수)이 샘플 크기와 정확히 맞는지, 첫 샘플에 IDR(NAL 5)이 있는지 본다. 위치·길이가
     * 어긋나면 디코더가 프레임을 잃는다(12-03 fMP4 결함: NAL 길이 788 > 샘플 크기).
     * 시간축도 본다: stts 의 샘플 수 = stsz 의 샘플 수, 길이 > 0, mdhd 의 timescale·duration 이 0 이 아님.
     * sample entry(stsd)는 정확히 1개만 받는다. edts/elst(edit list)는 보지 않는다(우리 mux 는 쓰지 않음, 길이는 stts 기준).
     * 입력은 신뢰하지 않는다(서버에서 받은 파일도 --verify 로 넣는다) — 크기·offset 은 넘침 없이 비교한다.
     * @return 샘플 수 + 길이. 구조가 틀리면 nullopt + why. 패킷 수와 같은지는 호출자가 비교한다.
     */
    std::optional<Mp4Check> verifyMp4Samples(const std::string& mp4, std::string* why = nullptr);

    // 후퇴 경로: 패킷을 그대로 이어 붙인 Annex-B 스트림 (SPS/PPS 가 매 IDR 앞 → 단독 디코딩 가능).
    std::string concatAnnexB(const std::vector<PacketPtr>& packets);

}