#pragma once
#include <cstddef>
#include <cstdint>

namespace edge::capture {

/**
 * JPEG 헤더에서 SOF(Start Of Frame)의 크기만 읽는다 — 디코드하지 않는다.
 * MJPEG 프레임 가드(FrameGrabber)가 디코더 앞에서 "이 프레임이 협상된 크기인가"를 판정하는 데 쓴다.
 *
 * 왜 필요한가 [실측-Jetson, A7C II]: caps 로 720p 를 요청해도 카메라가 스트림 시작 1~2장을
 * 이전 모드(1080p)로 보내거나 SOF 없는 깨진 프레임을 보낸다. nvv4l2decoder 는 첫 프레임으로
 * 출력 표면 크기를 정하므로, 이후 720p 프레임에서 NvBufSurfaceCopy 가 실패하고 표면이 반환되지
 * 않아 재시작마다 NVMM 이 ≈160 MB 씩 샌다.
 *
 * 구조: SOI(FFD8) 로 시작 → 세그먼트(FF xx + 길이 2B, 빅엔디언, 길이 필드 포함)를 건너뛰며
 * SOFn 을 찾는다. SOS(FFDA) 이후는 엔트로피 데이터라 그 전에 SOF 가 없으면 NoSof.
 * 길이 필드가 버퍼 밖을 가리키면(잘린 프레임) NoSof — 경계 밖은 절대 읽지 않는다.
 */
struct JpegSof {
    enum class Status { Ok, NotJpeg, NoSof };
    Status status = Status::NotJpeg;
    int width = 0;
    int height = 0;
};

inline JpegSof probe_jpeg_sof(const std::uint8_t* p, std::size_t n) {
    JpegSof r;
    // SOI 는 0 바이트 위치에 있어야 한다(UVC MJPEG 프레임 = JPEG 1장). 앞에 쓰레기가 붙은 프레임도 거부.
    if (!p || n < 4 || p[0] != 0xFF || p[1] != 0xD8) return r;
    r.status = JpegSof::Status::NoSof;

    std::size_t i = 2;
    while (i + 1 < n) {
        if (p[i] != 0xFF) return r;            // 마커 자리에 마커가 아님 = 헤더 손상
        // 채움 바이트(FF FF ...) 건너뛰기
        std::size_t m = i + 1;
        while (m < n && p[m] == 0xFF) ++m;
        if (m >= n) return r;
        const std::uint8_t marker = p[m];
        i = m + 1;

        // 길이 없는 단독 마커: TEM(01), RSTn(D0~D7), SOI(D8). EOI(D9) = SOF 없이 끝남.
        if (marker == 0x01 || (marker >= 0xD0 && marker <= 0xD8)) continue;
        if (marker == 0xD9 || marker == 0xDA) return r;   // EOI / SOS 전에 SOF 없음
        if (marker == 0x00) return r;                     // FF00 은 엔트로피 데이터에서만 유효

        if (i + 2 > n) return r;
        const std::size_t len = (static_cast<std::size_t>(p[i]) << 8) | p[i + 1];
        if (len < 2 || i + len > n) return r;             // 잘린 세그먼트

        // SOF0~SOF15 중 C4(DHT), C8(JPG 예약), CC(DAC) 는 SOF 가 아니다
        const bool is_sof = marker >= 0xC0 && marker <= 0xCF &&
                            marker != 0xC4 && marker != 0xC8 && marker != 0xCC;
        if (is_sof) {
            // SOF 본문: 길이(2) 정밀도(1) 높이(2) 폭(2) 성분수(1) ...
            if (len < 8) return r;
            r.height = (p[i + 3] << 8) | p[i + 4];
            r.width  = (p[i + 5] << 8) | p[i + 6];
            // 높이 0 = DNL 마커로 나중에 정하는 형식. UVC 카메라는 쓰지 않으며 크기 판정 불가 → NoSof 취급
            if (r.width <= 0 || r.height <= 0) { r.width = r.height = 0; return r; }
            r.status = JpegSof::Status::Ok;
            return r;
        }
        i += len;
    }
    return r;
}

} // namespace edge::capture