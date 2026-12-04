#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

namespace edge::clip {

    /**
     * fragmented MP4(CMAF 모양) 녹화 조각 — CLIP_STAY_FORMAT=fmp4, content_type "video/mp4".
     * mux 는 muxSegment(SegmentFormat::Fmp4, …)(segment_muxer.hpp)로 부른다. 여기는 형식 설명과 검사.
     *
     * 조각 파일 하나 = init + fragment 하나:
     *
     *   ftyp                      major iso6, compatible iso6 · cmfc · avc1
     *   moov                      ── 여기까지가 init (segment_init_size = ftyp + moov)
     *     mvhd                    timescale 90000, duration 0
     *     trak
     *       tkhd                  track 1, 화면 크기(SPS 에서)
     *       mdia  mdhd(90000) · hdlr(vide) · minf( vmhd · dinf/dref/url · stbl )
     *         stbl  stsd( avc1( avcC ) ) · stts · stsc · stsz · stco   (샘플 0개 — 샘플은 fragment 에만)
     *     mvex  trex              track 1, 기본값 0
     *   moof
     *     mfhd                    sequence_number = segment_index + 1
     *     traf
     *       tfhd                  flags = default-base-is-moof 뿐
     *       tfdt (v1, 64 bit)     baseMediaDecodeTime = 첫 샘플 PTS − run 기준 (90 kHz)
     *       trun                  하나. data_offset + 샘플마다 duration · size · flags
     *   mdat                      샘플 = AU, NAL 마다 4 바이트 길이 (SPS/PPS 는 넣지 않는다 — avcC 에만)
     *
     * 왜 직접 쓰는가(12-03 b2906e0): GStreamer 1.20 mp4mux 의 fragment 는 샘플마다 trun 을 하나씩 쓰고 data_offset 은
     * 첫 trun 에만 둔다. FFmpeg 계열(Chrome 포함)이 나머지를 moof 시작에서 읽어 P-frame 이 전부 깨졌다. 여기서는
     * trun 이 하나이고 data_offset 이 항상 있어 해석이 갈릴 곳이 없다.
     *
     * 선택과 이유:
     *   - avc1 + SPS/PPS 는 avcC 에만, 샘플에서는 뺀다. ISO 14496-15 에서 avc1 은 "parameter set 은 sample entry 에만"
     *     이고 in-band 는 avc3 이다. avc3 은 Safari(네이티브 HLS) 재생 문제가 보고된 적이 있어 avc1 을 쓰고, avc1 이라고 쓴 이상
     *     샘플에 SPS/PPS 를 남기지 않는다(규격대로 — 디코더마다 in-band 처리가 다를 여지를 없앤다). 부수 효과: 조각마다
     *     ~30 바이트 × 키프레임 수가 줄고, init 이 파라미터의 유일한 출처라 "init 이 같으면 이어 붙여도 된다"가 성립한다.
     *     조각 안에서 SPS/PPS 가 첫 것과 달라지면 avc1 로는 표현할 수 없으므로 mux 가 오류를 낸다(인코더는 run 안에서
     *     바뀌지 않는다 — 바뀌면 그 조각은 버려지고 서버는 빠진 index 로 본다).
     *   - init 은 SPS/PPS 만의 함수다(시각·순번·길이가 들어가지 않는다) → 같은 run 의 조각은 init 이 바이트까지 같다.
     *     서버는 run 의 첫 조각 init 을 EXT-X-MAP 으로 한 번만 가리키면 된다.
     *   - timescale 90000: MPEG-TS 조각과 같은 단위(nsTo90k). 샘플 시각을 "run 기준 틱"으로 먼저 내림하고 길이는 그 차로
     *     쓴다 → 조각 k 의 tfdt + Σ duration = 조각 k+1 의 tfdt 가 틱까지 정확하다(길이를 따로 반올림하면 조각마다
     *     오차가 쌓인다). 마지막 샘플의 길이는 req.end_ns(배타적 끝 = 다음 조각 첫 키프레임)까지.
     *   - 조각당 moof 하나: 조각(10 s)은 통째로 올라가고 통째로 받는다 — GOP 마다 moof 를 나눠도 HLS 세그먼트 단위는
     *     그대로라 얻는 것이 없고(LL-HLS 부분 세그먼트를 쓸 때나 의미), trun 하나가 가장 단순하다. 300 샘플 trun ≈ 3.6 KB.
     *   - DTS = PTS (bframes=0) → composition offset 없음, edit list 없음.
     */

    // verifyFmp4Segment 결과.
    struct Fmp4Check {
        std::uint32_t init_size = 0;          // ftyp + moov 길이 = ClipHeader.segment_init_size
        std::size_t samples = 0;              // trun 의 샘플 수 = access unit 수
        std::size_t sync_samples = 0;         // 그중 sync(IDR)
        std::uint32_t timescale = 0;          // mdhd timescale (우리 mux 는 90000)
        std::uint32_t sequence = 0;           // mfhd sequence_number
        std::uint64_t base_decode_time = 0;   // tfdt (timescale 단위, run 기준)
        std::uint64_t duration = 0;           // Σ 샘플 duration (timescale 단위)
        int width = 0, height = 0;            // avc1 sample entry
    };

    /**
     * fMP4 조각 구조 검사 (외부 도구 없이). 최상위가 정확히 ftyp · moov · moof · mdat 이고(moof 하나),
     * moov: 비디오 트랙 1개, stsd 는 avc1 1개 + avcC(SPS·PPS 각 1개 이상), mvex/trex 가 그 트랙을 가리킴,
     * moof: traf 1개, tfhd 는 default-base-is-moof 이고 base-data-offset 없음, tfdt 있음, trun 은 정확히 1개이며
     *       data_offset 이 있고 moof 시작 + data_offset = mdat payload 시작,
     * 샘플: 크기의 합 = mdat payload 길이, 샘플마다 NAL 길이 사슬이 샘플을 정확히 채움, duration > 0,
     *       sync 플래그 ⇔ IDR(NAL 5) 있음, 첫 샘플은 sync, 샘플 안에 SPS/PPS 없음(avc1).
     * 입력은 신뢰하지 않는다 — 크기·offset 은 넘침 없이 본다.
     * @param expect_init_size 0 이 아니면 init 길이가 이 값과 같아야 한다(헤더의 segment_init_size 대조).
     * @return 검사 결과. 구조가 틀리면 nullopt + why. 패킷 수·기대 tfdt 와의 비교는 호출자가 한다.
     */
    std::optional<Fmp4Check> verifyFmp4Segment(const std::string& seg, std::uint32_t expect_init_size = 0,
                                               std::string* why = nullptr);

    /**
     * 같은 run 의 이어지는 두 조각인가: timescale 이 같고, next 의 tfdt = prev 의 tfdt + prev 의 Σ duration (틱까지 정확히),
     * sequence 가 1 늘어남. 조각이 빠졌거나 순서가 바뀌면 false + why.
     * init 이 같은지는 호출자가 bytes 로 비교한다(SPS/PPS 가 바뀌면 달라도 된다 — 그때는 EXT-X-MAP 을 다시 쓴다).
     */
    bool fmp4Continues(const Fmp4Check& prev, const Fmp4Check& next, std::string* why = nullptr);

}
