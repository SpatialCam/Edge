#include "clip/fmp4_segment.hpp"
#include "clip/segment_muxer.hpp"

#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

// fragmented MP4 조각(CLIP_STAY_FORMAT=fmp4). 형식·선택의 이유는 fmp4_segment.hpp.
// GStreamer 를 쓰지 않는다: box 를 직접 쓴다(mp4mux 의 fragment 출력은 12-03 b2906e0 의 결함 때문에 쓸 수 없다).
// 그래서 파이프라인도 임시 파일도 기한도 없다 — 입력 bytes 의 순수 함수.

namespace edge::clip {

    namespace {
        void setErr(std::string* e, std::string msg) { if (e) *e = std::move(msg); }

        constexpr std::uint32_t kTimescale = 90000;
        constexpr std::uint32_t kTrackId = 1;
        constexpr std::size_t kNalLengthSize = 4;

        // ISO BMFF sample_flags: sync = 다른 샘플에 의존하지 않음(depends_on 2), 그 밖 = 의존(1) + non-sync
        constexpr std::uint32_t kFlagsSync = 0x02000000;
        constexpr std::uint32_t kFlagsNonSync = 0x01010000;
        constexpr std::uint32_t kSampleIsNonSync = 0x00010000;

        constexpr std::uint32_t kTfhdBaseDataOffset = 0x000001;
        constexpr std::uint32_t kTfhdSampleDescIndex = 0x000002;
        constexpr std::uint32_t kTfhdDefaultDuration = 0x000008;
        constexpr std::uint32_t kTfhdDefaultSize = 0x000010;
        constexpr std::uint32_t kTfhdDefaultFlags = 0x000020;
        constexpr std::uint32_t kTfhdDefaultBaseIsMoof = 0x020000;
        constexpr std::uint32_t kTrunDataOffset = 0x000001;
        constexpr std::uint32_t kTrunFirstSampleFlags = 0x000004;
        constexpr std::uint32_t kTrunDuration = 0x000100;
        constexpr std::uint32_t kTrunSize = 0x000200;
        constexpr std::uint32_t kTrunFlags = 0x000400;
        constexpr std::uint32_t kTrunCto = 0x000800;

        // ---------- 쓰기 ----------
        void u8(std::string& o, std::uint32_t v) { o.push_back(static_cast<char>(v & 0xFF)); }
        void u16(std::string& o, std::uint32_t v) { u8(o, v >> 8); u8(o, v); }
        void u32(std::string& o, std::uint32_t v) { u16(o, v >> 16); u16(o, v); }
        void u64(std::string& o, std::uint64_t v) {
            u32(o, static_cast<std::uint32_t>(v >> 32));
            u32(o, static_cast<std::uint32_t>(v));
        }
        void zeros(std::string& o, std::size_t n) { o.append(n, '\0'); }
        void patch32(std::string& o, std::size_t at, std::uint32_t v) {
            o[at] = static_cast<char>(v >> 24); o[at + 1] = static_cast<char>(v >> 16);
            o[at + 2] = static_cast<char>(v >> 8); o[at + 3] = static_cast<char>(v);
        }
        // box 를 열고(크기 자리 비움) 닫을 때 크기를 채운다
        std::size_t open(std::string& o, const char* type) {
            const std::size_t at = o.size();
            u32(o, 0);
            o.append(type, 4);
            return at;
        }
        std::size_t openFull(std::string& o, const char* type, std::uint32_t version, std::uint32_t flags) {
            const std::size_t at = open(o, type);
            u32(o, (version << 24) | (flags & 0xFFFFFF));
            return at;
        }
        void close(std::string& o, std::size_t at) { patch32(o, at, static_cast<std::uint32_t>(o.size() - at)); }
        void matrix(std::string& o) {   // 단위 행렬
            for (const std::uint32_t v : {0x00010000u, 0u, 0u, 0u, 0x00010000u, 0u, 0u, 0u, 0x40000000u}) u32(o, v);
        }

        // ---------- Annex-B ----------
        struct Nal {
            const std::uint8_t* p = nullptr;
            std::size_t len = 0;
            int type() const { return p[0] & 0x1F; }
        };
        // start code(00 00 01, 앞의 0 은 몇 개든)로 나눈다. NAL 은 0x00 으로 끝나지 않으므로(규격) 뒤따르는 0 은
        // 다음 start code 의 일부거나 trailing_zero_8bits 다 → 잘라 낸다. start code 앞에 0 이 아닌 bytes 가 있으면 false.
        bool splitAnnexB(const std::uint8_t* d, std::size_t n, std::vector<Nal>& out) {
            out.clear();
            std::size_t start = 0;
            bool in_nal = false;
            const auto finish = [&](std::size_t end) {
                while (end > start && d[end - 1] == 0) --end;
                if (end > start) out.push_back({d + start, end - start});
            };
            std::size_t i = 0;
            while (i + 3 <= n) {
                if (d[i] == 0 && d[i + 1] == 0 && d[i + 2] == 1) {
                    if (in_nal) finish(i);
                    start = i + 3;
                    in_nal = true;
                    i += 3;
                } else {
                    if (!in_nal && d[i] != 0) return false;
                    ++i;
                }
            }
            if (!in_nal) return false;
            finish(n);
            return !out.empty();
        }

        // ---------- SPS (화면 크기와 avcC 의 High profile 꼬리에 필요한 만큼만) ----------
        struct BitReader {
            std::vector<std::uint8_t> b;   // emulation prevention(00 00 03) 을 뺀 RBSP
            std::size_t pos = 0;           // bit
            bool bad = false;
            std::uint32_t bit() {
                if (pos >= b.size() * 8) { bad = true; return 0; }
                const std::uint32_t v = (b[pos / 8] >> (7 - pos % 8)) & 1;
                ++pos;
                return v;
            }
            std::uint32_t bits(int n) {
                std::uint32_t v = 0;
                for (int i = 0; i < n; ++i) v = (v << 1) | bit();
                return v;
            }
            std::uint32_t ue() {
                int lead = 0;
                while (!bad && bit() == 0) {
                    if (++lead > 31) { bad = true; return 0; }
                }
                if (bad) return 0;
                return lead == 0 ? 0 : ((1u << lead) - 1 + bits(lead));
            }
            std::int32_t se() {
                const std::uint32_t k = ue();
                return (k & 1) ? static_cast<std::int32_t>((k + 1) / 2) : -static_cast<std::int32_t>(k / 2);
            }
        };
        struct SpsInfo {
            int profile = 0;
            bool high = false;   // chroma_format_idc·bit depth 가 SPS 에 있는 profile
            int chroma_format = 1, bit_depth_luma = 8, bit_depth_chroma = 8;
            int width = 0, height = 0;
        };
        bool parseSps(const Nal& sps, SpsInfo& out) {
            if (sps.len < 4) return false;
            BitReader r;
            r.b.reserve(sps.len);
            for (std::size_t i = 1; i < sps.len; ++i) {   // NAL 머리 1 바이트 뒤
                if (i >= 3 && sps.p[i] == 3 && sps.p[i - 1] == 0 && sps.p[i - 2] == 0) continue;
                r.b.push_back(sps.p[i]);
            }
            out.profile = static_cast<int>(r.bits(8));
            r.bits(16);   // constraint flags + level
            r.ue();       // seq_parameter_set_id
            const int p = out.profile;
            out.high = p == 100 || p == 110 || p == 122 || p == 244 || p == 44 || p == 83 || p == 86 || p == 118 ||
                       p == 128 || p == 138 || p == 139 || p == 134 || p == 135;
            if (out.high) {
                out.chroma_format = static_cast<int>(r.ue());
                if (out.chroma_format > 3) return false;
                if (out.chroma_format == 3) r.bit();   // separate_colour_plane_flag
                const std::uint32_t luma = r.ue(), chroma = r.ue();
                if (luma > 6 || chroma > 6) return false;
                out.bit_depth_luma = 8 + static_cast<int>(luma);
                out.bit_depth_chroma = 8 + static_cast<int>(chroma);
                r.bit();                               // qpprime_y_zero_transform_bypass_flag
                if (r.bit()) {                         // seq_scaling_matrix_present_flag
                    const int lists = out.chroma_format != 3 ? 8 : 12;
                    for (int i = 0; i < lists; ++i) {
                        if (!r.bit()) continue;
                        const int size = i < 6 ? 16 : 64;
                        int last = 8, next = 8;
                        for (int j = 0; j < size; ++j) {
                            if (next != 0) next = (last + r.se() + 256) % 256;
                            last = next == 0 ? last : next;
                        }
                    }
                }
            }
            r.ue();   // log2_max_frame_num_minus4
            const std::uint32_t poc_type = r.ue();
            if (poc_type == 0) {
                r.ue();
            } else if (poc_type == 1) {
                r.bit();
                r.se();
                r.se();
                const std::uint32_t cycle = r.ue();
                if (cycle > 255) return false;
                for (std::uint32_t i = 0; i < cycle; ++i) r.se();
            }
            r.ue();    // max_num_ref_frames
            r.bit();   // gaps_in_frame_num_value_allowed_flag
            const std::uint32_t w_mbs = r.ue();
            const std::uint32_t h_units = r.ue();
            const std::uint32_t frame_mbs_only = r.bit();
            if (!frame_mbs_only) r.bit();   // mb_adaptive_frame_field_flag
            r.bit();                        // direct_8x8_inference_flag
            std::uint32_t crop[4] = {0, 0, 0, 0};   // left right top bottom
            if (r.bit())
                for (auto& c : crop) c = r.ue();
            if (r.bad || w_mbs >= 1024 || h_units >= 1024) return false;
            for (const auto c : crop) if (c > 16384) return false;
            // crop 단위: 4:2:0 은 가로 2·세로 2 픽셀(field 면 세로 ×2), 4:2:2 는 가로 2, 4:4:4·흑백은 1
            const std::uint32_t sub_w = (out.chroma_format == 1 || out.chroma_format == 2) ? 2 : 1;
            const std::uint32_t sub_h = (out.chroma_format == 1 ? 2u : 1u) * (2 - frame_mbs_only);
            const std::uint32_t w = (w_mbs + 1) * 16, h = (h_units + 1) * 16 * (2 - frame_mbs_only);
            const std::uint32_t cw = (crop[0] + crop[1]) * sub_w, ch = (crop[2] + crop[3]) * sub_h;
            if (cw >= w || ch >= h) return false;
            out.width = static_cast<int>(w - cw);
            out.height = static_cast<int>(h - ch);
            return true;
        }

        bool sameNal(const Nal& a, const Nal& b) { return a.len == b.len && std::memcmp(a.p, b.p, a.len) == 0; }
        bool known(const std::vector<Nal>& set, const Nal& n) {
            for (const auto& s : set) if (sameNal(s, n)) return true;
            return false;
        }

        // ---------- init = ftyp + moov ----------
        // SPS/PPS 만의 함수여야 한다(시각·순번·길이를 넣지 말 것) — run 의 조각끼리 init 이 바이트까지 같다는 계약.
        void writeInit(std::string& o, const std::vector<Nal>& sps, const std::vector<Nal>& pps, const SpsInfo& info) {
            std::size_t b = open(o, "ftyp");
            o.append("iso6", 4);   // major: tfdt·default-base-is-moof 는 iso5/iso6 의 것
            u32(o, 0);
            o.append("iso6cmfcavc1", 12);
            close(o, b);

            const std::size_t moov = open(o, "moov");
            b = openFull(o, "mvhd", 0, 0);
            u32(o, 0); u32(o, 0);            // creation / modification (0 — init 이 시각에 의존하지 않게)
            u32(o, kTimescale);
            u32(o, 0);                       // duration: fragment 에만 있다
            u32(o, 0x00010000);              // rate 1.0
            u16(o, 0x0100);                  // volume 1.0
            zeros(o, 10);
            matrix(o);
            zeros(o, 24);                    // pre_defined
            u32(o, kTrackId + 1);            // next_track_ID
            close(o, b);

            const std::size_t trak = open(o, "trak");
            b = openFull(o, "tkhd", 0, 0x000007);   // enabled · in movie · in preview
            u32(o, 0); u32(o, 0);
            u32(o, kTrackId);
            u32(o, 0);
            u32(o, 0);                       // duration
            zeros(o, 8);
            u16(o, 0); u16(o, 0);            // layer, alternate_group
            u16(o, 0);                       // volume (비디오)
            u16(o, 0);
            matrix(o);
            u32(o, static_cast<std::uint32_t>(info.width) << 16);    // 16.16
            u32(o, static_cast<std::uint32_t>(info.height) << 16);
            close(o, b);

            const std::size_t mdia = open(o, "mdia");
            b = openFull(o, "mdhd", 0, 0);
            u32(o, 0); u32(o, 0);
            u32(o, kTimescale);
            u32(o, 0);
            u16(o, 0x55C4);                  // language "und"
            u16(o, 0);
            close(o, b);
            b = openFull(o, "hdlr", 0, 0);
            u32(o, 0);
            o.append("vide", 4);
            zeros(o, 12);
            o.append("VideoHandler", 13);    // 끝의 NUL 포함
            close(o, b);

            const std::size_t minf = open(o, "minf");
            b = openFull(o, "vmhd", 0, 1);
            zeros(o, 8);
            close(o, b);
            const std::size_t dinf = open(o, "dinf");
            const std::size_t dref = openFull(o, "dref", 0, 0);
            u32(o, 1);
            b = openFull(o, "url ", 0, 1);   // self-contained
            close(o, b);
            close(o, dref);
            close(o, dinf);

            const std::size_t stbl = open(o, "stbl");
            const std::size_t stsd = openFull(o, "stsd", 0, 0);
            u32(o, 1);
            const std::size_t avc1 = open(o, "avc1");
            zeros(o, 6);
            u16(o, 1);                       // data_reference_index
            zeros(o, 16);
            u16(o, static_cast<std::uint32_t>(info.width));
            u16(o, static_cast<std::uint32_t>(info.height));
            u32(o, 0x00480000);              // 72 dpi
            u32(o, 0x00480000);
            u32(o, 0);
            u16(o, 1);                       // frame_count
            zeros(o, 32);                    // compressorname
            u16(o, 0x0018);                  // depth
            u16(o, 0xFFFF);                  // pre_defined = -1
            b = open(o, "avcC");
            u8(o, 1);
            u8(o, sps[0].p[1]);              // profile_idc
            u8(o, sps[0].p[2]);              // constraint flags
            u8(o, sps[0].p[3]);              // level_idc
            u8(o, 0xFC | (kNalLengthSize - 1));
            u8(o, 0xE0 | static_cast<std::uint32_t>(sps.size()));
            for (const auto& s : sps) {
                u16(o, static_cast<std::uint32_t>(s.len));
                o.append(reinterpret_cast<const char*>(s.p), s.len);
            }
            u8(o, static_cast<std::uint32_t>(pps.size()));
            for (const auto& s : pps) {
                u16(o, static_cast<std::uint32_t>(s.len));
                o.append(reinterpret_cast<const char*>(s.p), s.len);
            }
            if (info.high) {   // High 계열은 avcC 끝에 chroma·bit depth 를 적는다(14496-15)
                u8(o, 0xFC | static_cast<std::uint32_t>(info.chroma_format));
                u8(o, 0xF8 | static_cast<std::uint32_t>(info.bit_depth_luma - 8));
                u8(o, 0xF8 | static_cast<std::uint32_t>(info.bit_depth_chroma - 8));
                u8(o, 0);      // SPS extension 없음
            }
            close(o, b);
            close(o, avc1);
            close(o, stsd);
            for (const char* empty : {"stts", "stsc"}) {
                b = openFull(o, empty, 0, 0);
                u32(o, 0);
                close(o, b);
            }
            b = openFull(o, "stsz", 0, 0);
            u32(o, 0); u32(o, 0);
            close(o, b);
            b = openFull(o, "stco", 0, 0);
            u32(o, 0);
            close(o, b);
            close(o, stbl);
            close(o, minf);
            close(o, mdia);
            close(o, trak);

            const std::size_t mvex = open(o, "mvex");
            b = openFull(o, "trex", 0, 0);
            u32(o, kTrackId);
            u32(o, 1);                       // default_sample_description_index
            u32(o, 0); u32(o, 0); u32(o, 0); // duration · size · flags — trun 이 샘플마다 적는다
            close(o, b);
            close(o, mvex);
            close(o, moov);
        }
    }

    std::optional<std::string> muxFmp4Segment(const SegmentMuxRequest& req, std::uint32_t* init_size, std::string* error) {
        if (init_size) *init_size = 0;
        const auto fail = [&](std::string msg) -> std::optional<std::string> {
            setErr(error, "fmp4: " + msg);
            return std::nullopt;
        };
        if (!req.packets || req.packets->empty()) return fail("no packets");
        const auto& packets = *req.packets;
        if (packets.front()->pts_steady_ns < req.run_base_ns) return fail("segment starts before the run base");

        // 1) 샘플: Annex-B → 길이 4 바이트 + NAL. SPS/PPS 는 첫 샘플에서 모아 avcC 로 보내고 샘플에서는 뺀다.
        struct Sample { std::uint32_t size = 0, duration = 0; bool sync = false; };
        std::vector<Sample> samples(packets.size());
        std::vector<Nal> sps, pps, nals;
        std::string mdat;
        std::size_t total = 0;
        for (const auto& p : packets) total += p->data.size();
        mdat.reserve(total + packets.size() * 16);
        for (std::size_t i = 0; i < packets.size(); ++i) {
            const auto& p = *packets[i];
            if (!splitAnnexB(p.data.data(), p.data.size(), nals))
                return fail("packet " + std::to_string(i) + " is not an Annex-B access unit");
            const std::size_t before = mdat.size();
            bool idr = false;
            for (const auto& n : nals) {
                const int type = n.type();
                if (type == 7 || type == 8) {
                    auto& set = type == 7 ? sps : pps;
                    if (i == 0) {
                        if (!known(set, n)) set.push_back(n);
                    } else if (!known(set, n)) {
                        return fail("parameter sets change inside the segment (packet " + std::to_string(i) + ")");
                    }
                    continue;
                }
                idr = idr || type == 5;
                if (n.len > 0xFFFFFFFFu) return fail("NAL too large");
                u32(mdat, static_cast<std::uint32_t>(n.len));
                mdat.append(reinterpret_cast<const char*>(n.p), n.len);
            }
            if (i == 0) {
                if (sps.empty() || pps.empty()) return fail("first packet has no SPS/PPS");
                if (!idr) return fail("first packet is not an IDR");
                if (sps.size() > 31 || pps.size() > 255) return fail("too many parameter sets");
                for (const auto& s : sps) if (s.len < 4 || s.len > 0xFFFF) return fail("bad SPS length");
                for (const auto& s : pps) if (s.len > 0xFFFF) return fail("bad PPS length");
            }
            if (mdat.size() == before) return fail("packet " + std::to_string(i) + " has no picture data");
            if (mdat.size() - before > 0xFFFFFFFFu) return fail("sample too large");
            samples[i].size = static_cast<std::uint32_t>(mdat.size() - before);
            samples[i].sync = idr;   // 패킷의 keyframe 표시가 아니라 실제 IDR NAL — 디코더가 보는 것과 같게
        }
        if (mdat.size() > 0xFFFFFF00u) return fail("segment too large for a 32-bit mdat");
        SpsInfo info;
        if (!parseSps(sps[0], info)) return fail("cannot parse the SPS");
        if (info.width > 0xFFFF || info.height > 0xFFFF) return fail("picture too large");

        // 2) 시각: 샘플 시각을 run 기준 90 kHz 틱으로 먼저 내림하고 길이는 이웃의 차 → 조각을 이어도 오차가 쌓이지 않는다
        const auto tick = [&](std::uint64_t ns) { return nsTo90k(ns - req.run_base_ns); };
        const std::uint64_t base_time = tick(packets.front()->pts_steady_ns);
        for (std::size_t i = 0; i < packets.size(); ++i) {
            const std::uint64_t t = tick(packets[i]->pts_steady_ns);
            std::uint64_t end = 0;
            if (i + 1 < packets.size()) {
                if (packets[i + 1]->pts_steady_ns <= packets[i]->pts_steady_ns)
                    return fail("PTS does not increase at packet " + std::to_string(i + 1));
                end = tick(packets[i + 1]->pts_steady_ns);
            } else if (req.end_ns > packets[i]->pts_steady_ns) {
                end = tick(req.end_ns);                                       // 배타적 끝 = 다음 조각 첫 키프레임
            } else if (packets[i]->duration_ns > 0) {
                end = tick(packets[i]->pts_steady_ns + packets[i]->duration_ns);
            } else if (i > 0) {
                end = t + samples[i - 1].duration;                            // 직전 프레임 간격
            } else {
                end = t + kTimescale / 30;                                    // 프레임 하나뿐이고 길이도 모름
            }
            if (end <= t) return fail("frame interval below one 90 kHz tick at packet " + std::to_string(i));
            if (end - t > 0xFFFFFFFFu) return fail("frame interval too long at packet " + std::to_string(i));
            samples[i].duration = static_cast<std::uint32_t>(end - t);
        }

        // 3) 쓰기: init, moof, mdat
        std::string out;
        out.reserve(1024 + samples.size() * 12 + mdat.size());
        writeInit(out, sps, pps, info);
        const std::size_t init_len = out.size();

        const std::size_t moof = open(out, "moof");
        std::size_t b = openFull(out, "mfhd", 0, 0);
        u32(out, req.segment_index + 1);   // 1 부터
        close(out, b);
        const std::size_t traf = open(out, "traf");
        b = openFull(out, "tfhd", 0, kTfhdDefaultBaseIsMoof);
        u32(out, kTrackId);
        close(out, b);
        b = openFull(out, "tfdt", 1, 0);
        u64(out, base_time);
        close(out, b);
        b = openFull(out, "trun", 0, kTrunDataOffset | kTrunDuration | kTrunSize | kTrunFlags);
        u32(out, static_cast<std::uint32_t>(samples.size()));
        const std::size_t data_offset_at = out.size();
        u32(out, 0);
        for (const auto& s : samples) {
            u32(out, s.duration);
            u32(out, s.size);
            u32(out, s.sync ? kFlagsSync : kFlagsNonSync);
        }
        close(out, b);
        close(out, traf);
        close(out, moof);
        // data_offset: moof 시작에서 mdat payload 첫 바이트까지 (default-base-is-moof)
        patch32(out, data_offset_at, static_cast<std::uint32_t>(out.size() - moof + 8));
        u32(out, static_cast<std::uint32_t>(mdat.size() + 8));
        out.append("mdat", 4);
        out.append(mdat);

        if (init_size) *init_size = static_cast<std::uint32_t>(init_len);
        return out;
    }

    // ================= 검사 =================

    namespace {
        struct BoxRef {
            std::uint32_t type = 0;
            std::size_t off = 0, body = 0, end = 0;   // box 시작, payload 시작, box 끝
        };
        constexpr std::uint32_t fourcc(const char (&s)[5]) {
            return (std::uint32_t(std::uint8_t(s[0])) << 24) | (std::uint32_t(std::uint8_t(s[1])) << 16) |
                   (std::uint32_t(std::uint8_t(s[2])) << 8) | std::uint32_t(std::uint8_t(s[3]));
        }
        std::string name(std::uint32_t t) {
            std::string s(4, '?');
            for (int i = 0; i < 4; ++i) {
                const char c = static_cast<char>(t >> (24 - 8 * i));
                if (c >= 0x20 && c < 0x7F) s[static_cast<std::size_t>(i)] = c;
            }
            return s;
        }

        struct Reader {
            const std::uint8_t* d;
            std::uint32_t r8(std::size_t o) const { return d[o]; }
            std::uint32_t r16(std::size_t o) const { return (std::uint32_t(d[o]) << 8) | d[o + 1]; }
            std::uint32_t r32(std::size_t o) const { return (r16(o) << 16) | r16(o + 2); }
            std::uint64_t r64(std::size_t o) const { return (std::uint64_t(r32(o)) << 32) | r32(o + 4); }

            // [from, to) 를 box 들로 정확히 나눈다. 크기가 구간을 넘거나 남는 bytes 가 있으면 false.
            bool children(std::size_t from, std::size_t to, std::vector<BoxRef>& out) const {
                out.clear();
                std::size_t o = from;
                while (o < to) {
                    if (to - o < 8) return false;
                    std::uint64_t size = r32(o);
                    std::size_t head = 8;
                    if (size == 1) {
                        if (to - o < 16) return false;
                        size = r64(o + 8);
                        head = 16;
                    }
                    if (size < head || size > to - o) return false;   // size 0("파일 끝까지")도 받지 않는다
                    out.push_back({r32(o + 4), o, o + head, o + static_cast<std::size_t>(size)});
                    o += static_cast<std::size_t>(size);
                }
                return true;
            }
        };
        // type 인 box 가 정확히 하나면 그것, 아니면 nullptr
        const BoxRef* only(const std::vector<BoxRef>& v, std::uint32_t type) {
            const BoxRef* hit = nullptr;
            for (const auto& b : v) {
                if (b.type != type) continue;
                if (hit) return nullptr;
                hit = &b;
            }
            return hit;
        }
        std::size_t count(const std::vector<BoxRef>& v, std::uint32_t type) {
            std::size_t n = 0;
            for (const auto& b : v) n += b.type == type;
            return n;
        }
    }

    std::optional<Fmp4Check> verifyFmp4Segment(const std::string& seg, std::uint32_t expect_init_size, std::string* why) {
        const auto fail = [&](std::string msg) -> std::optional<Fmp4Check> {
            setErr(why, std::move(msg));
            return std::nullopt;
        };
        const Reader r{reinterpret_cast<const std::uint8_t*>(seg.data())};
        Fmp4Check chk;

        // ---- 최상위: ftyp · moov · moof · mdat ----
        std::vector<BoxRef> top;
        if (seg.size() < 8 || r.r32(4) != fourcc("ftyp")) return fail("does not start with ftyp");
        if (!r.children(0, seg.size(), top)) return fail("top-level boxes do not fill the file (truncated or trailing bytes)");
        if (count(top, fourcc("moof")) > 1) return fail("more than one moof (want one fragment per segment)");
        if (top.size() != 4 || top[1].type != fourcc("moov") || top[2].type != fourcc("moof") ||
            top[3].type != fourcc("mdat")) {
            std::string got;
            for (const auto& b : top) got += (got.empty() ? "" : " ") + name(b.type);
            return fail("top-level layout is '" + got + "', want 'ftyp moov moof mdat'");
        }
        const BoxRef moov = top[1], moof = top[2], mdat = top[3];
        if (moov.end > 0xFFFFFFFFu) return fail("init larger than 4 GB");
        chk.init_size = static_cast<std::uint32_t>(moov.end);
        if (expect_init_size != 0 && chk.init_size != expect_init_size)
            return fail("init size is " + std::to_string(chk.init_size) + ", header says " + std::to_string(expect_init_size));

        // ---- moov ----
        std::vector<BoxRef> v, w;
        if (!r.children(moov.body, moov.end, v)) return fail("moov: bad child sizes");
        if (count(v, fourcc("trak")) != 1) return fail("moov: want exactly one trak");
        if (!only(v, fourcc("mvhd"))) return fail("moov: no mvhd");
        if (!only(v, fourcc("mvex"))) return fail("moov: no mvex (not a fragmented file)");
        const BoxRef trak = *only(v, fourcc("trak"));
        const BoxRef mvex = *only(v, fourcc("mvex"));

        if (!r.children(mvex.body, mvex.end, w)) return fail("mvex: bad child sizes");
        const BoxRef* trex = only(w, fourcc("trex"));
        if (!trex || trex->end - trex->body < 24) return fail("mvex: want exactly one trex");
        const std::uint32_t trex_track = r.r32(trex->body + 4);
        const std::uint32_t trex_duration = r.r32(trex->body + 12), trex_size = r.r32(trex->body + 16),
                            trex_flags = r.r32(trex->body + 20);

        if (!r.children(trak.body, trak.end, v)) return fail("trak: bad child sizes");
        if (!only(v, fourcc("tkhd")) || !only(v, fourcc("mdia"))) return fail("trak: no tkhd/mdia");
        const BoxRef tkhd = *only(v, fourcc("tkhd"));
        const BoxRef mdia = *only(v, fourcc("mdia"));
        if (tkhd.end - tkhd.body < 4) return fail("tkhd too short");
        const std::size_t tkhd_id_at = tkhd.body + 4 + (r.r8(tkhd.body) == 1 ? 16 : 8);
        if (tkhd.end < tkhd_id_at + 4) return fail("tkhd too short");
        const std::uint32_t track_id = r.r32(tkhd_id_at);
        if (track_id == 0 || trex_track != track_id) return fail("trex does not refer to the track");

        if (!r.children(mdia.body, mdia.end, v)) return fail("mdia: bad child sizes");
        if (!only(v, fourcc("mdhd")) || !only(v, fourcc("hdlr")) || !only(v, fourcc("minf")))
            return fail("mdia: no mdhd/hdlr/minf");
        const BoxRef mdhd = *only(v, fourcc("mdhd"));
        const BoxRef hdlr = *only(v, fourcc("hdlr"));
        const BoxRef minf = *only(v, fourcc("minf"));
        if (mdhd.end - mdhd.body < 4) return fail("mdhd too short");
        const std::size_t ts_at = mdhd.body + 4 + (r.r8(mdhd.body) == 1 ? 16 : 8);
        if (mdhd.end < ts_at + 4) return fail("mdhd too short");
        chk.timescale = r.r32(ts_at);
        if (chk.timescale == 0) return fail("mdhd timescale is 0");
        if (hdlr.end - hdlr.body < 12 || r.r32(hdlr.body + 8) != fourcc("vide")) return fail("track is not video");

        if (!r.children(minf.body, minf.end, v) || !only(v, fourcc("stbl"))) return fail("minf: no stbl");
        const BoxRef stbl = *only(v, fourcc("stbl"));
        if (!r.children(stbl.body, stbl.end, v) || !only(v, fourcc("stsd"))) return fail("stbl: no stsd");
        const BoxRef stsd = *only(v, fourcc("stsd"));
        if (stsd.end - stsd.body < 8 || r.r32(stsd.body + 4) != 1) return fail("stsd: want exactly one sample entry");
        if (!r.children(stsd.body + 8, stsd.end, w) || w.size() != 1) return fail("stsd: bad sample entry size");
        const BoxRef entry = w[0];
        const bool inband_ok = entry.type == fourcc("avc3");
        if (entry.type != fourcc("avc1") && !inband_ok) return fail("sample entry is '" + name(entry.type) + "', want avc1");
        if (entry.end - entry.body < 78) return fail("avc1 too short");
        chk.width = static_cast<int>(r.r16(entry.body + 24));
        chk.height = static_cast<int>(r.r16(entry.body + 26));
        if (!r.children(entry.body + 78, entry.end, w)) return fail("avc1: bad child sizes");
        const BoxRef* avcc = only(w, fourcc("avcC"));
        if (!avcc || avcc->end - avcc->body < 7 || r.r8(avcc->body) != 1) return fail("avc1: no avcC");
        const std::size_t nal_len = (r.r8(avcc->body + 4) & 3) + 1;
        {   // SPS · PPS 가 각각 하나 이상이고 길이가 box 안에 있다
            std::size_t o = avcc->body + 5;
            for (int pass = 0; pass < 2; ++pass) {
                if (o >= avcc->end) return fail("avcC truncated");
                const std::uint32_t n = pass == 0 ? (r.r8(o) & 0x1F) : r.r8(o);
                ++o;
                if (n == 0) return fail(pass == 0 ? "avcC has no SPS" : "avcC has no PPS");
                for (std::uint32_t i = 0; i < n; ++i) {
                    if (avcc->end - o < 2) return fail("avcC truncated");
                    const std::size_t len = r.r16(o);
                    o += 2;
                    if (len == 0 || len > avcc->end - o) return fail("avcC parameter set length");
                    if ((r.r8(o) & 0x1F) != (pass == 0 ? 7u : 8u)) return fail("avcC parameter set type");
                    o += len;
                }
            }
        }

        // ---- moof ----
        if (!r.children(moof.body, moof.end, v)) return fail("moof: bad child sizes");
        const BoxRef* mfhd = only(v, fourcc("mfhd"));
        if (!mfhd || mfhd->end - mfhd->body < 8) return fail("moof: no mfhd");
        chk.sequence = r.r32(mfhd->body + 4);
        if (count(v, fourcc("traf")) != 1) return fail("moof: want exactly one traf");
        const BoxRef traf = *only(v, fourcc("traf"));
        if (!r.children(traf.body, traf.end, v)) return fail("traf: bad child sizes");
        const BoxRef* tfhd = only(v, fourcc("tfhd"));
        const BoxRef* tfdt = only(v, fourcc("tfdt"));
        if (!tfhd || tfhd->end - tfhd->body < 8) return fail("traf: no tfhd");
        if (!tfdt) return fail("traf: no tfdt (segments could not be placed on the run timeline)");
        if (count(v, fourcc("trun")) != 1)
            return fail("traf: " + std::to_string(count(v, fourcc("trun"))) + " trun boxes, want exactly one");
        const BoxRef* trun = only(v, fourcc("trun"));

        const std::uint32_t tfhd_flags = r.r32(tfhd->body) & 0xFFFFFF;
        if (r.r32(tfhd->body + 4) != track_id) return fail("tfhd refers to another track");
        if (tfhd_flags & kTfhdBaseDataOffset) return fail("tfhd has base-data-offset (want default-base-is-moof)");
        if (!(tfhd_flags & kTfhdDefaultBaseIsMoof)) return fail("tfhd lacks default-base-is-moof");
        std::uint32_t def_duration = trex_duration, def_size = trex_size, def_flags = trex_flags;
        {
            std::size_t o = tfhd->body + 8;
            const auto opt = [&](std::uint32_t flag, std::uint32_t* into) {
                if (!(tfhd_flags & flag)) return true;
                if (tfhd->end - o < 4) return false;
                if (into) *into = r.r32(o);
                o += 4;
                return true;
            };
            if (!opt(kTfhdSampleDescIndex, nullptr) || !opt(kTfhdDefaultDuration, &def_duration) ||
                !opt(kTfhdDefaultSize, &def_size) || !opt(kTfhdDefaultFlags, &def_flags) || o != tfhd->end)
                return fail("tfhd length does not match its flags");
        }

        if (tfdt->end - tfdt->body < 8) return fail("tfdt too short");
        if (r.r8(tfdt->body) == 1) {
            if (tfdt->end - tfdt->body != 12) return fail("tfdt v1 length");
            chk.base_decode_time = r.r64(tfdt->body + 4);
        } else {
            chk.base_decode_time = r.r32(tfdt->body + 4);
        }

        if (trun->end - trun->body < 8) return fail("trun too short");
        const std::uint32_t trun_flags = r.r32(trun->body) & 0xFFFFFF;
        const std::uint32_t n_samples = r.r32(trun->body + 4);
        if (!(trun_flags & kTrunDataOffset)) return fail("trun has no data_offset");
        if (n_samples == 0) return fail("trun has no samples");
        const bool has_first = (trun_flags & kTrunFirstSampleFlags) != 0;
        const std::size_t fixed = 12 + (has_first ? 4 : 0);
        if (trun->end - trun->body < fixed) return fail("trun too short");
        const std::size_t per = 4 * std::size_t(!!(trun_flags & kTrunDuration) + !!(trun_flags & kTrunSize) +
                                                !!(trun_flags & kTrunFlags) + !!(trun_flags & kTrunCto));
        std::size_t o = trun->body + fixed;
        const std::size_t table = trun->end - o;
        if (per == 0 ? table != 0 : (table % per != 0 || table / per != n_samples))
            return fail("trun length does not match its sample count");
        const std::uint32_t first_flags = has_first ? r.r32(trun->body + 12) : 0;

        // data_offset 은 moof 시작 기준(default-base-is-moof) — mdat payload 의 첫 바이트여야 한다
        const std::int64_t data_offset = static_cast<std::int32_t>(r.r32(trun->body + 8));
        if (data_offset < 0 || static_cast<std::uint64_t>(data_offset) != mdat.body - moof.off)
            return fail("trun data_offset " + std::to_string(data_offset) + " does not point at the mdat payload (" +
                        std::to_string(mdat.body - moof.off) + ")");

        // ---- 샘플 ----
        std::size_t pos = mdat.body;
        for (std::uint32_t i = 0; i < n_samples; ++i) {
            std::uint32_t duration = def_duration, size = def_size, flags = def_flags;
            if (trun_flags & kTrunDuration) { duration = r.r32(o); o += 4; }
            if (trun_flags & kTrunSize) { size = r.r32(o); o += 4; }
            if (trun_flags & kTrunFlags) { flags = r.r32(o); o += 4; }
            else if (i == 0 && has_first) flags = first_flags;
            if (trun_flags & kTrunCto) o += 4;
            const std::string at = "sample " + std::to_string(i);
            if (duration == 0) return fail(at + ": duration 0");
            if (size == 0 || size > mdat.end - pos) return fail(at + ": size runs past the mdat");
            // NAL 길이 사슬이 샘플을 정확히 채워야 한다
            bool idr = false;
            std::size_t q = pos;
            const std::size_t end = pos + size;
            while (q < end) {
                if (end - q < nal_len) return fail(at + ": NAL length field cut off");
                std::size_t len = 0;
                for (std::size_t k = 0; k < nal_len; ++k) len = (len << 8) | r.r8(q + k);
                q += nal_len;
                if (len == 0 || len > end - q)
                    return fail(at + ": NAL length " + std::to_string(len) + " exceeds the sample");
                const int type = static_cast<int>(r.r8(q) & 0x1F);
                idr = idr || type == 5;
                if (!inband_ok && (type == 7 || type == 8)) return fail(at + ": SPS/PPS inside an avc1 sample");
                q += len;
            }
            const bool sync = !(flags & kSampleIsNonSync);
            if (i == 0 && !idr) return fail("first sample is not an IDR");
            if (sync != idr) return fail(at + (idr ? ": IDR flagged non-sync" : ": non-IDR flagged sync"));
            chk.sync_samples += sync ? 1 : 0;
            chk.duration += duration;
            pos = end;
        }
        if (pos != mdat.end)
            return fail("sample sizes sum to " + std::to_string(pos - mdat.body) + ", mdat payload is " +
                        std::to_string(mdat.end - mdat.body));
        chk.samples = n_samples;
        return chk;
    }

    bool fmp4Continues(const Fmp4Check& prev, const Fmp4Check& next, std::string* why) {
        if (prev.timescale != next.timescale) {
            setErr(why, "timescale changes");
            return false;
        }
        if (next.base_decode_time != prev.base_decode_time + prev.duration) {
            setErr(why, "tfdt " + std::to_string(next.base_decode_time) + " != previous tfdt + duration " +
                            std::to_string(prev.base_decode_time + prev.duration));
            return false;
        }
        if (next.sequence != prev.sequence + 1) {
            setErr(why, "sequence " + std::to_string(next.sequence) + " does not follow " + std::to_string(prev.sequence));
            return false;
        }
        return true;
    }

}
