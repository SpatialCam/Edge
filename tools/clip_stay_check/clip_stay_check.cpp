// 체류 전체 영상(카메라 연속 녹화 조각) 자가 검증: 합성 패킷(25 fps, GOP 1 s) → ClipRecorder 의 링 + StayRecorder → 조각.
// 카메라·GStreamer·서버 불필요. proto ClipHeader 14–18 의 엣지 쪽 규칙을 고정한다.
//   a) 체류 하나, ENDED 가 늦게 옴(끝 시각이 이미 보낸 조각 안): 조각 10 s, 키프레임 시작, end(k) == start(k+1)(ns·wall ms),
//      run id·index·event id, episode_ids, 마지막 = 첫 GOP 만 담은 RunEnd, wall 은 run 을 연 STARTED 스탬프 기준
//   b) 끝 시각이 열린 조각 안: 그 시각에서 잘라 RunEnd
//   c) 끝 시각이 아직 미래: 그 시각을 넘는 첫 패킷에서 RunEnd(그 패킷은 빠짐)
//   d) run 도중 두 번째 체류: 합류한 조각부터 episode_ids 에 적힘, 먼저 끝난 체류는 다음 조각부터 빠짐, 끝을 기다리던 run 에
//      새 체류가 오면 이어짐(run 하나)
//   e) 체류당 상한: 넘은 체류는 다음 조각부터 빠지고 ENDED 는 false(원래의 클립), capped 만 남으면 run 이 그 시각에서 끝남
//   f) 중단: flush·입력 재시작 → Interrupted + truncated, 그때 열려 있던 체류의 ENDED 는 true(한 번만),
//      끝까지 받은 뒤의 flush 는 RunEnd, 끝을 기다리다 stall(tick) → Interrupted, 재시작 뒤 체류는 새 run(index 0)
//   g) ENDED 가 오지 않는 동안(가림 이어받기·F2 보류 — 그래프가 ENDED 를 내지 않는다) run 이 계속되고 조각이 계속 나감
//   h) 링이 PRE 보다 짧음 → 첫 조각만 truncated, 링이 비어 있음 → 덮지 않음(ENDED false)
//   i) run 이 끝난 뒤의 체류 = 새 run(index 0, 다른 run id). 앞 run 의 끝과 겹칠 수 있다
//   j) 같은 패킷·같은 STARTED 가 다시 와도 한 번만, STARTED 가 늦게 수용되면 링에 쌓인 만큼 바로 여러 조각,
//      추적 상한(max_stays)을 넘은 체류는 덮지 않음
//   k) 계약 세부(proto 85ac1eb): POST 꼬리가 걸친 다음 조각에도 적음(경계에서 끝나면 안 적음), 조각 도중 닫힌 체류도 적음,
//      동시에 16 개까지 덮고 17 번째는 덮지 않음, 한 조각에 16 개를 넘으면 먼저 적힌 16 개 + 통계, 배타적 끝
//      (duration 을 모르는 패킷, 프레임 하나짜리 조각), 모든 조각 길이 ≤ 10 s + GOP. 상한에서 끝나는 run 은 e)
#include "clip/clip_recorder.hpp"
#include "clip/stay_recorder.hpp"

#include <spdlog/spdlog.h>

#include <cstdio>
#include <memory>
#include <string>
#include <vector>

using namespace edge;

namespace {
    int g_pass = 0, g_fail = 0;
#define CHECK(cond, ...)                                       \
    do {                                                       \
        if (cond) { ++g_pass; std::printf("  [ ok ] "); }      \
        else { ++g_fail; std::printf("  [FAIL] "); }           \
        std::printf(__VA_ARGS__);                              \
        std::printf("\n");                                     \
    } while (0)

    constexpr std::uint64_t kMs = 1'000'000ULL;
    constexpr std::uint64_t kSec = 1'000'000'000ULL;
    constexpr std::uint64_t kFrame = 40 * kMs;   // 25 fps → 1 s 가 정확히 25 프레임
    constexpr std::int64_t kWall0 = 1'700'000'000'000LL;
    const char* kInstance = "cam-1-1700000000000";

    std::uint64_t ms(std::uint64_t v) { return v * kMs; }
    using End = clip::SegmentEnd;

    struct Rig {
        std::vector<clip::RawSegment> segs;
        clip::ClipRecorder rec;
        clip::StayRecorder stay;
        std::uint64_t t = 0;   // 다음 패킷 PTS
        std::uint64_t dur = kFrame;   // 패킷의 duration (0 = 모름)
        std::uint64_t no_key_from = 0, no_key_to = 0;   // 이 사이(양끝 제외)에는 키프레임이 없다
        static clip::ClipRecorder::Params ringParams() {
            clip::ClipRecorder::Params p;
            p.ring.window_ns = 28 * kSec;
            return p;
        }
        explicit Rig(clip::StayRecorder::Params sp = {})
            : rec(ringParams(), [](clip::RawClip&&) {}),
              stay(sp, [this](std::uint64_t target) { return rec.ringFrom(target); },
                   [this](clip::RawSegment&& s) { segs.push_back(std::move(s)); }) {}
        clip::PacketPtr make(std::uint64_t pts) {
            auto pk = std::make_shared<capture::EncodedPacket>();
            pk->data.assign(100, 0x11);
            pk->pts_steady_ns = pts;
            pk->duration_ns = dur;
            pk->keyframe = (pts % kSec) == 0 && !(pts > no_key_from && pts < no_key_to);   // GOP 1 s
            return pk;
        }
        void feedUntil(std::uint64_t until_ms) {   // 그 시각의 패킷까지(포함)
            for (; t <= ms(until_ms); t += kFrame) {
                const clip::PacketPtr pk = make(t);
                rec.onPacket(pk);
                stay.onPacket(pk);
            }
        }
        // STARTED: 이벤트 시각 = 체류 시작 − 0.5 s(lead), 그 스탬프의 wall = kWall0 + 시각(ms)
        bool start(const std::string& ep, std::uint64_t start_ms) {
            clip::StayRecorder::StayStart s;
            s.episode_id = std::string(kInstance) + "-" + ep;
            s.instance_id = kInstance;
            s.start_ns = ms(start_ms);
            s.stamp_ts_ns = ms(start_ms - 500);
            s.stamp_wall_ms = kWall0 + static_cast<std::int64_t>(start_ms - 500);
            return stay.onStayStarted(s);
        }
        bool end(const std::string& ep, std::uint64_t end_ms) {
            return stay.onStayEnded(std::string(kInstance) + "-" + ep, ms(end_ms));
        }
    };

    std::string id(const char* ep) { return std::string(kInstance) + "-" + ep; }

    // 모든 조각에 공통인 조건: 키프레임 시작, PTS 오름차순, 시작/끝이 패킷과 맞음, run 안에서 이어짐
    void checkShape(const std::vector<clip::RawSegment>& v, const char* tag) {
        bool key = true, order = true, bounds = true, contig = true, wall = true, index = true, len = true, cap = true;
        for (std::size_t i = 0; i < v.size(); ++i) {
            const auto& s = v[i];
            if (s.packets.empty() || !s.packets.front()->keyframe) { key = false; continue; }
            for (std::size_t k = 1; k < s.packets.size(); ++k)
                if (s.packets[k]->pts_steady_ns <= s.packets[k - 1]->pts_steady_ns) order = false;
            if (s.start_ns != s.packets.front()->pts_steady_ns || s.end_ns <= s.packets.back()->pts_steady_ns) bounds = false;
            if (s.end_wall_ms <= s.start_wall_ms || s.end_ns - s.start_ns > 11 * kSec) len = false;
            if (s.episode_ids.size() > clip::kMaxSegmentEpisodes) cap = false;
            if (i == 0) continue;
            const auto& p = v[i - 1];
            if (p.run_id != s.run_id) {
                if (s.index != 0 || p.end == End::Continues) index = false;
                continue;
            }
            if (s.index != p.index + 1 || p.end != End::Continues) index = false;
            if (p.end_ns != s.start_ns) contig = false;
            if (p.end_wall_ms != s.start_wall_ms) wall = false;
            if (s.run_base_ns != p.run_base_ns) contig = false;
        }
        CHECK(key && order && bounds, "%s: every segment starts with a keyframe, PTS increase, start/end match the packets", tag);
        CHECK(contig && wall && index,
              "%s: within a run end(k) == start(k+1) in ns and wall ms, index +1, only the last segment is not CONTINUES", tag);
        CHECK(len && cap, "%s: end is exclusive and after start, no segment longer than 10 s + one GOP, at most 16 episode ids", tag);
    }
    std::size_t totalPackets(const std::vector<clip::RawSegment>& v) {
        std::size_t n = 0;
        for (const auto& s : v) n += s.packets.size();
        return n;
    }
    bool episodes(const clip::RawSegment& s, std::vector<std::string> want) { return s.episode_ids == want; }

    void testSingleStayLateEnded() {
        std::printf("[a] one stay, ENDED accepted late\n");
        Rig r;
        r.feedUntil(10000);
        CHECK(r.start("ep1", 6500), "STARTED accepted -> the stay is covered");
        CHECK(r.segs.empty() && r.stay.stats().run_open && r.stay.stats().segment_packets == 176,
              "run open from the keyframe at or before start - PRE (3.0 s): %zu packets in the open segment (want 176)",
              r.stay.stats().segment_packets);
        r.feedUntil(40000);
        CHECK(r.segs.size() == 3, "three 10 s segments cut while the stay is open, sent as they are cut (%zu)", r.segs.size());
        CHECK(r.end("ep1", 30000), "ENDED accepted -> covered by segments (no ENDED clip)");
        CHECK(r.segs.size() == 4 && !r.stay.stats().run_open, "run closed with a fourth segment (%zu)", r.segs.size());
        if (r.segs.size() != 4) return;
        checkShape(r.segs, "a");
        bool len = true, ids = true, eps = true;
        for (int i = 0; i < 3; ++i) {
            const auto& s = r.segs[static_cast<std::size_t>(i)];
            len = len && s.start_ns == ms(3000 + 10000 * static_cast<std::uint64_t>(i)) && s.end_ns - s.start_ns == 10 * kSec &&
                  s.packets.size() == 250 && s.end == End::Continues && !s.truncated;
        }
        for (int i = 0; i < 4; ++i) {
            const auto& s = r.segs[static_cast<std::size_t>(i)];
            ids = ids && s.run_id == std::string(kInstance) + "-r1" && s.index == i &&
                  s.eventId() == std::string(kInstance) + "-r1-s" + std::to_string(i) && s.run_base_ns == ms(3000);
            eps = eps && episodes(s, {id("ep1")});
        }
        CHECK(len, "segments 0-2: [3,13) [13,23) [23,33), 250 packets each, CONTINUES, not truncated");
        CHECK(ids, "run id <instance>-r1, index 0..3, event id <run>-s<index>, one run base (3.0 s)");
        CHECK(eps, "every segment lists the stay");
        // 끝 시각(30 + POST 2 = 32 s)은 이미 보낸 조각 [23,33) 안 → 열린 조각의 첫 GOP 만 RunEnd 로
        const auto& last = r.segs[3];
        CHECK(last.end == End::RunEnd && last.start_ns == ms(33000) && last.end_ns == ms(34000) && last.packets.size() == 25 &&
                  !last.truncated,
              "last: the end (32 s) is inside a segment already sent -> first GOP only [33,34) as RUN_END (%zu packets)",
              last.packets.size());
        // wall: run 을 연 STARTED 의 스탬프(steady 6.0 s ↔ kWall0 + 6000) 기준
        CHECK(r.segs[0].start_wall_ms == kWall0 + 3000 && r.segs[0].end_wall_ms == kWall0 + 13000 &&
                  last.end_wall_ms == kWall0 + 34000,
              "wall times follow the opening STARTED stamp (start %lld, want %lld)",
              static_cast<long long>(r.segs[0].start_wall_ms), static_cast<long long>(kWall0 + 3000));
        const auto st = r.stay.stats();
        CHECK(st.runs == 1 && st.segments == 4 && st.run_end == 1 && st.interrupted == 0 && st.stays_covered == 1 &&
                  st.ended_covered == 1 && st.open_stays == 0,
              "stats: runs %llu segments %llu run_end %llu", static_cast<unsigned long long>(st.runs),
              static_cast<unsigned long long>(st.segments), static_cast<unsigned long long>(st.run_end));
        CHECK(!r.end("ep1", 30000), "a second ENDED for the same stay is not covered (nothing tracked)");
    }

    void testEndInsideOpenSegment() {
        std::printf("[b] the end is inside the open segment\n");
        Rig r;
        r.feedUntil(10000);
        r.start("ep1", 6500);
        r.feedUntil(20000);
        CHECK(r.end("ep1", 17000) && r.segs.size() == 2, "ENDED (last in radius 17 s) closes the run at once (%zu segments)",
              r.segs.size());
        if (r.segs.size() != 2) return;
        checkShape(r.segs, "b");
        const auto& last = r.segs[1];
        CHECK(last.end == End::RunEnd && last.start_ns == ms(13000) && last.packets.back()->pts_steady_ns == ms(19000) &&
                  last.end_ns == ms(19040) && last.packets.size() == 151 && !last.truncated,
              "last segment trimmed at end + POST (19.0 s): [13, 19.04), %zu packets", last.packets.size());
    }

    void testEndInFuture() {
        std::printf("[c] the end is still in the future\n");
        Rig r;
        r.feedUntil(10000);
        r.start("ep1", 6500);
        r.feedUntil(15000);
        CHECK(r.end("ep1", 15000) && r.segs.size() == 1 && r.stay.stats().run_open,
              "ENDED with end + POST (17 s) ahead of the packets (15 s): covered, run waits");
        r.feedUntil(17000);
        CHECK(r.segs.size() == 1 && r.stay.stats().run_open, "a packet at the end time itself does not close the run");
        r.feedUntil(18000);
        CHECK(r.segs.size() == 2 && !r.stay.stats().run_open, "the first packet past the end closes the run");
        if (r.segs.size() != 2) return;
        checkShape(r.segs, "c");
        CHECK(r.segs[1].end == End::RunEnd && r.segs[1].packets.back()->pts_steady_ns == ms(17000) &&
                  r.segs[1].end_ns == ms(17040) && r.segs[1].packets.size() == 101,
              "last segment [13, 17.04), the packet past the end is not in it (%zu packets)", r.segs[1].packets.size());
    }

    void testSecondStayMidRun() {
        std::printf("[d] a second stay in the middle of a run\n");
        Rig r;
        r.feedUntil(10000);
        r.start("ep1", 6500);
        r.feedUntil(14000);
        CHECK(r.start("ep2", 10500) && r.stay.stats().runs == 1 && r.stay.stats().open_stays == 2,
              "second STARTED joins the open run (no new run)");
        r.feedUntil(20000);
        CHECK(r.end("ep1", 18000) && r.stay.stats().run_open, "first stay ends -> covered, run continues for the second");
        r.feedUntil(30000);
        CHECK(r.end("ep2", 29000) && r.stay.stats().run_open && r.segs.size() == 2,
              "second stay ends (end + POST 31 s not reached yet) -> run waits");
        CHECK(r.start("ep3", 28000) && r.stay.stats().runs == 1, "a third stay arrives while the run waits -> same run goes on");
        r.feedUntil(36000);
        CHECK(r.stay.stats().run_open && r.segs.size() == 3, "the old end (31 s) no longer closes the run");
        r.end("ep3", 35000);
        r.feedUntil(38000);
        CHECK(r.segs.size() == 4 && !r.stay.stats().run_open, "run closed after the third stay (%zu segments)", r.segs.size());
        if (r.segs.size() != 4) return;
        checkShape(r.segs, "d");
        CHECK(episodes(r.segs[0], {id("ep1")}),
              "segment 0 [3,13) was sent before ep2's STARTED was accepted -> lists ep1 only (the server links ep2 by time)");
        CHECK(episodes(r.segs[1], {id("ep1"), id("ep2")}), "segment 1 [13,23): both stays (ep2 joined, ep1 ended during it)");
        CHECK(episodes(r.segs[2], {id("ep2"), id("ep3")}), "segment 2 [23,33): ep1 is gone, ep2 and the joining ep3");
        CHECK(episodes(r.segs[3], {id("ep3")}) && r.segs[3].end == End::RunEnd && r.segs[3].end_ns == ms(37040),
              "segment 3 [33,37.04): ep3 only, RUN_END at its end + POST");
        CHECK(r.segs[3].run_id == r.segs[0].run_id && totalPackets(r.segs) == (37000 - 3000) / 40 + 1,
              "one run, no packet lost or repeated across the segments (%zu)", totalPackets(r.segs));
    }

    void testCap() {
        std::printf("[e] per-stay limit\n");
        clip::StayRecorder::Params p;
        p.max_stay_ns = 20 * kSec;
        {
            Rig r(p);
            r.feedUntil(10000);
            r.start("ep1", 6500);
            r.feedUntil(40000);
            CHECK(r.segs.size() == 3 && !r.stay.stats().run_open && r.stay.stats().stays_capped == 1,
                  "only stay reaches the limit (start + 20 s = 26.5 s) -> run ends there (%zu segments)", r.segs.size());
            if (r.segs.size() == 3) {
                checkShape(r.segs, "e1");
                CHECK(r.segs[2].end == End::RunEnd && r.segs[2].packets.back()->pts_steady_ns == ms(26480) &&
                          r.segs[2].end_ns == ms(26520) && episodes(r.segs[2], {id("ep1")}),
                      "last segment [23, 26.52): RUN_END at the limit time (the last open stay ended by the cap), lists the stay");
            }
            CHECK(!r.end("ep1", 39000), "ENDED of a capped stay is not covered -> it requests its own clip");
            CHECK(r.segs.size() == 3 && r.stay.stats().ended_uncovered == 1, "and it does not produce a segment");
        }
        {
            Rig r(p);
            r.feedUntil(10000);
            r.start("ep1", 6500);     // 상한 26.5 s
            r.feedUntil(22000);
            r.start("ep2", 18500);    // 상한 38.5 s
            r.feedUntil(45000);
            CHECK(r.segs.size() == 4 && !r.stay.stats().run_open && r.stay.stats().stays_capped == 2,
                  "two stays: the run goes on past the first limit and ends at the second (%zu segments)", r.segs.size());
            if (r.segs.size() == 4) {
                checkShape(r.segs, "e2");
                CHECK(episodes(r.segs[2], {id("ep1"), id("ep2")}) && episodes(r.segs[3], {id("ep2")}),
                      "the capped stay is listed in the segment where it hit the limit, not after");
                CHECK(r.segs[3].end == End::RunEnd && r.segs[3].end_ns == ms(38520), "run ends at the second limit (38.5 s)");
            }
            CHECK(!r.end("ep1", 44000) && !r.end("ep2", 44000), "both ENDED keep their own clips");
            // capped 체류가 ENDED 를 기다리는 동안 새 체류가 오면 새 run — capped 는 세지 않는다
        }
        {
            Rig r(p);
            r.feedUntil(10000);
            r.start("ep1", 6500);
            r.feedUntil(40000);       // ep1 capped, run 끝
            CHECK(r.start("ep2", 36500) && r.stay.stats().runs == 2 && r.stay.stats().open_stays == 1,
                  "a new stay while a capped one still waits for its ENDED -> new run, the capped stay is not counted");
            r.feedUntil(50000);
            CHECK(r.end("ep2", 45000) && !r.stay.stats().run_open, "the new run ends with its own stay");
            CHECK(episodes(r.segs.back(), {id("ep2")}) && r.segs.back().run_id == std::string(kInstance) + "-r2",
                  "the new run's segments do not list the capped stay");
            CHECK(!r.end("ep1", 49000), "the capped stay's ENDED is still not covered");
        }
        {
            // 늦은 STARTED 가 이미 상한을 넘었다(상한 5 s: 6.5 + 5 = 11.5 s < 링의 첫 패킷 20.0 s): run 을 열어도 조각 없이
            // 바로 끝난다 → 거절이다. run 도, 덮은 체류도 세지 않는다
            clip::StayRecorder::Params sp;
            sp.max_stay_ns = 5 * kSec;
            Rig r(sp);
            r.t = ms(20000);
            r.feedUntil(25000);
            const bool accepted = r.start("ep1", 6500);
            const auto st = r.stay.stats();
            CHECK(!accepted && !st.run_open && r.segs.empty(), "late STARTED already past the per-stay limit: not covered, no run");
            CHECK(st.runs == 0 && st.stays_covered == 0 && st.stays_rejected == 1 && st.stays_capped == 0 && st.open_stays == 0,
                  "counted as rejected, not as a run or a covered stay (runs %llu, covered %llu, rejected %llu)",
                  static_cast<unsigned long long>(st.runs), static_cast<unsigned long long>(st.stays_covered),
                  static_cast<unsigned long long>(st.stays_rejected));
            CHECK(!r.end("ep1", 24000) && r.stay.stats().ended_uncovered == 1 && r.segs.empty(),
                  "its ENDED is not covered -> it requests its own clip");
            CHECK(r.start("ep2", 23000) && r.stay.stats().runs == 1 && r.stay.stats().run_open && r.stay.stats().stays_covered == 1,
                  "a stay still inside its limit opens a run as usual");
            // 경계: 링의 첫 패킷이 정확히 상한 시각(15.0 + 5 = 20.0 s) → 아직 상한 안이다. 그 한 프레임을 담고 끝난다
            Rig q(sp);
            q.t = ms(20000);
            q.feedUntil(25000);
            CHECK(q.start("ep1", 15000) && q.stay.stats().runs == 1 && q.stay.stats().stays_rejected == 0 &&
                      q.stay.stats().stays_capped == 1 && q.segs.size() == 1,
                  "ring start exactly at the limit time: accepted, the run holds that frame and ends at the limit (%zu segments)",
                  q.segs.size());
            if (q.segs.size() == 1)
                CHECK(q.segs[0].end == End::RunEnd && q.segs[0].packets.size() == 1 && q.segs[0].start_ns == ms(20000) &&
                          episodes(q.segs[0], {id("ep1")}),
                      "RUN_END with the one frame at 20.0 s, lists the stay");
        }
        {
            // 열린 run 에 합류하려는 늦은 STARTED 도 같다(상한 5 s: 6.5 + 5 = 11.5 s < run 의 마지막 패킷 27.0 s): 거절이고,
            // 끝을 기다리던 run 을 되살리지 않으며 조각에 적히지 않는다
            clip::StayRecorder::Params sp;
            sp.max_stay_ns = 5 * kSec;
            Rig r(sp);
            r.t = ms(20000);
            r.feedUntil(25000);
            CHECK(r.start("ep1", 23000) && r.stay.stats().run_open, "a stay inside its limit opens the run");
            r.feedUntil(27000);
            CHECK(r.end("ep1", 26500) && r.stay.stats().run_open, "its ENDED is covered, the run waits for the tail");
            const bool accepted = r.start("ep2", 6500);
            const auto st = r.stay.stats();
            CHECK(!accepted && st.runs == 1 && st.stays_covered == 1 && st.stays_rejected == 1 && st.stays_capped == 0 &&
                      st.open_stays == 0,
                  "late STARTED past the per-stay limit does not join the open run (covered %llu, rejected %llu, open %llu)",
                  static_cast<unsigned long long>(st.stays_covered), static_cast<unsigned long long>(st.stays_rejected),
                  static_cast<unsigned long long>(st.open_stays));
            r.feedUntil(31000);
            CHECK(!r.stay.stats().run_open && !r.segs.empty() && r.segs.back().end == End::RunEnd &&
                      r.stay.stats().interrupted == 0,
                  "the run still closes with RUN_END at its own stay's tail");
            for (const auto& sg : r.segs) CHECK(episodes(sg, {id("ep1")}), "segments list the covered stay only");
            CHECK(!r.end("ep2", 28000), "the rejected stay's ENDED is not covered");
            // 경계: run 의 마지막 패킷이 정확히 상한 시각(21.0 + 5 = 26.0 s) → 아직 상한 안이라 합류한다
            Rig q(sp);
            q.t = ms(20000);
            q.feedUntil(25000);
            CHECK(q.start("ep1", 23000), "boundary rig: the run opens");
            q.feedUntil(26000);
            CHECK(q.start("ep2", 21000) && q.stay.stats().stays_rejected == 0 && q.stay.stats().stays_covered == 2,
                  "last packet exactly at the limit time: the stay joins the run");
        }
    }

    void testInterrupt() {
        std::printf("[f] interruptions\n");
        {
            Rig r;
            r.feedUntil(10000);
            r.start("ep1", 6500);
            r.feedUntil(18000);
            r.stay.flush();
            CHECK(r.segs.size() == 2 && !r.stay.stats().run_open, "flush with an open stay closes the run (%zu segments)",
                  r.segs.size());
            if (r.segs.size() == 2) {
                checkShape(r.segs, "f1");
                CHECK(r.segs[1].end == End::Interrupted && r.segs[1].truncated && r.segs[1].end_ns == ms(18040) &&
                          episodes(r.segs[1], {id("ep1")}),
                      "open segment sent as INTERRUPTED + truncated with what was received [13, 18.04)");
            }
            CHECK(r.end("ep1", 18000), "the stay's ENDED after the interruption is still covered (no ENDED clip)");
            CHECK(!r.end("ep1", 18000), "but only once");
            CHECK(r.segs.size() == 2, "and it produces no segment");
            r.stay.flush();
            CHECK(r.segs.size() == 2, "a second flush does nothing");
        }
        {
            Rig r;
            r.feedUntil(10000);
            r.start("ep1", 6500);
            r.feedUntil(15000);
            r.end("ep1", 14000);     // 끝 16 s — 아직 미래
            r.feedUntil(16000);
            r.stay.flush();
            CHECK(r.segs.size() == 2 && r.segs[1].end == End::RunEnd && !r.segs[1].truncated &&
                      r.segs[1].packets.back()->pts_steady_ns == ms(16000),
                  "flush after the packets reached the end: RUN_END, not truncated");
        }
        {
            Rig r;
            r.feedUntil(10000);
            r.start("ep1", 6500);
            r.feedUntil(15000);
            r.end("ep1", 14500);     // 끝 16.5 s, 패킷은 15 s 에서 멈춤
            r.stay.tick(ms(19000));
            CHECK(r.segs.size() == 1 && r.stay.stats().run_open, "no packets: still waiting before end + stall (19.5 s)");
            r.stay.tick(ms(19600));
            CHECK(r.segs.size() == 2 && r.segs[1].end == End::Interrupted && r.segs[1].truncated && !r.stay.stats().run_open,
                  "stalled past end + 3 s -> INTERRUPTED + truncated");
            // 열린 체류가 있는 run 은 tick 이 닫지 않는다(입력 감시가 체류를 닫는다)
            Rig q;
            q.feedUntil(10000);
            q.start("ep1", 6500);
            q.stay.tick(ms(600000));
            CHECK(q.stay.stats().run_open && q.segs.empty(), "tick never closes a run that still has an open stay");
        }
        {
            Rig r;
            r.feedUntil(10000);
            r.start("ep1", 6500);
            r.feedUntil(18000);
            r.rec.onInputRestart();   // main 과 같은 순서: 링 비움 → 조각 중단
            r.stay.onInputRestart();
            CHECK(r.segs.size() == 2 && r.segs[1].end == End::Interrupted && r.segs[1].truncated,
                  "input restart: INTERRUPTED + truncated");
            r.t = ms(25000);          // 새 파이프라인의 패킷
            r.feedUntil(34000);
            CHECK(r.segs.size() == 2, "packets of the new pipeline do not reach the old run");
            CHECK(r.start("ep2", 30500), "a stay after the restart is covered");
            r.feedUntil(45000);
            r.end("ep2", 40000);
            CHECK(r.segs.size() == 4, "second run: two segments (%zu in total)", r.segs.size());
            if (r.segs.size() == 4) {
                checkShape(r.segs, "f4");
                CHECK(r.segs[2].run_id == std::string(kInstance) + "-r2" && r.segs[2].index == 0 &&
                          r.segs[2].run_base_ns == ms(27000) && r.segs[2].start_ns == ms(27000),
                      "new run id (-r2), index 0, its own time base (27.0 s = keyframe at or before start - PRE)");
                CHECK(r.segs[3].end == End::RunEnd && r.segs[3].packets.back()->pts_steady_ns == ms(42000),
                      "second run ends normally at end + POST (42 s)");
            }
        }
    }

    void testNoEndedKeepsRunOpen() {
        std::printf("[g] no ENDED (occlusion carry-over, F2 hold) -> the run goes on\n");
        Rig r;
        r.feedUntil(10000);
        r.start("ep1", 6500);
        r.feedUntil(120000);
        bool all = r.segs.size() == 11;
        for (const auto& s : r.segs) all = all && s.end == End::Continues && episodes(s, {id("ep1")}) && s.packets.size() == 250;
        CHECK(all && r.stay.stats().run_open && r.stay.stats().open_stays == 1,
              "117 s without an ENDED: 11 segments of 10 s, all CONTINUES, run still open (%zu)", r.segs.size());
        checkShape(r.segs, "g");
        CHECK(r.segs.size() == 11 && r.segs.back().end_ns == ms(113000) && r.stay.stats().segment_packets == 176,
              "segments were sent as they were cut (last cut at 113 s), the open one holds only what came after");
        r.end("ep1", 118000);
        r.feedUntil(121000);
        CHECK(r.segs.size() == 12 && r.segs.back().end == End::RunEnd && r.segs.back().end_ns == ms(120040) &&
                  r.segs.back().index == 11,
              "the carried stay finally ends -> RUN_END at its end + POST (index %d)", r.segs.back().index);
    }

    void testRingLimits() {
        std::printf("[h] ring shorter than PRE / empty ring\n");
        {
            Rig r;
            r.t = ms(5000);           // 링의 첫 패킷이 5.0 s
            r.feedUntil(10000);
            CHECK(r.start("ep1", 6500), "ring starts after start - PRE (3.5 s): still covered");
            r.feedUntil(30000);
            r.end("ep1", 26000);
            CHECK(r.segs.size() >= 2 && r.segs[0].truncated && r.segs[0].start_ns == ms(5000) && !r.segs[1].truncated,
                  "first segment starts late (5.0 s) and is truncated; the next ones are not");
            checkShape(r.segs, "h");
        }
        {
            Rig r;
            CHECK(!r.start("ep1", 6500) && !r.stay.stats().run_open && r.stay.stats().stays_rejected == 1,
                  "empty ring: the stay is not covered, no run");
            r.feedUntil(20000);
            CHECK(!r.end("ep1", 15000) && r.segs.empty(), "its ENDED is not covered -> it requests its own clip");
        }
    }

    void testNoKeyframe() {
        std::printf("[l] no keyframe to cut at\n");
        Rig r;
        r.no_key_from = ms(12000);
        r.no_key_to = ms(50000);
        r.feedUntil(10000);
        CHECK(r.start("ep1", 6500), "stay covered");
        r.feedUntil(32960);
        CHECK(r.segs.empty() && r.stay.stats().segment_packets > 0, "below 3 x segment length the segment stays open");
        r.feedUntil(33000);   // 조각 시작 3.0 s + 30 s
        CHECK(r.segs.size() == 1 && r.stay.stats().run_open && r.stay.stats().open_stays == 1 &&
                  r.stay.stats().segment_packets == 0,
              "at 3 x segment length without a keyframe the segment is closed, the stay stays open (%zu segments)", r.segs.size());
        if (r.segs.size() == 1) {
            const auto& s = r.segs[0];
            CHECK(s.end == End::Interrupted && s.truncated && s.index == 0 && s.start_ns == ms(3000) && s.end_ns == ms(33000) &&
                      episodes(s, {id("ep1")}),
                  "it is INTERRUPTED + truncated, 3.0 s .. 33.0 s, lists the stay");
        }
        r.feedUntil(49960);
        CHECK(r.segs.size() == 1 && r.stay.stats().segment_packets == 0, "packets before the next keyframe are not recorded");
        r.feedUntil(62000);
        CHECK(r.segs.size() == 2 && r.stay.stats().runs == 2, "the next keyframe starts a new run (%zu segments, %llu runs)",
              r.segs.size(), static_cast<unsigned long long>(r.stay.stats().runs));
        if (r.segs.size() == 2) {
            const auto& s = r.segs[1];
            CHECK(s.run_id != r.segs[0].run_id && s.index == 0 && s.end == End::Continues && s.start_ns == ms(50000) &&
                      s.run_base_ns == ms(50000) && s.end_ns == ms(60000) && s.truncated && episodes(s, {id("ep1")}),
                  "new run id, index 0, base at that keyframe, truncated, still lists the stay");
        }
        CHECK(r.end("ep1", 61000), "its ENDED is covered");
        r.feedUntil(70000);
        CHECK(r.segs.size() == 3 && r.segs.back().end == End::RunEnd && r.segs.back().index == 1 && !r.stay.stats().run_open,
              "the new run ends normally (%zu segments)", r.segs.size());
    }

    void testEndedBeforeRun() {
        std::printf("[m] stay that ended before the run begins\n");
        Rig r;
        r.t = ms(20000);   // 링의 첫 패킷이 20.0 s
        r.feedUntil(25000);
        CHECK(r.start("ep1", 6500) && r.stay.stats().run_open, "late STARTED: a run opens at the ring start (20.0 s)");
        CHECK(!r.end("ep1", 18000), "end + POST (20.0 s) <= run start: not covered -> the ENDED requests its own clip");
        CHECK(r.stay.stats().ended_uncovered == 1 && r.stay.stats().ended_covered == 0 && r.stay.stats().open_stays == 0,
              "counted as uncovered");
        // 그 체류뿐이던 run: 조각 없이 버린다(덮지 않는다고 한 체류를 적은 RunEnd 조각이 나가면 안 된다)
        CHECK(r.segs.empty() && !r.stay.stats().run_open && r.stay.stats().segment_packets == 0,
              "the run is discarded at once without a segment (%zu segments)", r.segs.size());
        r.feedUntil(30000);
        CHECK(!r.stay.stats().run_open, "the run does not stay open");
        {
            const auto st = r.stay.stats();
            CHECK(r.segs.empty() && st.runs == 0 && st.segments == 0 && st.run_end == 0 && st.interrupted == 0,
                  "later packets send nothing; a discarded run is not counted (runs %llu, segments %llu, run_end %llu)",
                  static_cast<unsigned long long>(st.runs), static_cast<unsigned long long>(st.segments),
                  static_cast<unsigned long long>(st.run_end));
        }
        CHECK(r.start("ep2", 26500) && r.stay.stats().runs == 1 && r.stay.stats().run_open,
              "the next stay opens a run as usual");
        Rig q;
        q.t = ms(20000);
        q.feedUntil(25000);
        q.start("ep1", 6500);
        CHECK(q.end("ep1", 18040), "end + POST one frame into the run: covered");
        // 같은 run 이 다른 체류를 덮었으면 버리지 않는다: 그 체류의 끝 + POST 까지 RunEnd 로 나간다
        Rig k;
        k.t = ms(20000);
        k.feedUntil(25000);
        k.start("ep1", 6500);
        CHECK(k.start("ep2", 22000) && k.end("ep2", 23000), "a second stay joins the run and ends inside it: covered");
        CHECK(!k.end("ep1", 18000) && k.segs.empty() && k.stay.stats().run_open,
              "the first stay ended before the run: not covered, but the run is kept for the covered stay");
        k.feedUntil(26000);
        CHECK(k.segs.size() == 1 && !k.stay.stats().run_open && k.stay.stats().runs == 1 && k.stay.stats().run_end == 1,
              "that run still ends with its segment (%zu segments)", k.segs.size());
        if (k.segs.size() == 1) {
            const auto& s = k.segs[0];
            bool has2 = false;
            for (const auto& e : s.episode_ids) has2 = has2 || e == id("ep2");
            CHECK(s.end == End::RunEnd && s.index == 0 && s.start_ns == ms(20000) && s.end_ns == ms(25040) && has2,
                  "RUN_END 20.0 s .. 25.04 s, lists the covered stay");
            CHECK(episodes(s, {id("ep2")}), "and not the stay that was reported not covered (%zu ids)", s.episode_ids.size());
        }
        // 덮이지 않은 체류를 뺀 뒤 run 이 중단돼도 같다: Interrupted 조각에 그 체류가 없다
        for (const bool restart : {true, false}) {
            Rig x;
            x.t = ms(20000);
            x.feedUntil(25000);
            x.start("ep1", 6500);
            x.start("ep2", 22000);
            CHECK(!x.end("ep1", 18000) && x.segs.empty() && x.stay.stats().run_open, "ep1 not covered, the run goes on for ep2");
            if (restart) {
                x.rec.onInputRestart();
                x.stay.onInputRestart();
            } else {
                x.stay.flush();
            }
            CHECK(x.segs.size() == 1 && x.segs[0].end == End::Interrupted && episodes(x.segs[0], {id("ep2")}),
                  "%s: the INTERRUPTED segment lists the open stay only, not the one reported not covered (%zu segments)",
                  restart ? "input restart" : "flush", x.segs.size());
        }
        // 이미 보낸 조각은 그대로, 열린 조각에서만 뺀다. 그 체류뿐이던 run 은 episode_ids 가 빈 RunEnd 로 닫힌다
        // (Continues 가 나간 run 은 닫는 조각이 있어야 한다)
        {
            Rig x;
            x.t = ms(20000);
            x.feedUntil(25000);
            x.start("ep1", 6500);
            x.feedUntil(32000);
            CHECK(x.segs.size() == 1 && x.segs[0].end == End::Continues && episodes(x.segs[0], {id("ep1")}),
                  "setup: a CONTINUES segment [20,30) listing ep1 is already sent");
            CHECK(!x.end("ep1", 18000), "ep1 ended before the run: not covered");
            CHECK(x.segs.size() == 2 && episodes(x.segs[0], {id("ep1")}) && x.segs[1].end == End::RunEnd && x.segs[1].index == 1 &&
                      x.segs[1].episode_ids.empty() && !x.stay.stats().run_open,
                  "the sent segment keeps its list, the closing RUN_END lists no stay (%zu segments)", x.segs.size());
        }
    }

    void testLateEndedAfterKeyframeGap() {
        std::printf("[o] late ENDED after a run was closed without a keyframe\n");
        // 앞 run(3.0 s ~ 33.0 s)이 덮은 체류의 ENDED 가 새 run(50.0 s 부터)이 시작한 뒤에 온다
        Rig r;
        r.no_key_from = ms(12000);
        r.no_key_to = ms(50000);
        r.feedUntil(10000);
        r.start("ep1", 6500);
        r.feedUntil(62000);
        CHECK(r.segs.size() == 2 && r.segs[0].end == End::Interrupted && r.segs[1].run_base_ns == ms(50000) &&
                  r.stay.stats().runs == 2,
              "setup: INTERRUPTED at 33.0 s, the new run starts at 50.0 s (%zu segments)", r.segs.size());
        // 새 run 에 합류한 체류는 새 run 의 첫 패킷으로 잰다: 그 앞(패킷을 버린 구간)에서 끝났으면 덮이지 않았다
        CHECK(r.start("ep2", 40000) && !r.end("ep2", 45000) && r.stay.stats().ended_uncovered == 1,
              "a stay that joined the new run and ended before it began (47.0 s <= 50.0 s): not covered");
        CHECK(r.end("ep1", 40000),
              "the first run covered ep1: its late ENDED (end + POST 42.0 s <= new run start 50.0 s) is still covered");
        CHECK(r.stay.stats().ended_covered == 1 && r.stay.stats().ended_uncovered == 1 && r.stay.stats().open_stays == 0,
              "counted as covered, not as an own clip (covered %llu, own clip %llu)",
              static_cast<unsigned long long>(r.stay.stats().ended_covered),
              static_cast<unsigned long long>(r.stay.stats().ended_uncovered));
        CHECK(r.segs.size() == 3 && r.segs.back().end == End::RunEnd && r.segs.back().index == 1 && !r.stay.stats().run_open,
              "the new run closes with its RUN_END segment (%zu segments)", r.segs.size());
        CHECK(episodes(r.segs.back(), {id("ep1")}),
              "that segment does not list ep2, which joined it and was reported not covered (%zu ids)",
              r.segs.back().episode_ids.size());
        // 키프레임을 기다리는 동안: 앞 run 의 체류는 덮임, 그 사이 합류해 끝난 체류는 한 프레임도 없다
        Rig q;
        q.no_key_from = ms(12000);
        q.no_key_to = ms(50000);
        q.feedUntil(10000);
        q.start("ep1", 6500);
        q.feedUntil(40000);
        CHECK(q.segs.size() == 1 && q.stay.stats().run_open && q.stay.stats().runs == 1, "setup: waiting for a keyframe");
        CHECK(q.start("ep2", 35000) && !q.end("ep2", 36000), "joined while waiting and ended before any frame: not covered");
        CHECK(q.start("ep3", 38000) && q.start("ep4", 39000), "two more stays join while waiting");
        CHECK(q.end("ep1", 20000) && q.stay.stats().ended_covered == 1, "ENDED of the first run's stay while waiting: covered");
        q.feedUntil(62000);
        CHECK(q.segs.size() == 2 && q.segs[1].run_base_ns == ms(50000) && episodes(q.segs[1], {id("ep3"), id("ep4")}),
              "the new run starts at 50.0 s and lists the stays that are still open");
        CHECK(!q.end("ep4", 47000) && q.end("ep3", 49000),
              "stays that joined while waiting are measured from that keyframe: 49.0 s <= 50.0 s not covered, 51.0 s covered");
        CHECK(q.segs.size() == 3 && episodes(q.segs[1], {id("ep3"), id("ep4")}) && q.segs[2].end == End::RunEnd &&
                  episodes(q.segs[2], {id("ep3")}),
              "the sent segment [50,60) keeps ep4, the closing RUN_END lists ep3 only (%zu segments)", q.segs.size());
    }

    void testInterruptedWithoutFrame() {
        std::printf("[p] interrupted run: a stay with no frame in any segment is not covered\n");
        // 키프레임을 기다리는 run 에 합류한 체류: 한 프레임도 담기지 않은 채 run 이 중단된다(입력 재시작 / flush)
        for (const bool restart : {true, false}) {
            const char* how = restart ? "input restart" : "flush";
            Rig r;
            r.no_key_from = ms(12000);
            r.no_key_to = ms(50000);
            r.feedUntil(10000);
            r.start("ep1", 6500);
            r.feedUntil(40000);
            CHECK(r.segs.size() == 1 && r.stay.stats().run_open && r.stay.stats().segment_packets == 0 &&
                      r.start("ep2", 35000) && r.stay.stats().open_stays == 2,
                  "%s setup: INTERRUPTED at 33.0 s, a second stay joins while the run waits for a keyframe", how);
            if (restart) {
                r.rec.onInputRestart();
                r.stay.onInputRestart();
            } else {
                r.stay.flush();
            }
            CHECK(r.segs.size() == 1 && !r.stay.stats().run_open && r.stay.stats().open_stays == 0,
                  "%s while waiting: nothing to send, the run is gone (%zu segments)", how, r.segs.size());
            bool listed = false;
            for (const auto& s : r.segs)
                for (const auto& e : s.episode_ids) listed = listed || e == id("ep2");
            CHECK(!listed && !r.end("ep2", 36000) && r.stay.stats().ended_uncovered == 1 && r.stay.stats().ended_covered == 0,
                  "%s: the stay that joined while waiting is in no segment -> its late ENDED is not covered (own clip)", how);
            CHECK(r.end("ep1", 30000) && r.stay.stats().ended_covered == 1 && r.stay.stats().ended_uncovered == 1,
                  "%s: the stay the first run held is still covered", how);
            CHECK(!r.end("ep1", 30000) && r.segs.size() == 1, "%s: only once, and no segment comes of it", how);
        }
        // 늦은 STARTED 가 링의 시작에서 run 을 열었고 체류는 그보다 앞에서 끝났다 — ENDED 보다 중단이 먼저 온다
        {
            Rig r;
            r.t = ms(20000);
            r.feedUntil(25000);
            r.start("ep1", 6500);
            r.stay.flush();
            CHECK(r.segs.size() == 1 && r.segs[0].end == End::Interrupted && r.segs[0].start_ns == ms(20000),
                  "late STARTED: the run opened at the ring start (20.0 s) is interrupted before the ENDED");
            CHECK(!r.end("ep1", 18000) && r.stay.stats().ended_uncovered == 1 && r.stay.stats().ended_covered == 0,
                  "end + POST (20.0 s) <= run start: not covered although the run was interrupted");
            CHECK(!r.end("ep1", 22000) && r.stay.stats().ended_uncovered == 2, "and the stay is forgotten after that");
            Rig q;
            q.t = ms(20000);
            q.feedUntil(25000);
            q.start("ep1", 6500);
            q.rec.onInputRestart();
            q.stay.onInputRestart();
            CHECK(q.end("ep1", 18040) && q.stay.stats().ended_covered == 1 && q.stay.stats().ended_uncovered == 0,
                  "end + POST one frame into the interrupted run: covered");
        }
    }

    void testDiscardAfterKeyframeGap() {
        std::printf("[q] a restarted run with no span to cover is discarded\n");
        // 공통: ep1 을 덮던 run 이 33.0 s 에 키프레임 없이 닫히고(INTERRUPTED), 40.0 s 까지 키프레임을 기다린다
        const auto waiting = [](Rig& r, std::uint64_t until_ms) {
            r.no_key_from = ms(12000);
            r.no_key_to = ms(50000);
            r.feedUntil(10000);
            r.start("ep1", 6500);
            r.feedUntil(until_ms);
        };
        const auto u = [](std::uint64_t v) { return static_cast<unsigned long long>(v); };
        // 버린 뒤의 다음 체류(ep3, 60.0 s): 평소대로 새 run — 새 run id, index 0, 키프레임 시작. 버린 run 의 상태가 남지 않는다
        const auto resume = [&u](Rig& r, const char* tag) {
            const std::size_t n = r.segs.size();
            const auto runs = r.stay.stats().runs;
            r.feedUntil(62000);
            CHECK(r.segs.size() == n && !r.stay.stats().run_open, "%s: later packets send nothing", tag);
            CHECK(r.start("ep3", 60000) && r.stay.stats().runs == runs + 1 && r.stay.stats().run_open,
                  "%s: the next stay opens a run as usual", tag);
            r.feedUntil(64000);
            CHECK(r.end("ep3", 61000) && r.segs.size() == n + 1 && !r.stay.stats().run_open && r.stay.stats().runs == runs + 1,
                  "%s: that stay is covered and its run ends with one segment (%zu segments, runs %llu)", tag, r.segs.size(),
                  u(r.stay.stats().runs));
            if (r.segs.size() != n + 1 || r.segs.back().packets.empty()) return;
            const auto& s = r.segs.back();
            CHECK(s.index == 0 && s.run_id != r.segs[0].run_id && s.packets.front()->keyframe,
                  "%s: a new run id, index 0, starts with a keyframe (%s-s%d)", tag, s.run_id.c_str(), s.index);
            CHECK(s.end == End::RunEnd && s.start_ns == ms(57000) && s.run_base_ns == ms(57000) && s.end_ns == ms(63040) &&
                      !s.truncated && episodes(s, {id("ep3")}),
                  "%s: RUN_END 57.0 s .. 63.04 s on its own time base, not truncated, lists ep3 only", tag);
            // 앞 run 의 Interrupted 조각(3 × 조각 길이)은 길이 조건 밖이다 → 그 뒤의 조각만 잰다
            checkShape(std::vector<clip::RawSegment>(r.segs.begin() + 1, r.segs.end()), tag);
        };
        {
            // 새 run(50.0 s)이 담은 것: 앞 run 이 덮은 채 끝난 ep1(until_ns 22.0 s 가 남아 있다) + 새 run 보다 앞에서 끝난 ep2
            Rig r;
            waiting(r, 40000);
            CHECK(r.start("ep2", 38000) && r.end("ep1", 20000), "setup: ep2 joins while waiting, ep1 (first run) ends covered");
            r.feedUntil(55000);
            CHECK(r.segs.size() == 1 && r.stay.stats().run_open && r.stay.stats().runs == 2 && r.stay.stats().segment_packets > 0,
                  "setup: the new run starts at 50.0 s and holds ep2 only");
            CHECK(!r.end("ep2", 47000), "ep2 ended before the new run (49.0 s <= 50.0 s): not covered");
            const auto st = r.stay.stats();
            CHECK(r.segs.size() == 1 && !st.run_open && st.runs == 1 && st.segments == 1 && st.run_end == 0,
                  "the new run covers nothing -> discarded without a segment, not counted (%zu segments, runs %llu, run_end %llu)",
                  r.segs.size(), u(st.runs), u(st.run_end));
            resume(r, "q1");
        }
        {
            // 순서만 반대: ep2 가 먼저 덮이지 않은 채 끝나고, 마지막으로 앞 run 이 덮은 ep1 이 틈 안에서 끝난다
            Rig r;
            waiting(r, 40000);
            r.start("ep2", 38000);
            r.feedUntil(55000);
            CHECK(!r.end("ep2", 47000) && r.stay.stats().run_open, "ep2 not covered; the run goes on for ep1");
            CHECK(r.end("ep1", 40000), "ep1 ended in the gap (42.0 s <= 50.0 s): covered by the first run");
            const auto st = r.stay.stats();
            CHECK(r.segs.size() == 1 && !st.run_open && st.runs == 1 && st.run_end == 0 && st.ended_covered == 1 &&
                      st.ended_uncovered == 1,
                  "same result in the other order: the new run is discarded (%zu segments, runs %llu)", r.segs.size(), u(st.runs));
            resume(r, "q2");
        }
        {
            // 앞 run 체류의 POST 꼬리가 새 run 안까지 온다(until_ns 53.0 s > 50.0 s) → 버리지 않고 그 꼬리까지 RunEnd
            Rig r;
            waiting(r, 40000);
            r.start("ep2", 38000);
            r.feedUntil(55000);
            CHECK(r.end("ep1", 51000) && !r.end("ep2", 47000), "ep1 ends inside the new run (covered), ep2 before it (not covered)");
            const auto st = r.stay.stats();
            CHECK(r.segs.size() == 2 && !st.run_open && st.runs == 2 && st.run_end == 1,
                  "the new run covers ep1's end + POST -> kept (%zu segments, runs %llu)", r.segs.size(), u(st.runs));
            if (r.segs.size() == 2) {
                const auto& s = r.segs[1];
                bool has1 = false;
                for (const auto& e : s.episode_ids) has1 = has1 || e == id("ep1");
                CHECK(s.end == End::RunEnd && s.index == 0 && s.start_ns == ms(50000) && s.end_ns == ms(53040) && has1,
                      "RUN_END 50.0 s .. 53.04 s, lists the covered stay");
                CHECK(episodes(s, {id("ep1")}), "and not ep2, which was reported not covered (%zu ids)", s.episode_ids.size());
            }
        }
        {
            // 아직 키프레임을 기다리는 중: 담은 프레임이 없다 → 바로 버린다. 새 run id 는 세지 않았으므로 runs 는 그대로
            Rig r;
            waiting(r, 40000);
            CHECK(r.start("ep2", 38000) && r.end("ep1", 20000) && !r.end("ep2", 39000),
                  "while waiting: ep1 ends covered, ep2 (no frame yet) ends not covered");
            CHECK(!r.stay.stats().run_open && r.stay.stats().runs == 1 && r.segs.size() == 1,
                  "the waiting run is dropped at once, runs stays 1 (%llu)", u(r.stay.stats().runs));
            r.feedUntil(62000);
            CHECK(r.segs.size() == 1 && r.stay.stats().runs == 1 && !r.stay.stats().run_open,
                  "the keyframe at 50.0 s starts nothing");
            resume(r, "q4");
        }
        {
            // 기다리는 중, 순서만 반대: ep2 가 먼저 덮이지 않은 채 끝나고(run 은 ep1 때문에 남는다), 마지막으로 열려 있던
            // ep1 이 "덮임"으로 끝난다 → 같은 판정이 덮인 쪽 경로에서도 돈다: until_ns(22.0 s) <= 앞 run 을 닫은 시각(33.0 s)
            Rig r;
            waiting(r, 40000);
            CHECK(r.start("ep2", 38000) && !r.end("ep2", 39000) && r.stay.stats().run_open && r.stay.stats().open_stays == 1,
                  "while waiting: ep2 (no frame yet) ends not covered, the run keeps waiting for ep1");
            CHECK(r.end("ep1", 20000), "ep1 (first run) ends covered: the last open stay closes while the run still waits");
            const auto st = r.stay.stats();
            CHECK(!st.run_open && st.runs == 1 && r.segs.size() == 1 && st.run_end == 0 && st.ended_covered == 1 &&
                      st.ended_uncovered == 1,
                  "its end + POST (22.0 s) is behind the first run's close (33.0 s) -> the waiting run is dropped, runs stays 1 "
                  "(%llu)", u(st.runs));
            resume(r, "q5");
        }
        {
            // 같은 순서인데 ep1 의 꼬리(50.5 s)가 아직 앞에 있다 → 덮인 쪽 경로에서도 버리지 않고 기다린다
            Rig r;
            waiting(r, 49000);
            CHECK(r.start("ep2", 45000) && !r.end("ep2", 46000) && r.end("ep1", 48500) && r.stay.stats().run_open &&
                      r.stay.stats().runs == 1,
                  "while waiting, ep1 ends last with its tail (50.5 s) still ahead: the run keeps waiting");
            r.feedUntil(52000);
            const auto st = r.stay.stats();
            CHECK(r.segs.size() == 2 && !st.run_open && st.runs == 2 && st.run_end == 1,
                  "the keyframe inside the tail starts the run that records it (%zu segments, runs %llu)", r.segs.size(),
                  u(st.runs));
            if (r.segs.size() == 2)
                CHECK(r.segs[1].end == End::RunEnd && r.segs[1].index == 0 && r.segs[1].start_ns == ms(50000) &&
                          r.segs[1].end_ns == ms(50520) && episodes(r.segs[1], {id("ep1")}),
                      "RUN_END 50.0 s .. 50.52 s, lists ep1 only");
        }
        {
            // 기다리는 중, 꼬리가 정확히 다음 키프레임에서 끝난다(48.0 + POST = 50.0 s): 꼬리는 배타적이라 그 키프레임에 걸친
            // 체류가 없다 → 새 run 은 조각 없이 끝난다(episode_ids 가 빈 한 프레임짜리 RunEnd 가 나가면 안 된다)
            Rig r;
            waiting(r, 49000);
            CHECK(r.end("ep1", 48000) && r.stay.stats().run_open && r.stay.stats().runs == 1,
                  "while waiting, ep1 ends with its tail up to exactly the next keyframe (50.0 s): the run keeps waiting");
            r.feedUntil(50000);
            CHECK(r.segs.size() == 1 && !r.stay.stats().run_open && r.stay.stats().segment_packets == 0,
                  "the first keyframe exactly at the end of the tail starts nothing (%zu segments)", r.segs.size());
            r.feedUntil(52000);
            const auto st = r.stay.stats();
            bool empty_ids = false;
            for (const auto& s : r.segs) empty_ids = empty_ids || s.episode_ids.empty();
            CHECK(r.segs.size() == 1 && !empty_ids && st.runs == 1 && st.segments == 1 && st.run_end == 0 && st.ended_covered == 1,
                  "no one-frame RUN_END without episode ids, the run is not counted (%zu segments, runs %llu, run_end %llu)",
                  r.segs.size(), u(st.runs), u(st.run_end));
            resume(r, "q8");
            // 한 프레임 더 긴 꼬리(50.04 s): 그 키프레임이 꼬리 안이다 → 그 꼬리를 적은 run
            Rig k;
            waiting(k, 49000);
            k.end("ep1", 48040);
            k.feedUntil(52000);
            CHECK(k.segs.size() == 2 && k.stay.stats().runs == 2 && k.segs[1].end == End::RunEnd && k.segs[1].index == 0 &&
                      k.segs[1].start_ns == ms(50000) && k.segs[1].end_ns == ms(50080) && k.segs[1].packets.size() == 2 &&
                      episodes(k.segs[1], {id("ep1")}),
                  "a tail one frame past that keyframe is recorded: RUN_END 50.0 s .. 50.08 s, lists ep1 (%zu segments)",
                  k.segs.size());
        }
        {
            // 새 run 이 이미 Continues 조각을 내보냈으면 버리지 않는다: 덮을 구간이 없어도(until_ns 22.0 s, ep2 는 새 run 보다
            // 앞에서 끝남) 닫는 조각이 있어야 한다 → 열린 조각의 첫 GOP 를 RunEnd 로
            Rig r;
            waiting(r, 40000);
            CHECK(r.start("ep2", 38000) && r.end("ep1", 20000), "setup: ep2 joins while waiting, ep1 (first run) ends covered");
            r.feedUntil(62000);
            CHECK(r.segs.size() == 2 && r.segs[1].end == End::Continues && r.segs[1].index == 0 &&
                      r.segs[1].start_ns == ms(50000) && r.segs[1].end_ns == ms(60000) && r.stay.stats().runs == 2,
                  "setup: the new run already sent a CONTINUES segment [50,60)");
            CHECK(!r.end("ep2", 47000), "ep2 ended before the new run (49.0 s <= 50.0 s): not covered");
            const auto st = r.stay.stats();
            CHECK(r.segs.size() == 3 && !st.run_open && st.runs == 2 && st.run_end == 1 && st.segments == 3,
                  "the run is not discarded: it needs a closing segment (%zu segments, runs %llu, run_end %llu)", r.segs.size(),
                  u(st.runs), u(st.run_end));
            if (r.segs.size() == 3) {
                const auto& s = r.segs[2];
                CHECK(s.end == End::RunEnd && s.index == 1 && s.run_id == r.segs[1].run_id && s.start_ns == ms(60000) &&
                          s.end_ns == ms(61000) && s.packets.size() == 25,
                      "RUN_END index 1 of the same run, first GOP only [60,61) (%zu packets)", s.packets.size());
                // 열린 조각에 적힌 것은 덮이지 않은 ep2 뿐이었다 → 닫는 조각의 episode_ids 는 비어 있다. 이미 나간
                // [50,60) 은 ep2 를 적은 그대로다(보류 없이 보내므로 되돌리지 않는다)
                CHECK(episodes(r.segs[1], {id("ep2")}) && s.episode_ids.empty(),
                      "the sent CONTINUES segment keeps ep2, the closing RUN_END lists no stay (%zu ids)", s.episode_ids.size());
                checkShape(std::vector<clip::RawSegment>(r.segs.begin() + 1, r.segs.end()), "q7");
            }
        }
        {
            // 기다리는 중인데 앞 run 체류의 꼬리(50.5 s)가 아직 앞에 있다 → 기다린다. 꼬리 안에 키프레임(50.0 s)이 오면
            // 그 꼬리만 적은 run 이 된다(덮이지 않은 ep2 는 적히지 않는다)
            Rig r;
            waiting(r, 49000);
            CHECK(r.start("ep2", 45000) && r.end("ep1", 48500) && !r.end("ep2", 46000) && r.stay.stats().run_open,
                  "while waiting with ep1's tail (50.5 s) still ahead: the run keeps waiting");
            r.feedUntil(52000);
            const auto st = r.stay.stats();
            CHECK(r.segs.size() == 2 && !st.run_open && st.runs == 2 && st.run_end == 1,
                  "a keyframe inside the tail: the new run records the tail and ends (%zu segments, runs %llu)", r.segs.size(),
                  u(st.runs));
            if (r.segs.size() == 2)
                CHECK(r.segs[1].end == End::RunEnd && r.segs[1].start_ns == ms(50000) && r.segs[1].end_ns == ms(50520) &&
                          episodes(r.segs[1], {id("ep1")}),
                      "RUN_END 50.0 s .. 50.52 s, lists ep1 only");
        }
    }

    void testLostEndedEviction() {
        std::printf("[n] capped stays whose ENDED was lost do not block new stays\n");
        clip::StayRecorder::Params sp;
        sp.max_stay_ns = 5 * kSec;
        sp.max_stays = 3;
        Rig r(sp);
        r.feedUntil(10000);
        CHECK(r.start("ep1", 6500) && r.start("ep2", 7000) && r.start("ep3", 7500), "three stays fill the tracking limit");
        r.feedUntil(20000);   // 셋 다 상한(5 s)을 넘음, ENDED 는 오지 않는다
        CHECK(r.stay.stats().stays_capped == 3 && !r.stay.stats().run_open, "all three capped, the run ended");
        CHECK(r.start("ep4", 18000) && r.stay.stats().stays_evicted == 1 && r.stay.stats().stays_rejected == 0 &&
                  r.stay.stats().run_open,
              "a new stay is still accepted: the oldest capped one is forgotten");
        const auto before = r.stay.stats().ended_uncovered;
        CHECK(!r.end("ep1", 19000) && r.stay.stats().ended_uncovered == before + 1,
              "a late ENDED of the forgotten stay is an unknown stay -> its own clip");
        CHECK(!r.end("ep2", 19000), "a capped stay still tracked: ENDED not covered either");
        r.feedUntil(21000);
        CHECK(r.end("ep4", 20500), "the new stay is covered");
        // 열린(상한 전) 체류만으로 찼으면 내보내지 않는다
        clip::StayRecorder::Params sq;
        sq.max_stays = 2;
        Rig q(sq);
        q.feedUntil(10000);
        CHECK(q.start("ep1", 6500) && q.start("ep2", 7000) && !q.start("ep3", 7500) && q.stay.stats().stays_evicted == 0 &&
                  q.stay.stats().stays_rejected == 1,
              "open stays are never evicted: the new one is refused");
    }

    void testNewRunAfterEnd() {
        std::printf("[i] a stay after the run ended starts a new run\n");
        Rig r;
        r.feedUntil(10000);
        r.start("ep1", 6500);
        r.feedUntil(20000);
        r.end("ep1", 13000);          // 끝 15 s → 바로 닫힘
        CHECK(r.segs.size() == 2 && r.segs[1].end == End::RunEnd && r.segs[1].end_ns == ms(15040), "first run [3, 15.04)");
        CHECK(r.start("ep2", 16500), "next stay is covered");
        r.feedUntil(30000);
        r.end("ep2", 26000);
        CHECK(r.segs.size() == 4, "second run: two segments (%zu in total)", r.segs.size());
        if (r.segs.size() != 4) return;
        checkShape(r.segs, "i");
        CHECK(r.segs[2].run_id == std::string(kInstance) + "-r2" && r.segs[2].index == 0 && episodes(r.segs[2], {id("ep2")}),
              "new run id, index from 0, lists its own stay only");
        CHECK(r.segs[2].start_ns == ms(13000) && r.segs[2].start_ns < r.segs[1].end_ns,
              "the new run reaches back to its stay's start - PRE (13.0 s) -> it overlaps the end of the previous run");
        // 시각 기준은 run 마다 자기 STARTED 스탬프
        CHECK(r.segs[2].start_wall_ms == kWall0 + 13000, "second run's wall times follow its own opening stamp");
    }

    void testDuplicatesAndLimits() {
        std::printf("[j] duplicates, late STARTED, stay limit\n");
        {
            Rig r;
            r.feedUntil(10000);
            r.start("ep1", 6500);
            const auto before = r.stay.stats().segment_packets;
            r.stay.onPacket(r.make(ms(10000)));   // 링에서 이미 받은 패킷이 onPacket 으로 다시 옴(run 을 여는 순간의 경합)
            r.stay.onPacket(r.make(ms(9960)));
            CHECK(r.stay.stats().segment_packets == before, "a packet already taken from the ring is not added twice");
            CHECK(r.start("ep1", 6500) && r.stay.stats().runs == 1 && r.stay.stats().open_stays == 1 &&
                      r.stay.stats().stays_covered == 1,
                  "the same STARTED again changes nothing");
        }
        {
            Rig r;
            r.feedUntil(26000);
            r.start("ep1", 6500);     // 판정·수용이 늦음: 링에 3.0–26.0 s 가 쌓여 있다
            CHECK(r.segs.size() == 2 && r.segs[0].start_ns == ms(3000) && r.segs[1].end_ns == ms(23000),
                  "STARTED accepted late: the backlog in the ring is cut into segments at once (%zu)", r.segs.size());
            checkShape(r.segs, "j");
        }
        {
            clip::StayRecorder::Params p;
            p.max_stays = 2;
            Rig r(p);
            r.feedUntil(10000);
            CHECK(r.start("ep1", 6500) && r.start("ep2", 7000) && !r.start("ep3", 7500) && r.stay.stats().stays_rejected == 1,
                  "more stays than the tracking limit: the extra one is not covered");
            CHECK(!r.end("ep3", 9000) && r.end("ep2", 9000), "its ENDED keeps its own clip, the others are covered");
            clip::StayRecorder::StayStart s;
            s.instance_id = kInstance;
            CHECK(!r.stay.onStayStarted(s), "a STARTED without an episode id is not covered");
        }
    }

    void testContractDetails() {
        std::printf("[k] contract details: POST tail, mid-segment close, 16 ids, exclusive end\n");
        {
            Rig r;
            r.feedUntil(10000);
            r.start("epA", 6500);
            r.feedUntil(14000);
            r.start("epB", 10500);
            r.feedUntil(22600);
            CHECK(r.end("epA", 22000), "epA ends at 22.0 s (accepted at 22.6 s, inside segment [13,23)); its POST tail runs to 24.0 s");
            r.feedUntil(40000);
            r.end("epB", 36000);
            r.feedUntil(39000);
            CHECK(r.segs.size() == 4, "one run, four segments (%zu)", r.segs.size());
            if (r.segs.size() == 4) {
                checkShape(r.segs, "k1");
                CHECK(episodes(r.segs[1], {id("epA"), id("epB")}), "segment [13,23): the stay that closed in the middle of it is listed");
                CHECK(episodes(r.segs[2], {id("epB"), id("epA")}),
                      "segment [23,33): epA is listed too, its POST tail (to 24.0 s) lies in it");
                CHECK(episodes(r.segs[3], {id("epB")}) && r.segs[3].end == End::RunEnd && r.segs[3].end_ns == ms(38040),
                      "segment [33,38.04): the tail is over, epB only; RUN_END after covering its end + POST (38.0 s)");
            }
        }
        {
            // 꼬리가 조각 경계에서 끝나면(끝 + POST == 다음 조각 시작) 다음 조각에는 적지 않는다([start, end) 밖)
            Rig r;
            r.feedUntil(10000);
            r.start("epA", 6500);
            r.start("epB", 7000);
            r.feedUntil(22000);
            r.end("epA", 21000);    // 꼬리 23.0 s = 다음 조각의 시작
            r.feedUntil(34000);
            CHECK(r.segs.size() == 3 && episodes(r.segs[1], {id("epA"), id("epB")}) && episodes(r.segs[2], {id("epB")}),
                  "a tail that ends exactly at the boundary is not carried into the next segment");
        }
        {
            Rig r;
            r.feedUntil(10000);
            bool ok = true;
            for (int i = 0; i < 16; ++i) ok = ok && r.start("e" + std::to_string(i), 6500);
            CHECK(ok && r.stay.stats().open_stays == 16, "16 stays open at once are all covered");
            CHECK(!r.start("e16", 6500) && r.stay.stats().stays_rejected == 1 && r.stay.stats().open_stays == 16,
                  "the 17th is not covered (a segment lists at most 16)");
            CHECK(!r.end("e16", 9000), "so its ENDED keeps its own clip");
            // 한 조각 안에서 2 개가 끝나고 2 개가 새로 합류 → 그 조각에 걸친 체류는 18 개
            r.end("e0", 9000);
            r.end("e1", 9000);
            CHECK(r.start("n0", 9000) && r.start("n1", 9000), "two stays end, two new ones join the same segment");
            r.feedUntil(24000);
            CHECK(r.segs.size() == 2 && r.segs[0].episode_ids.size() == 16 && r.stay.stats().episode_ids_dropped == 2,
                  "18 stays touched segment 0 -> the first 16 are listed, 2 counted as dropped (%zu listed)",
                  r.segs.empty() ? 0 : r.segs[0].episode_ids.size());
            if (r.segs.size() == 2) {
                CHECK(r.segs[0].episode_ids.front() == id("e0") && r.segs[0].episode_ids.back() == id("e15"),
                      "the ones listed first (open when the segment began) are kept");
                CHECK(r.segs[1].episode_ids.size() == 16 && r.segs[1].episode_ids.back() == id("n1") &&
                          r.stay.stats().episode_ids_dropped == 2,
                      "the next segment lists the 16 stays still open, the late joiners included");
                checkShape(r.segs, "k3");
            }
        }
        {
            // duration 을 모르는 패킷(0): 마지막 조각의 배타적 끝 = 마지막 프레임 + 1 프레임(잘려 나간 다음 패킷의 시각 / 직전 간격)
            Rig r;
            r.dur = 0;
            r.feedUntil(10000);
            r.start("ep1", 6500);
            r.feedUntil(20000);
            r.end("ep1", 17000);
            CHECK(r.segs.size() == 2 && r.segs[1].packets.back()->pts_steady_ns == ms(19000) && r.segs[1].end_ns == ms(19040),
                  "RUN_END without packet durations: end = the next frame's time (19.04 s)");
            Rig q;
            q.dur = 0;
            q.feedUntil(10000);
            q.start("ep1", 6500);
            q.feedUntil(18000);
            q.stay.flush();
            CHECK(q.segs.size() == 2 && q.segs[1].end_ns == ms(18040), "INTERRUPTED without durations: last frame + the previous interval");
            Rig o;
            o.dur = 0;
            o.t = ms(5000);
            o.feedUntil(5000);        // 링에 키프레임 하나뿐
            o.start("ep1", 6500);
            o.stay.flush();
            CHECK(o.segs.size() == 1 && o.segs[0].packets.size() == 1 && o.segs[0].end_ns > o.segs[0].start_ns &&
                      o.segs[0].end_wall_ms > o.segs[0].start_wall_ms,
                  "a one-frame segment still has end > start (the server rejects end <= start)");
        }
    }
}

int main() {
    spdlog::set_level(spdlog::level::warn);
    testSingleStayLateEnded();
    testEndInsideOpenSegment();
    testEndInFuture();
    testSecondStayMidRun();
    testCap();
    testInterrupt();
    testNoEndedKeepsRunOpen();
    testRingLimits();
    testNoKeyframe();
    testEndedBeforeRun();
    testLateEndedAfterKeyframeGap();
    testInterruptedWithoutFrame();
    testDiscardAfterKeyframeGap();
    testLostEndedEviction();
    testNewRunAfterEnd();
    testDuplicatesAndLimits();
    testContractDetails();
    std::printf("\nclip_stay_check: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
