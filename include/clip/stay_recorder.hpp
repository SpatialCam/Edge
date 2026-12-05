#pragma once

#include "clip/clip_ring.hpp"
#include "clip/i_clip_sender.hpp"

#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace edge::clip {

    // 완성된 조각 — 아직 mux 전(패킷 목록). mux/저장은 받는 쪽(조각 워커)에서.
    struct RawSegment {
        std::string run_id;                 // "<camera>-<process_start_ms>-r<seq>" → ClipHeader.recording_run_id
        int index = 0;                      // run 안 순번, 0 부터
        SegmentEnd end = SegmentEnd::Continues;
        // run 첫 조각이 요청한 시작(첫 체류 시작 − PRE)보다 늦게 시작함(링 부족), 또는 Interrupted 로 잘림
        bool truncated = false;
        std::vector<PacketPtr> packets;     // 첫 패킷은 키프레임, PTS 오름차순
        std::uint64_t run_base_ns = 0;      // run 첫 패킷의 PTS — mux 의 시간축 기준(조각끼리 이어지게)
        std::uint64_t start_ns = 0;         // 첫 패킷 PTS (steady)
        // 배타적 끝(steady). Continues = 다음 조각 첫 키프레임의 PTS(그래서 end(k) == start(k+1) 이 정확하다),
        // 마지막 조각 = 마지막 프레임의 PTS + 1 프레임 길이(duration 을 모르면 직전 프레임 간격). 항상 start_ns 보다 크다.
        std::uint64_t end_ns = 0;
        std::int64_t start_wall_ms = 0;     // run 을 연 STARTED 의 스탬프 기준 환산 — run 안에서 서로 정확
        std::int64_t end_wall_ms = 0;
        // 이 조각 구간 동안 한 순간이라도 열려 있던(상한 전) 체류. 최대 kMaxSegmentEpisodes 개. 규칙은 StayRecorder 주석.
        std::vector<std::string> episode_ids;

        std::string eventId() const { return run_id + "-s" + std::to_string(index); }
        std::size_t bytes() const {
            std::size_t n = 0;
            for (const auto& p : packets) n += p->data.size();
            return n;
        }
    };

    // 조각 하나에 적는 체류 수 상한(proto: 엣지는 최대 16 개까지 적는다 — 서버는 초과분을 버린다).
    constexpr std::size_t kMaxSegmentEpisodes = 16;

    /**
     * 체류 전체 영상: 카메라 연속 녹화(run)와 조각(segment). proto ClipHeader 14–18 의 엣지 쪽 규칙이 여기 있다.
     *
     * run = 끊김 없는 녹화 한 번. 상한에 걸리지 않은 열린 Loitering 체류가 하나라도 있는 동안 이어진다.
     *   시작: 열린 run 이 없을 때 STARTED 가 수용되면, 링에서 (체류 시작 − PRE) 이하 마지막 키프레임부터.
     *   끝:   마지막 열린 체류의 ENDED 가 수용되면 max(각 체류의 마지막 반경 내 시각 + POST) 에서. 그 시각까지의 패킷이
     *         아직 안 왔으면 올 때까지 기다린다(그 사이 새 체류가 오면 run 이 이어진다).
     *   run 이 끝난 뒤의 체류는 새 run(index 0 부터). run 끼리는 이어지지 않는다 — 새 run 은 자기 체류의 시작 − PRE 까지
     *   링에서 거슬러 올라가므로 앞 run 의 끝과 몇 초 겹칠 수 있다(체류의 앞부분이 자기 run 안에 있게).
     * 조각: 조각 시작에서 segment_ns 가 지난 뒤의 첫 키프레임에서 자르고, 그 키프레임이 다음 조각의 첫 패킷이다
     *   → end(k) == start(k+1), 겹침·틈 0. 보류 없음: 자르는 즉시 Sink 로 넘긴다(체류가 끝나길 기다리지 않는다).
     *   조각 길이 = segment_ns ~ segment_ns + GOP. end 는 배타적(다음 조각 첫 키프레임 시각).
     * episode_ids(proto: 조각 구간 [start, end) 동안 한 순간이라도 열려 있던 체류, 체류는 ENDED 시각 + POST 까지 열린 것):
     *   조각을 녹화하기 시작할 때 열려 있던 체류 + 그 조각 도중 STARTED 가 수용된 체류 + POST 꼬리(끝 + POST)가 그 조각에
     *   걸친 끝난 체류. 조각 도중 닫힌 체류도 그 조각에 남는다.
     *   모자란 쪽(알려진 한계): run 도중 시작된 체류는 STARTED 가 체류 시작보다 늦게 판정되므로, 그 앞부분이 담긴 이미 보낸
     *     조각에는 적히지 않는다(서버가 시각으로 연결한다).
     *   넘치는 쪽: ENDED 는 체류 끝보다 늦게 수용된다(떠남 확정·F2 보류·소멸 판정). 그 사이에 녹화한 조각은 이미 그 체류를
     *     적고 나갔거나 적은 채 열려 있다 — 보류 없이 보내므로 되돌리지 않는다. 서버는 연결의 끝을
     *     min(ENDED + POST, 그 체류가 적힌 마지막 조각의 끝)으로 잡으므로 넘친 표기는 연결을 늘리지 않는다.
     *   덮이지 않은 체류: onStayEnded 가 "run 보다 앞에서 끝났다"(아래)며 false 를 돌려준 체류는 그때 열려 있는 조각의
     *     목록에서 뺀다 — 그 ENDED 는 자기 클립을 받으므로 조각에 적어 둘 이유가 없다. 이미 보낸 조각은 되돌리지 않는다
     *     (보류 없이 보내므로 — 위 "넘치는 쪽"과 같다). 그 체류만 적혀 있던 조각은 episode_ids 가 빈 채로 나갈 수 있다:
     *     Continues 조각이 이미 나간 run 은 닫는 조각이 있어야 하기 때문이다(조각을 내지 않은 run 은 조각 없이 버린다).
     *     capped 체류는 빼지 않는다: 상한을 넘긴 그 조각에는 상한 전까지의 장면이 실제로 있고, 그 뒤 조각에는 처음부터
     *     적히지 않는다.
     *   상한 kMaxSegmentEpisodes(16): 상한 전 열린 체류가 이미 16 개면 새 체류는 덮지 않는다(onStayStarted false → 그 체류의
     *     ENDED 는 원래의 클립). 그래도 한 조각 안에서 끝남·합류가 겹쳐 16 을 넘으면 먼저 적힌 16 개만 남기고 warn 한다.
     * 마지막 조각: RunEnd 는 끝 시각 뒤 패킷을 잘라낸다. 끝 시각이 이미 보낸 조각 안이면(ENDED 는 떠남 확정·F2 보류만큼
     *   늦게 온다) 열려 있던 조각의 첫 GOP 만 RunEnd 로 보낸다 — 앞 조각이 Continues 로 나갔으므로 다음 index 가 있어야 한다.
     * 체류당 상한(max_stay_ns, 체류 시작부터): 넘은 체류는 "capped" — episode_ids 와 열린 수에서 빠진다. capped 만 남으면
     *   run 이 그 시각에서 끝난다. capped 체류의 ENDED 는 onStayEnded 가 false 를 돌려준다(호출자가 원래의 ENDED 클립을 요청).
     *   열린 run 이 없을 때 온 STARTED 가 이미 상한을 넘었으면(링의 첫 패킷이 상한 시각 뒤) run 을 열지 않고 거절한다.
     * 키프레임 없음: 열린 조각이 3 × segment_ns 가 되도록 자를 키프레임이 없으면 그 조각을 Interrupted + truncated 로 닫고
     *   run 을 끝낸다. 체류는 열린 채로 남고, 다음 키프레임에서 새 run(index 0)이 시작한다(그 사이 패킷은 버린다).
     * run 보다 앞에서 끝난 체류(끝 + POST <= run 첫 패킷): 그 run 에 한 프레임도 없다 → onStayEnded 는 false.
     *   run = 그 체류를 처음 담은 run. 키프레임 없이 닫힌 뒤의 새 run 은 더 늦게 시작하지만, 앞 run 이 덮은 체류의 늦은
     *   ENDED 는 여전히 true 다. 새 run 에 합류한 체류는 새 run 의 첫 패킷으로 잰다(기다리는 중 합류 → 그 키프레임).
     *   덮을 구간이 없는 run(조각을 아직 내보내지 않았고, 끝난 체류의 끝 + POST·capped 시각이 모두 run 첫 패킷 이전)은
     *   마지막 체류가 닫힐 때 조각 없이 버린다 — runs 에도 세지 않는다. 키프레임 없이 닫힌 뒤의 새 run 도 같다: 앞 run 이
     *   끝까지 덮은 체류와 새 run 보다 앞에서 끝난 체류만 있었으면 버리고, 앞 run 체류의 POST 꼬리가 새 run 안까지 오면
     *   그 꼬리까지 RunEnd 로 낸다. 꼬리는 배타적이다: 새 run 의 첫 키프레임이 정확히 꼬리 끝(끝 + POST)에 오면 덮을
     *   것이 없으므로 조각 없이 끝낸다(episode_ids 가 빈 한 프레임짜리 RunEnd 를 내지 않는다).
     *   이미 Continues 조각이 나간 run 은 닫는 조각이 있어야 하므로 평소대로 RunEnd 로 끝낸다.
     * 중단(flush·입력 재시작·끝을 기다리다 stall): 열린 조각을 Interrupted + truncated 로 닫는다. 그때 열려 있던 체류의
     *   ENDED 는 여전히 "조각으로 덮임"(true)이다 — 끊기기 전까지는 조각에 있다. 단 조각에 한 프레임도 없는 체류는
     *   여기서도 덮이지 않은 것이다(false): 키프레임을 기다리는 run 에 합류한 채 중단된 체류, 끝 + POST 가 그 체류를
     *   처음 담은 run 의 첫 패킷보다 앞인 체류(위 "run 보다 앞에서 끝난 체류"와 같은 기준).
     *
     * 시각: run 을 연 STARTED 의 스탬프(steady ↔ wall 한 쌍)를 기준으로 steady 간격만 옮긴다(RawClip::toWallMs 와 같은 식).
     *
     * 스레드: onPacket = GStreamer streaming thread, onStayStarted/onStayEnded = 전송 워커, tick/flush/onInputRestart = 메인.
     * 내부 mutex 하나로 직렬화하고 Sink 는 락 안에서 부른다(조각 순서 보존) — Sink 는 큐에 넣고 바로 반환할 것,
     * 이 객체를 다시 부르지 말 것. RingFrom 도 락 안에서 불린다(ClipRecorder::ringFrom — 자기 락만 잡고 돌아온다).
     */
    class StayRecorder {
    public:
        struct Params {
            std::uint64_t pre_ns = 3'000'000'000ULL;        // 체류 시작 앞 (CLIP_PRE_LOITER_SEC)
            std::uint64_t post_ns = 2'000'000'000ULL;       // 체류 끝(마지막 반경 내 시각) 뒤 (CLIP_POST_SEC)
            std::uint64_t segment_ns = 10'000'000'000ULL;   // CLIP_STAY_SEGMENT_SEC
            std::uint64_t max_stay_ns = 7200'000'000'000ULL;   // CLIP_STAY_MAX_SEC
            // 끝 시각을 지나고도 이 시간 동안 패킷이 안 오면(입력 끊김/EOS) 있는 만큼 마감(tick).
            std::uint64_t stall_timeout_ns = 3'000'000'000ULL;
            // 상한 전 열린 체류의 상한 = 조각 하나에 적을 수 있는 수(넘으면 그 체류는 덮지 않음 → 원래의 ENDED 클립)
            std::size_t max_open_stays = kMaxSegmentEpisodes;
            // ENDED 를 기다리는 체류(capped 포함) 추적 상한. 차면 가장 오래된 capped 체류를 내보내고, 그것도 없으면 덮지 않음
            std::size_t max_stays = 64;
        };
        // target 이하 마지막 키프레임부터 링 끝까지 (ClipRing::from 과 같은 계약).
        using RingFrom = std::function<ClipRing::Slice(std::uint64_t target_ns)>;
        using Sink = std::function<void(RawSegment&&)>;

        StayRecorder(Params p, RingFrom ring_from, Sink sink);

        struct StayStart {
            std::string episode_id;        // LoiteringData.episode_id (서버로 나가는 값 그대로)
            std::string instance_id;       // "<camera>-<process_start_ms>" — run id 의 접두어(EventStamp.instance_id)
            std::uint64_t start_ns = 0;    // 체류 시작(steady, LoiteringData.episode_start_ns)
            // STARTED 이벤트의 스탬프 한 쌍(steady ↔ wall). run 을 열면 이것이 그 run 의 시각 기준이 된다.
            std::uint64_t stamp_ts_ns = 0;
            std::int64_t stamp_wall_ms = 0;
        };
        // Loitering STARTED 수용. true = 이 체류는 조각으로 덮인다. false = 덮지 못함(링 비어 있음·체류 상한 초과·
        // run 을 열기 전에 이미 체류당 상한을 넘음) → 그 체류의 onStayEnded 도 false.
        bool onStayStarted(const StayStart& s);
        // Loitering ENDED 수용. end_ns = 마지막 반경 내 시각(Event.timestamp_ns).
        // true = 조각으로 덮였다 → 호출자는 ENDED 클립을 요청하지 않는다. false = 모르는 체류·capped·조각에 한 프레임도
        // 없는 체류(run 보다 앞에서 끝남, 중단된 run 포함) → 원래대로 요청. run 보다 앞에서 끝난 체류는 열린 조각의
        // episode_ids 에서도 뺀다(이미 보낸 조각은 그대로).
        bool onStayEnded(const std::string& episode_id, std::uint64_t end_ns);

        void onPacket(const PacketPtr& pkt);
        void tick(std::uint64_t now_steady_ns);
        // 종료 시: 열린 조각을 닫는다(끝까지 받았으면 RunEnd, 아니면 Interrupted + truncated).
        void flush();
        // 입력 재시작 직전: 위와 같다. 새 파이프라인의 패킷은 새 run 에만 들어간다.
        void onInputRestart();

        struct Stats {
            // runs = 조각을 냈거나 열려 있는 run(조각 없이 버린 run 은 세지 않는다)
            std::uint64_t runs = 0, segments = 0, run_end = 0, interrupted = 0;
            std::uint64_t stays_covered = 0;   // onStayStarted 가 true
            std::uint64_t stays_capped = 0, stays_rejected = 0;   // rejected = 링 비어 있음·상한·이미 체류당 상한을 넘은 늦은 STARTED
            std::uint64_t stays_evicted = 0;   // 추적 상한이 차서 내보낸 capped 체류(ENDED 를 잃은 것)
            std::uint64_t ended_covered = 0, ended_uncovered = 0;
            std::uint64_t episode_ids_dropped = 0;   // 조각 하나에 16 개를 넘어 적지 못한 체류(누계)
            std::size_t open_stays = 0;        // 상한에 걸리지 않은 열린 체류
            bool run_open = false;
            std::size_t segment_packets = 0;   // 열린 조각에 쌓인 패킷
        };
        Stats stats() const;

    private:
        struct Stay {
            std::string id;
            std::uint64_t start_ns = 0;
            bool capped = false;
            // 이 체류를 처음 담은 run 의 첫 패킷 PTS — "run 보다 앞에서 끝났나"의 기준. 키프레임 없이 닫힌 뒤의 새 run 으로
            // 넘어가도 바뀌지 않는다(run 의 base_ns 만 옮겨진다). 키프레임을 기다리는 중에 합류했으면 그 키프레임의 PTS.
            std::uint64_t run_from_ns = 0;
        };
        struct Run {
            std::string id;
            std::string instance_id;          // run id 의 접두어 — 키프레임 없이 닫힌 뒤 새 run id 를 만들 때
            bool restart = false;             // 키프레임 없이 닫힘 → 다음 키프레임에서 새 run(base_ns 를 다시 잡는다)
            std::uint64_t base_ns = 0;        // 첫 패킷 PTS
            std::uint64_t stamp_ts_ns = 0;    // 시각 기준 (run 을 연 STARTED)
            std::int64_t stamp_wall_ms = 0;
            int next_index = 0;
            std::vector<PacketPtr> seg;       // 열린 조각
            std::vector<std::string> seg_episodes;
            // 끝난 체류의 POST 꼬리(id, 끝 + POST). 꼬리가 다음 조각에 걸치면 그 조각에도 적는다.
            std::vector<std::pair<std::string, std::uint64_t>> tails;
            bool seg_truncated = false;       // 첫 조각만: 링이 요청한 시작에 못 미침
            std::uint64_t last_pts = 0;
            bool closing = false;             // 열린 체류 없음 → until_ns 까지 받고 끝낸다
            std::uint64_t until_ns = 0;       // max(끝난 체류의 끝 + POST, capped 시각)
        };

        std::int64_t toWallMs(const Run& r, std::uint64_t steady_ns) const;
        std::size_t openCount() const;
        void append(const PacketPtr& pkt);                 // 락 안. run_ 이 있을 때만
        void emit(SegmentEnd end, std::uint64_t end_ns, bool truncated);   // 열린 조각을 내보내고 비운다
        std::uint64_t lastFrameEnd(std::size_t keep) const;   // 열린 조각의 앞 keep 개만 남길 때의 배타적 끝
        void finishRun();                                  // until_ns 에서 잘라 RunEnd, run 종료
        void lastStayClosed();                             // 열린 체류가 없어짐: until_ns 까지 받고 끝내거나, 덮을 구간이 없으면 버림
        void interruptRun(const char* why);                // 끝까지 받았으면 RunEnd, 아니면 Interrupted
        bool coveredToEnd() const;                         // closing 이고 패킷이 until_ns 까지 있다

        Params p_;
        RingFrom ring_from_;
        Sink sink_;
        mutable std::mutex m_;
        std::optional<Run> run_;
        std::vector<Stay> stays_;                // ENDED 를 아직 못 받은 체류 (capped 포함)
        // run 이 중단될 때 열려 있던 체류 (id, 그 체류의 run_from_ns) — ENDED 는 여전히 "덮임"(끝 + POST 가 run_from_ns
        // 보다 뒤일 때). 한 프레임도 담기지 않은 체류는 넣지 않는다.
        std::deque<std::pair<std::string, std::uint64_t>> interrupted_;
        std::uint64_t next_run_seq_ = 1;
        Stats st_;
    };

}
