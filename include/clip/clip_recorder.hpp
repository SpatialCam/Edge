#pragma once

#include "clip/clip_ring.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace edge::clip {

    // 클립 요청 1건 = 이벤트 1건 (결정 ②-A). event_id 는 transmit 의 EventStamper 가 이미 찍은 값
    // — 메타데이터와 같은 키로 서버에서 결합되려면 스탬프 이후에 요청해야 한다.
    struct ClipRequest {
        std::string event_id;
        std::uint64_t event_ts_ns = 0;     // graph::Event.timestamp_ns (steady) — 발생 시각, 클립 시작 = 이것 − PRE
        std::uint64_t judged_ts_ns = 0;    // 판정 프레임 시각, 클립 끝 = 이것 + POST (0 = event_ts_ns). POST = post_ns 또는 Params.post_ns
        std::int64_t event_wall_ms = 0;    // = EventDTO.wall_time_unix_ms (같은 스탬프)
        std::string keyframe_jpeg;         // 이벤트 시점 대표 프레임 (비어도 됨)
        // 이 요청만의 PRE (nullopt = Params.pre_ns). 이벤트 종류별 앞 구간 — 예: Loitering STARTED 는 짧게
        // (CLIP_PRE_LOITER_SEC, post-freeze V5: 8 s 면 클립 앞 약 8.5 s 가 오는 장면이라 체류 클립이 이동으로 보였다).
        // 링 window 는 호출자가 이 값까지 덮게 잡는다(main: max(PRE, 종류별 PRE)).
        std::optional<std::uint64_t> pre_ns;
        // 이 요청만의 POST (nullopt = Params.post_ns). 예: Fall 은 길게(CLIP_POST_FALL_SEC — 넘어진 뒤 상황까지).
        // 서버는 바뀌는 것이 없다(클립 길이·시작/끝 시각은 클립마다 헤더로 간다). 링 window 는 호출자가 가장 긴 POST 까지
        // 덮게 잡는다(clip_window.hpp: clipRingWindowSec). 병합되면 세션의 끝 = 합쳐진 요청들의 (판정 + 자기 POST) 중 가장 늦은 것.
        std::optional<std::uint64_t> post_ns;
        // 병합(Params.merge) 때 대표 고르기: keyframe 이 있는 쪽 > priority 큰 쪽 > 먼저 연 쪽.
        // main: Fall 3, Loitering STARTED 2, Transit 1, 그 밖 0 (post-freeze V5 D).
        int priority = 0;
        // 이벤트 주체의 트랙(graph::Event.track_id). 음수 = 모름. 병합 때 다른 사람의 사진을 지키는 데 쓴다(S3):
        // 두 요청의 트랙을 모두 알고 서로 다르면, 합쳐서 extra 가 될 쪽에 자기 keyframe 이 없을 때만 합친다
        // (extra 는 keyframe 을 보내지 못한다 → 둘 다 사진이 있으면 따로 클립). 한쪽이라도 모르면 예전 규칙 그대로.
        int track_id = -1;
    };

    // 완성된 세션 — 아직 mux 전(패킷 목록). mux/저장은 받는 쪽(별도 워커)에서.
    struct RawClip {
        ClipRequest req;
        std::vector<PacketPtr> packets;    // 첫 패킷은 키프레임, PTS 오름차순
        bool truncated = false;
        // 병합(Params.merge)으로 이 클립을 함께 쓰는 다른 이벤트 → ClipHeader.extra_event_ids. 대표는 req.event_id.
        std::vector<std::string> extra_event_ids;

        std::uint64_t start_ns() const { return packets.empty() ? 0 : packets.front()->pts_steady_ns; }
        // 마지막 패킷의 끝(= PTS + duration). duration 이 없으면 PTS.
        std::uint64_t end_ns() const {
            if (packets.empty()) return 0;
            const auto& b = *packets.back();
            return b.pts_steady_ns + b.duration_ns;
        }
        // steady → wall: 이벤트 스탬프 하나를 기준으로 간격만 옮긴다 → 메타데이터의 시각과 일관.
        std::int64_t toWallMs(std::uint64_t steady_ns) const {
            const auto d = static_cast<std::int64_t>(steady_ns) - static_cast<std::int64_t>(req.event_ts_ns);
            // 반올림(부호 대칭). 정수 나눗셈은 0 쪽으로 잘려 이벤트 이전(음수)과 이후(양수)가 반대로 깎인다
            // → 클립 길이가 이벤트 위치에 따라 1 ms 씩 달라졌다.
            return req.event_wall_ms + (d >= 0 ? d + 500'000 : d - 500'000) / 1'000'000;
        }
        std::size_t bytes() const {
            std::size_t n = 0;
            for (const auto& p : packets) n += p->data.size();
            return n;
        }
    };

    /**
     * 링 + 열린 세션들. 이벤트마다 세션을 열어 링에서 [event − PRE 이전 키프레임 ..]
     * 를 가져가고, 이후 들어오는 패킷을 event + POST 까지 이어 붙인 뒤 Sink 로 넘긴다.
     * 링은 세션과 무관하게 window 로만 비운다(pin 없음) — 세션이 이미 자기 몫을 들고 있다.
     *
     * 스레드: onPacket = GStreamer streaming thread, request = transmit 워커, tick/flush = 메인.
     * 내부 mutex 하나로 직렬화하고, Sink 는 락 밖에서 호출한다. Sink 는 빨리 반환할 것
     * (mux 같은 무거운 일은 Sink 가 큐에 넣고 다른 스레드에서) — onPacket 에서 불리면 그 시간만큼
     * 인코더 출력이 막힌다.
     */
    class ClipRecorder {
    public:
        struct Params {
            std::uint64_t pre_ns  = 8'000'000'000ULL;
            std::uint64_t post_ns = 2'000'000'000ULL;
            ClipRing::Params ring{};
            // 동시에 열린 세션 상한. 이벤트 폭주 시 메모리 보호(세션당 ~1 MB). 넘으면 새 요청 거절.
            std::size_t max_sessions = 32;
            // 이벤트 + POST 를 지나고도 이 시간 동안 패킷이 안 오면(입력 끊김/EOS) 있는 만큼 마감.
            std::uint64_t stall_timeout_ns = 3'000'000'000ULL;
            // 클립 병합(post-freeze D, 사용자 결정 12-03 — 기본 꺼짐: 서버가 ClipHeader.extra_event_ids 를 연결한 뒤 켠다).
            // 판정 시각(max(발생, 판정))이 열린 세션에 이미 있는 요청 중 가장 가까운 것과 merge_tol_ns 안이고, 합친 뒤 세션의
            // 판정 폭(가장 늦은 판정 − 가장 이른 판정)이 merge_max_span_ns 안이면 새 세션을 열지 않고 그 세션에 이벤트를 더한다
            // (사용자 결정 12-04 — 예전엔 첫 요청의 판정하고만 비교, 그 전엔 창 시작·끝 둘 다 tol 안).
            // 가장 가까운 요청과 비교하는 이유: 한 사람의 한 동작이 SETTLED → SETTLED → STARTED 처럼 2 s 남짓 간격으로 이어지면
            // 첫 요청 기준으로는 세 번째가 tol 을 넘어 따로 클립이 됐다(12/3 재생 1번 01:24:46: 판정 48.0 / 50.3 / 52.3 s →
            // 같은 트랙인데 클립 2개 + 옆 오검출 클립 = 3개). 연쇄가 끝없이 이어지지 않게 폭 상한을 둔다.
            // 판정 시각으로 보는 이유: 종류별 PRE(C, STARTED 3 s)
            // 때문에 같은 도착의 Transit SETTLED(PRE 8 s)와 STARTED 는 창 시작이 5 s 다르다 — 창으로 비교하면 정작 합칠 쌍을
            // 놓친다. 판정 차: SETTLED+STARTED 2.0 s(settle 1 s vs dwell 3 s), 두 사람이 잇달아 나감 1.6–1.7 s(12/3 4번).
            // 합친 창 = 합집합: 시작은 더 이른 쪽(링에서 앞부분을 덧붙임), 끝은 늦은 쪽. 연쇄로 몇 건이 붙어도 끝은
            // (가장 이른 판정 + merge_max_span_ns + 가장 긴 POST)를 넘지 않는다(POST 는 요청별 — ClipRequest.post_ns).
            // 세션은 끝 + tol 까지 열어 둔다(그 사이 들어온 패킷은 마감 때 끝 뒤로 잘라냄): 늦게 오는 요청(트랙 소멸로
            // 닫히는 Transit EXITED_FRAME 은 마지막 관측 ≈ +2 s 뒤 요청 = 자기 끝 무렵)도 합칠 수 있게. 대가: 병합을 켜면
            // 클립 마감(= 업로드 시작)이 tol 만큼 늦고, 연장되면 첫 요청의 끝보다 최대 (폭 상한 + POST 차 + tol) 늦다.
            // 대표(ClipHeader.event_id·keyframe_jpeg)는 keyframe 있는 쪽 > priority > 먼저 연 쪽 — 나머지는 extra_event_ids.
            // 합쳐진 이벤트는 자기 keyframe_jpeg 를 보내지 않는다(대표 것만). 그래서 다른 트랙(다른 사람)끼리는 사진이
            // 한쪽에만 있을 때만 합친다(S3, 사용자 결정 12-04): 새 요청과 세션 대표의 track_id 를 둘 다 알고 서로 다르며
            // 둘 다 keyframe 이 있으면 합치지 않고 따로 연다. 한쪽에만 있으면 있는 쪽이 대표가 되고 없는 쪽이 붙는다
            // (누가 먼저 왔든). 같은 트랙·트랙 모름(< 0)은 위 규칙 그대로 — 같은 사람의 사진은 대표 것 하나면 된다.
            // 세션 안에서 keyframe 을 가진 이벤트는 모두 대표와 같은 트랙이다(대표는 keyframe 있는 쪽이 먼저라, 다른
            // 트랙의 keyframe 이 들어오려면 이 검사를 지나야 한다) → 대표 하나와 비교하면 충분하다.
            // 붙을 세션 고르기: 자기 keyframe 이 없는 요청은 같은 트랙의 세션(대표의 트랙 = 요청의 트랙, 둘 다 앎)이
            // 조건(tol·상한)을 채우면 그쪽에, 없으면 조건을 채우는 첫 세션(먼저 연 쪽)에 붙는다. 클립의 운명(재시도·dead-letter·축출)은 대표
            // event_id 에 묶인다 — 대표 클립을 잃으면 합쳐진 이벤트도 함께 잃는다. 이미 마감된 클립·끝 + tol 도 지나 바로
            // 마감되는 요청(already_past)은 합치지 않는다.
            bool merge = false;
            std::uint64_t merge_tol_ns = 2'500'000'000ULL;
            // 한 세션에 든 요청들의 판정 시각 폭 상한(CLIP_MERGE_MAX_SPAN_SEC). tol 보다 작으면 사실상 이 값이 허용 차가 된다.
            // 5 s: tol 2.5 s 의 연쇄 두 번(같은 사람의 도착 SETTLED·STARTED + 앞선 SETTLED, 12/3 최대 4.3 s [계산])을 덮고,
            // 클립 길이를 PRE 8 + 발생~판정 최대 5(Transit 출발 상한 EVENT_TRANSIT_BACK_MAX_SEC) + 폭 5 + POST 5 = 약 23 s 로 묶는다.
            std::uint64_t merge_max_span_ns = 5'000'000'000ULL;
            std::size_t merge_max_extra = 7;   // 클립 하나에 더 붙는 이벤트 상한(헤더 크기·서버 연결 수 제한)
        };
        using Sink = std::function<void(RawClip&&)>;

        ClipRecorder(Params p, Sink sink);

        void onPacket(capture::EncodedPacket&& pkt);
        // 이미 공유 포인터로 만든 패킷(호출자가 같은 패킷을 다른 소비자 — StayRecorder — 와 나눠 쓸 때). 복사 없음.
        void onPacket(PacketPtr pkt);
        // 링 읽기(ClipRing::from 과 같은 계약, 락을 잡고 복사해 돌려준다). 체류 녹화(StayRecorder)가 run 을 열 때 쓴다 —
        // 링을 둘로 두지 않게(같은 패킷을 두 번 들고 있지 않는다).
        ClipRing::Slice ringFrom(std::uint64_t target_ns) const;
        // 이벤트 1건의 클립을 연다. 링에 그 시각의 데이터가 없으면(클립 분기 꺼짐/기동 직후) false.
        bool request(ClipRequest req);
        // 주기 호출(메인 루프): stall_timeout 지난 세션을 truncated 로 마감.
        // (tick·flush·onInputRestart 공통) 패킷이 이미 끝(판정 + POST)까지 있으면 truncated 로 표시하지 않는다
        // — 병합 대기(끝 + tol) 중에 닫힌 완성 클립.
        void tick(std::uint64_t now_steady_ns);
        // 종료 시: 열린 세션 전부 지금까지 받은 만큼 마감, 끝까지 못 받은 것은 truncated (전송은 다음 실행이 — ④).
        void flush();
        // 입력 재시작 직전(메인 루프): 열린 세션을 마감하고(끝까지 못 받은 것은 truncated) 링을 비운다.
        // 새 파이프라인 = 새 x264 인스턴스 → 이전 패킷과 한 클립에 섞이면 타임라인 공백 + SPS 불연속.
        // 끊김 직후가 아니라 재시작 직전에 부르는 이유: 끊김 때 닫힌 Ended 이벤트가 그 사이 링의
        // "끊기기 직전" 구간을 클립으로 가져가야 한다.
        void onInputRestart();

        struct Stats {
            std::uint64_t requested = 0, completed = 0, truncated = 0;
            std::uint64_t no_data = 0, rejected_busy = 0;
            std::uint64_t merged = 0;   // 새 세션 대신 열린 세션에 합쳐진 요청 (requested 에 포함, completed 에는 없음)
            // 병합 켬: 이미 열린 클립에 있는 event_id 의 재요청(무시됨). requested 에 포함, merged·completed 에는 없음
            std::uint64_t duplicate = 0;
            std::size_t open = 0, ring_packets = 0, ring_bytes = 0;
            double ring_span_sec = 0.0;
        };
        Stats stats() const;

    private:
        struct Session {
            RawClip clip;
            std::uint64_t until_ns = 0;     // 끝 = 판정 + POST(요청별). 병합되면 합쳐진 요청 중 가장 늦은 끝
            // 요청한 시작(발생 − PRE). 병합되면 가장 이른 것(합집합 — 더 이른 요청이 오면 링에서 앞을 덧붙임).
            // 실제 시작은 그 이전 키프레임. 병합 비교 기준이 아니다(비교는 judged).
            std::uint64_t target_ns = 0;
            // 이 세션에 든 요청들의 판정 시각(첫 요청 + 합쳐진 요청, 많아야 1 + merge_max_extra 개) — 병합 비교 기준:
            // 새 요청은 이 중 가장 가까운 것과 tol 안이고, 넣은 뒤의 폭(max − min)이 merge_max_span_ns 안이어야 붙는다.
            std::vector<std::uint64_t> judged;
        };
        void complete(Session& s, bool truncated, std::vector<RawClip>& out);
        void emit(std::vector<RawClip>& out);

        Params p_;
        Sink sink_;
        mutable std::mutex m_;
        ClipRing ring_;
        std::vector<Session> open_;
        Stats st_;
    };

}