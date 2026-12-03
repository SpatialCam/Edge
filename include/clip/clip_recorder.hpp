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
        std::uint64_t judged_ts_ns = 0;    // 판정 프레임 시각, 클립 끝 = 이것 + POST (0 = event_ts_ns)
        std::int64_t event_wall_ms = 0;    // = EventDTO.wall_time_unix_ms (같은 스탬프)
        std::string keyframe_jpeg;         // 이벤트 시점 대표 프레임 (비어도 됨)
        // 이 요청만의 PRE (nullopt = Params.pre_ns). 이벤트 종류별 앞 구간 — 예: Loitering STARTED 는 짧게
        // (CLIP_PRE_LOITER_SEC, post-freeze V5: 8 s 면 클립 앞 약 8.5 s 가 오는 장면이라 체류 클립이 이동으로 보였다).
        // 링 window 는 호출자가 이 값까지 덮게 잡는다(main: max(PRE, 종류별 PRE)).
        std::optional<std::uint64_t> pre_ns;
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
            // 새 요청의 창 [발생 − PRE, 판정 + POST] 이 열린 세션의 창과 시작·끝 모두 merge_tol_ns 안이면 새 세션을 열지
            // 않고 그 세션에 이벤트만 더한다(같은 순간 이벤트의 중복 클립 제거). 끝은 늦은 쪽으로 늘린다 — 비교는
            // 대표 요청의 원래 창 기준이라 몇 건이 합쳐져도 세션은 최대 tol 만큼만 길어진다(②-A 가 병합을 기각한 "언제
            // 닫나" 문제를 tol 로 묶음). 합쳐진 이벤트는 자기 keyframe_jpeg 를 보내지 않는다(대표 것만). 클립의 운명
            // (재시도·dead-letter·축출)은 대표 event_id 에 묶인다 — 대표 클립을 잃으면 합쳐진 이벤트도 함께 잃는다.
            // 시작은 바꾸지 않는다(이미 링에서 가져감): 합쳐진 이벤트는 PRE 가 최대 tol 짧을 수 있다.
            // 이미 마감된 클립·늦게 와서 바로 마감되는 요청(already_past)은 합치지 않는다.
            bool merge = false;
            std::uint64_t merge_tol_ns = 1'000'000'000ULL;
            std::size_t merge_max_extra = 7;   // 클립 하나에 더 붙는 이벤트 상한(헤더 크기·서버 연결 수 제한)
        };
        using Sink = std::function<void(RawClip&&)>;

        ClipRecorder(Params p, Sink sink);

        void onPacket(capture::EncodedPacket&& pkt);
        // 이벤트 1건의 클립을 연다. 링에 그 시각의 데이터가 없으면(클립 분기 꺼짐/기동 직후) false.
        bool request(ClipRequest req);
        // 주기 호출(메인 루프): stall_timeout 지난 세션을 truncated 로 마감.
        void tick(std::uint64_t now_steady_ns);
        // 종료 시: 열린 세션 전부 지금까지 받은 만큼 truncated 로 마감 (전송은 다음 실행이 — ④).
        void flush();
        // 입력 재시작 직전(메인 루프): 열린 세션을 truncated 로 마감하고 링을 비운다.
        // 새 파이프라인 = 새 x264 인스턴스 → 이전 패킷과 한 클립에 섞이면 타임라인 공백 + SPS 불연속.
        // 끊김 직후가 아니라 재시작 직전에 부르는 이유: 끊김 때 닫힌 Ended 이벤트가 그 사이 링의
        // "끊기기 직전" 구간을 클립으로 가져가야 한다.
        void onInputRestart();

        struct Stats {
            std::uint64_t requested = 0, completed = 0, truncated = 0;
            std::uint64_t no_data = 0, rejected_busy = 0;
            std::uint64_t merged = 0;   // 새 세션 대신 열린 세션에 합쳐진 요청 (requested 에 포함, completed 에는 없음)
            std::size_t open = 0, ring_packets = 0, ring_bytes = 0;
            double ring_span_sec = 0.0;
        };
        Stats stats() const;

    private:
        struct Session {
            RawClip clip;
            std::uint64_t until_ns = 0;     // event + POST
            std::uint64_t target_ns = 0;    // 요청한 시작(발생 − PRE) — 병합 비교 기준(실제 시작은 그 전 키프레임)
            std::uint64_t base_until_ns = 0;  // 대표 요청의 끝 — 병합 비교 기준(늘어난 until_ns 와 비교하지 않음
                                              // → 연쇄 병합으로 tol 이상 늘어나지 않음)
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