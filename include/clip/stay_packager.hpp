#pragma once

#include "clip/clip_spool.hpp"
#include "clip/i_clip_sender.hpp"
#include "clip/segment_muxer.hpp"
#include "clip/stay_recorder.hpp"

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>

namespace edge::clip {

    /**
     * 완성된 RawSegment → 컨테이너(muxSegment: TS 또는 fMP4) + 메타(ClipHeader 14–18) → 조각 스풀 → 업로더 깨우기.
     *
     * 이벤트 클립의 ClipPackager 와 같은 자리지만 따로 둔다: 큐·워커·스풀·업로더가 모두 달라야 조각(10 s 마다 약 1.6 MB)이
     * 밀려도 Fall·STARTED 클립의 mux 와 업로드가 그 뒤에서 기다리지 않는다.
     * StayRecorder 의 Sink 는 락 안에서 불리므로 submit 은 큐에 넣고 바로 반환한다. mux 와 디스크 쓰기는 이 워커에서.
     *
     * mux 실패: 그 조각을 버린다(raw H.264 로 후퇴하지 않는다 — 조각의 content_type 은 두 형식뿐). 서버는 빠진 index 를
     * "그 구간 없음"으로 본다. error 로그 + mux_failed 통계.
     * 구조 검사(verifyMuxed): TS 는 verifyTsSegment, fMP4 는 verifyFmp4Segment(bytes, init_size) + 프레임 수 = 패킷 수.
     * 틀려도 보낸다(이벤트 클립과 같은 원칙, 두 형식 같음) — error 와 verify_failed.
     *
     * 스풀 키: event_id = "<run>-s<index>", 시각 = start_wall_ms → 스풀 이름순 = 시간순(FIFO 스풀이 오래된 조각부터 보낸다).
     * 종료: stop() 은 큐에 남은 조각을 전부 처리한 뒤 끝낸다 → recorder.flush() → stop() 순서면 마지막 조각까지 디스크에 남는다.
     */
    class StayPackager {
    public:
        struct Params {
            std::string camera_id;
            int width = 0, height = 0, fps = 0;   // 메타 표시용(인코더 설정값)
            SegmentFormat format = SegmentFormat::Ts;
            // 대기 상한. 정상은 0~1. 넘으면 오래된 것부터 버린다(그 index 는 빠진다).
            std::size_t queue_cap = 16;
        };

        struct Stats {
            std::uint64_t packaged = 0, mux_failed = 0, verify_failed = 0, queue_dropped = 0;
            std::uint64_t spooled_disk = 0, spooled_memory = 0, spool_dropped = 0;
            std::uint64_t bytes = 0;
            double last_mux_ms = 0.0, max_mux_ms = 0.0;
        };

        using OnStored = std::function<void()>;

        StayPackager(Params p, ClipSpool& spool, const IClipSender& meta_encoder, OnStored on_stored);
        ~StayPackager();

        StayPackager(const StayPackager&) = delete;
        StayPackager& operator=(const StayPackager&) = delete;

        void start();
        void stop();                       // 남은 큐를 전부 처리하고 종료. 이후의 submit 은 호출 스레드에서 동기 처리
        void submit(RawSegment&& s);       // 어느 스레드에서나. 즉시 반환
        void process(RawSegment&& s);      // 1건 동기 처리 (워커 내부 + 테스트용 공개)

        // RawSegment → 메타(순수: mux 결과만 더 받는다). 계약의 한곳 — event_id·event_wall_ms·빈 keyframe/extra.
        static ClipMeta makeMeta(const Params& p, const RawSegment& s, const MuxedSegment& muxed);

        // mux 결과의 구조 검사(순수). 형식에 맞는 검사 + 프레임(샘플) 수 = packets. 틀리면 false + why.
        static bool verifyMuxed(SegmentFormat format, const MuxedSegment& muxed, std::size_t packets, std::string* why = nullptr);

        Stats stats() const;

    private:
        void run();

        Params p_;
        ClipSpool& spool_;
        const IClipSender& enc_;
        OnStored on_stored_;

        mutable std::mutex m_;
        std::condition_variable cv_;
        std::deque<RawSegment> q_;
        bool stopping_ = false;
        bool running_ = false;
        std::thread thread_;

        mutable std::mutex sm_;
        Stats st_;
    };

}
