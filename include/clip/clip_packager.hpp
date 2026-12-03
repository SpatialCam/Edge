#pragma once

#include "clip/clip_recorder.hpp"
#include "clip/clip_spool.hpp"
#include "clip/i_clip_sender.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>

namespace edge::clip {

    /**
     * 완성된 RawClip → 파일(faststart MP4, 실패 시 raw H.264) + 메타 → 스풀(write-ahead) → 업로더 깨우기.
     *
     * ClipRecorder 의 Sink 뒤에 둔다. Sink 는 GStreamer streaming thread(onPacket)에서도 불리므로
     * submit 은 큐에 넣고 바로 반환하고, mux(수십 ms)와 디스크 쓰기 + fsync 는 이 워커 스레드에서 한다
     * → 인코더 출력도, 이벤트 전송 워커도 막지 않는다.
     *
     * mux 실패(파이프라인 오류/시간 초과)면 Annex-B 를 그대로 이어 붙여 ".h264"(video/h264)로 보낸다.
     * 브라우저 재생은 안 되지만 서버가 재mux 할 수 있고, 이벤트 증거 영상은 잃지 않는다.
     *
     * 종료: stop() 은 큐에 남은 클립을 전부 처리한 뒤 끝낸다(drain). 그래서 recorder.flush() → stop()
     * 순서로 부르면 종료 직전 열려 있던 세션까지 디스크에 남는다.
     */
    class ClipPackager {
    public:
        struct Params {
            std::string camera_id;
            // 메타 표시용 — 인코더 설정값(클립 분기 caps 와 같은 출처).
            int width = 0, height = 0, fps = 0;
            // 대기 상한. 정상은 0~1 (mux 가 이벤트보다 훨씬 빠름). 넘으면 오래된 것부터 버림(카운트).
            std::size_t queue_cap = 32;
        };

        struct Stats {
            std::uint64_t packaged = 0, mp4 = 0, raw_fallback = 0, queue_dropped = 0;
            // mux 는 됐지만 구조 검사(verifyMp4Samples·샘플 수 = 패킷 수)에 걸린 MP4. 클립은 그대로 보낸다 — 0 이 정상.
            std::uint64_t verify_failed = 0;
            std::uint64_t spooled_disk = 0, spooled_memory = 0, spool_dropped = 0;
            double last_mux_ms = 0.0, max_mux_ms = 0.0;
        };

        // 스풀에 넣은 뒤 호출(업로더 notify). 워커 스레드에서 불린다.
        using OnStored = std::function<void()>;

        ClipPackager(Params p, ClipSpool& spool, const IClipSender& meta_encoder, OnStored on_stored);
        ~ClipPackager();

        ClipPackager(const ClipPackager&) = delete;
        ClipPackager& operator=(const ClipPackager&) = delete;

        void start();
        // 남은 큐를 전부 처리하고 종료. 이후의 submit 은 호출 스레드에서 동기 처리.
        void stop();

        // 어느 스레드에서나. 즉시 반환.
        void submit(RawClip&& c);

        // 1건 동기 처리 (워커 내부 + 테스트용 공개).
        void process(RawClip&& c);

        Stats stats() const;

    private:
        void run();

        Params p_;
        ClipSpool& spool_;
        const IClipSender& enc_;
        OnStored on_stored_;

        mutable std::mutex m_;
        std::condition_variable cv_;
        std::deque<RawClip> q_;
        bool stopping_ = false;
        bool running_ = false;
        std::thread thread_;

        mutable std::mutex sm_;   // stats 는 process 에서만 쓰고, 다른 스레드가 읽는다
        Stats st_;
    };

}