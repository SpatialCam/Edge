#include "clip/clip_packager.hpp"

#include "clip/mp4_muxer.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <exception>
#include <utility>

namespace edge::clip {

    namespace {
        const char* putName(ClipSpool::PutResult r) {
            switch (r) {
            case ClipSpool::PutResult::Disk:    return "disk";
            case ClipSpool::PutResult::Memory:  return "memory";
            case ClipSpool::PutResult::Dropped: return "DROPPED";
            }
            return "?";
        }
    }

    ClipPackager::ClipPackager(Params p, ClipSpool& spool, const IClipSender& meta_encoder, OnStored on_stored)
        : p_(std::move(p)), spool_(spool), enc_(meta_encoder), on_stored_(std::move(on_stored)) {
        if (p_.queue_cap == 0) p_.queue_cap = 1;
    }

    ClipPackager::~ClipPackager() { stop(); }

    void ClipPackager::start() {
        std::lock_guard<std::mutex> lk(m_);
        if (running_) return;
        running_ = true;
        stopping_ = false;
        thread_ = std::thread(&ClipPackager::run, this);
    }

    void ClipPackager::stop() {
        {
            std::lock_guard<std::mutex> lk(m_);
            if (!running_) return;
            stopping_ = true;
        }
        cv_.notify_all();
        if (thread_.joinable()) thread_.join();
        std::lock_guard<std::mutex> lk(m_);
        running_ = false;
    }

    void ClipPackager::submit(RawClip&& c) {
        {
            std::unique_lock<std::mutex> lk(m_);
            if (running_ && !stopping_) {
                if (q_.size() >= p_.queue_cap) {
                    spdlog::warn("clip: packager queue full ({}) -> dropping oldest {}", q_.size(),
                                 q_.front().req.event_id);
                    q_.pop_front();
                    std::lock_guard<std::mutex> sl(sm_);
                    ++st_.queue_dropped;
                }
                q_.push_back(std::move(c));
                lk.unlock();
                cv_.notify_one();
                return;
            }
        }
        // 시작 전/종료 후: 잃지 않게 호출 스레드에서 처리(정상 경로에선 생기지 않음).
        process(std::move(c));
    }

    void ClipPackager::run() {
        spdlog::info("worker[clip_package] started (queue_cap={})", p_.queue_cap);
        for (;;) {
            RawClip c;
            {
                std::unique_lock<std::mutex> lk(m_);
                cv_.wait(lk, [&] { return !q_.empty() || stopping_; });
                if (q_.empty()) break;   // stopping_ + 다 비움 = drain 완료
                c = std::move(q_.front());
                q_.pop_front();
            }
            try {
                process(std::move(c));
            } catch (const std::exception& e) {
                spdlog::error("worker[clip_package] error: {}", e.what());
            }
        }
        spdlog::info("worker[clip_package] stopped");
    }

    void ClipPackager::process(RawClip&& c) {
        if (c.packets.empty()) return;

        const auto t0 = std::chrono::steady_clock::now();
        std::string err;
        std::optional<std::string> mp4 = muxMp4(c.packets, &err);
        const double mux_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        std::string payload, ext;
        ClipMeta m;
        bool verify_failed = false;
        if (mp4) {
            // 구조 검사(샘플 위치·NAL 길이 사슬) — 어긋나면 디코더가 프레임을 잃는다(12-03 fMP4 결함). 검사 비용은
            // 샘플 수에 비례(클립 1개 ≈ 300 샘플). 틀려도 보낸다(있는 것을 전달) — 대신 error 와 통계
            // (verify_failed, 주기 요약 줄)로 드러낸다: error 한 줄은 긴 로그에 묻히기 쉽다.
            std::string why;
            const auto chk = verifyMp4Samples(*mp4, &why);
            verify_failed = !chk || chk->samples != c.packets.size();
            if (verify_failed)
                spdlog::error("clip: {} mp4 structure check failed ({}; samples {} of {} packets)", c.req.event_id,
                              chk ? "count mismatch" : why, chk ? chk->samples : 0, c.packets.size());
            payload = std::move(*mp4);
            ext = ".mp4";
            m.content_type = "video/mp4";
        } else {
            spdlog::warn("clip: {} mux failed ({}) -> sending raw H.264", c.req.event_id, err);
            payload = concatAnnexB(c.packets);
            ext = ".h264";
            m.content_type = "video/h264";
        }

        m.event_id = c.req.event_id;
        m.camera_id = p_.camera_id;
        m.start_wall_ms = c.toWallMs(c.start_ns());
        m.end_wall_ms = c.toWallMs(c.end_ns());
        m.event_wall_ms = c.req.event_wall_ms;
        m.width = p_.width;
        m.height = p_.height;
        m.fps = p_.fps;
        m.truncated = c.truncated;
        m.keyframe_jpeg = std::move(c.req.keyframe_jpeg);
        m.extra_event_ids = std::move(c.extra_event_ids);

        const std::size_t bytes = payload.size();
        const double dur_s = (c.end_ns() - c.start_ns()) / 1e9;
        const double event_at_s = (static_cast<double>(c.req.event_ts_ns) - static_cast<double>(c.start_ns())) / 1e9;
        const auto r = spool_.put(m.event_id, m.event_wall_ms, ext, enc_.encodeMeta(m), std::move(payload));

        {
            std::lock_guard<std::mutex> sl(sm_);
            ++st_.packaged;
            ++(mp4 ? st_.mp4 : st_.raw_fallback);
            if (verify_failed) ++st_.verify_failed;
            switch (r) {
            case ClipSpool::PutResult::Disk:    ++st_.spooled_disk; break;
            case ClipSpool::PutResult::Memory:  ++st_.spooled_memory; break;
            case ClipSpool::PutResult::Dropped: ++st_.spool_dropped; break;
            }
            st_.last_mux_ms = mux_ms;
            st_.max_mux_ms = std::max(st_.max_mux_ms, mux_ms);
        }

        spdlog::info("clip: {} ready {:.1f}s (event at +{:.1f}s), {} KB {}, mux {:.0f} ms -> {}{}",
                     m.event_id, dur_s, event_at_s, bytes / 1024, ext, mux_ms, putName(r),
                     m.truncated ? ", truncated" : "");

        if (r != ClipSpool::PutResult::Dropped && on_stored_) on_stored_();
    }

    ClipPackager::Stats ClipPackager::stats() const {
        std::lock_guard<std::mutex> sl(sm_);
        return st_;
    }

}