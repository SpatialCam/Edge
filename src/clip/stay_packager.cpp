#include "clip/stay_packager.hpp"

#include "clip/fmp4_segment.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <exception>
#include <string_view>
#include <utility>

namespace edge::clip {

    namespace {
        const char* endName(SegmentEnd e) {
            switch (e) {
            case SegmentEnd::Continues:   return "continues";
            case SegmentEnd::RunEnd:      return "run_end";
            case SegmentEnd::Interrupted: return "interrupted";
            case SegmentEnd::None:        break;
            }
            return "?";
        }
    }

    StayPackager::StayPackager(Params p, ClipSpool& spool, const IClipSender& meta_encoder, OnStored on_stored)
        : p_(std::move(p)), spool_(spool), enc_(meta_encoder), on_stored_(std::move(on_stored)) {
        if (p_.queue_cap == 0) p_.queue_cap = 1;
    }

    StayPackager::~StayPackager() { stop(); }

    void StayPackager::start() {
        std::lock_guard<std::mutex> lk(m_);
        if (running_) return;
        running_ = true;
        stopping_ = false;
        thread_ = std::thread(&StayPackager::run, this);
    }

    void StayPackager::stop() {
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

    void StayPackager::submit(RawSegment&& s) {
        {
            std::unique_lock<std::mutex> lk(m_);
            if (running_ && !stopping_) {
                if (q_.size() >= p_.queue_cap) {
                    spdlog::warn("clip stay: packager queue full ({}) -> dropping oldest {}", q_.size(), q_.front().eventId());
                    q_.pop_front();
                    std::lock_guard<std::mutex> sl(sm_);
                    ++st_.queue_dropped;
                }
                q_.push_back(std::move(s));
                lk.unlock();
                cv_.notify_one();
                return;
            }
        }
        process(std::move(s));   // 시작 전/종료 후: 잃지 않게 호출 스레드에서
    }

    void StayPackager::run() {
        spdlog::info("worker[stay_package] started (queue_cap={}, format={})", p_.queue_cap, segmentFormatName(p_.format));
        for (;;) {
            RawSegment s;
            {
                std::unique_lock<std::mutex> lk(m_);
                cv_.wait(lk, [&] { return !q_.empty() || stopping_; });
                if (q_.empty()) break;
                s = std::move(q_.front());
                q_.pop_front();
            }
            try {
                process(std::move(s));
            } catch (const std::exception& e) {
                spdlog::error("worker[stay_package] error: {}", e.what());
            }
        }
        spdlog::info("worker[stay_package] stopped");
    }

    ClipMeta StayPackager::makeMeta(const Params& p, const RawSegment& s, const MuxedSegment& muxed) {
        ClipMeta m;
        m.recording_run_id = s.run_id;
        m.segment_index = s.index;
        m.event_id = s.eventId();                 // "<run>-s<index>"
        m.camera_id = p.camera_id;
        m.start_wall_ms = s.start_wall_ms;
        m.end_wall_ms = s.end_wall_ms;            // 배타적 끝
        m.event_wall_ms = s.start_wall_ms;        // 계약: 조각은 start 와 같다
        m.content_type = muxed.content_type;
        m.width = p.width;
        m.height = p.height;
        m.fps = p.fps;
        m.truncated = s.truncated;
        m.segment_end = s.end;
        m.episode_ids = s.episode_ids;
        m.segment_init_size = muxed.init_size;
        // keyframe_jpeg·extra_event_ids 는 비워 둔다(계약)
        return m;
    }

    bool StayPackager::verifyMuxed(SegmentFormat format, const MuxedSegment& muxed, std::size_t packets, std::string* why) {
        std::string w;
        std::size_t got = 0;
        bool ok = false;
        if (format == SegmentFormat::Ts) {
            const auto chk = verifyTsSegment(muxed.bytes, &w);
            ok = chk.has_value();
            if (chk) got = chk->frames;
        } else {
            const auto chk = verifyFmp4Segment(muxed.bytes, muxed.init_size, &w);
            ok = chk.has_value();
            if (chk) got = chk->samples;
        }
        if (ok && got != packets) {
            ok = false;
            w = "count mismatch: " + std::to_string(got) + " frames";
        }
        if (!ok && why) *why = w;
        return ok;
    }

    void StayPackager::process(RawSegment&& s) {
        if (s.packets.empty()) return;

        SegmentMuxRequest rq;
        rq.packets = &s.packets;
        rq.run_base_ns = s.run_base_ns;
        rq.segment_index = static_cast<std::uint32_t>(std::max(s.index, 0));
        rq.end_ns = s.end_ns;
        const auto t0 = std::chrono::steady_clock::now();
        std::string err;
        std::optional<MuxedSegment> muxed = muxSegment(p_.format, rq, &err);
        const double mux_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (!muxed) {
            spdlog::error("clip stay: {} mux failed ({}) -> segment dropped ({} packets, {:.1f}s)", s.eventId(), err,
                          s.packets.size(), (s.end_ns - s.start_ns) / 1e9);
            std::lock_guard<std::mutex> sl(sm_);
            ++st_.mux_failed;
            return;
        }

        std::string why;
        const bool verify_failed = !verifyMuxed(p_.format, *muxed, s.packets.size(), &why);
        if (verify_failed)
            spdlog::error("clip stay: {} {} structure check failed ({}; {} packets)", s.eventId(),
                          segmentFormatName(p_.format), why, s.packets.size());

        // fMP4: 같은 run 안에서 init 이 바뀌었나(감지만 — 조각은 그대로 보낸다). 바뀐 init 을 새로 기억해 변화마다 한 번 센다.
        if (muxed->init_size > 0 && muxed->init_size <= muxed->bytes.size()) {
            const std::string_view init(muxed->bytes.data(), muxed->init_size);
            std::size_t old_size = 0;
            bool changed = false;
            {
                std::lock_guard<std::mutex> sl(sm_);
                const bool same_run = init_run_id_ == s.run_id;
                changed = same_run && init_ != init;
                if (changed) {
                    old_size = init_.size();
                    ++st_.init_changed;
                }
                if (!same_run || changed) {
                    init_run_id_ = s.run_id;
                    init_.assign(init);
                }
            }
            if (changed)
                spdlog::warn("clip stay: run {} segment {} has a different init than the segments before it ({} -> {} bytes) -> "
                             "sent as it is; a player that keeps the run's first init may not decode it",
                             s.run_id, s.index, old_size, init.size());
        }

        const ClipMeta m = makeMeta(p_, s, *muxed);
        const std::size_t bytes = muxed->bytes.size();
        const auto r = spool_.put(m.event_id, m.start_wall_ms, muxed->ext, enc_.encodeMeta(m), std::move(muxed->bytes));

        {
            std::lock_guard<std::mutex> sl(sm_);
            ++st_.packaged;
            st_.bytes += bytes;
            if (verify_failed) ++st_.verify_failed;
            switch (r) {
            case ClipSpool::PutResult::Disk:    ++st_.spooled_disk; break;
            case ClipSpool::PutResult::Memory:  ++st_.spooled_memory; break;
            case ClipSpool::PutResult::Dropped: ++st_.spool_dropped; break;
            }
            st_.last_mux_ms = mux_ms;
            st_.max_mux_ms = std::max(st_.max_mux_ms, mux_ms);
        }

        spdlog::info("clip stay: {} ready {:.2f}s, {} KB {}, {}, episodes={}, mux {:.0f} ms -> {}{}", m.event_id,
                     (s.end_ns - s.start_ns) / 1e9, bytes / 1024, muxed->ext, endName(s.end), m.episode_ids.size(), mux_ms,
                     r == ClipSpool::PutResult::Disk ? "disk" : r == ClipSpool::PutResult::Memory ? "memory" : "DROPPED",
                     m.truncated ? ", truncated" : "");

        if (r != ClipSpool::PutResult::Dropped && on_stored_) on_stored_();
    }

    StayPackager::Stats StayPackager::stats() const {
        std::lock_guard<std::mutex> sl(sm_);
        return st_;
    }

}
