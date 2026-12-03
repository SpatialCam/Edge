#include "clip/clip_recorder.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <utility>

namespace edge::clip {

    ClipRecorder::ClipRecorder(Params p, Sink sink)
        : p_(p), sink_(std::move(sink)), ring_(p.ring) {}

    void ClipRecorder::complete(Session& s, bool truncated, std::vector<RawClip>& out) {
        s.clip.truncated = s.clip.truncated || truncated;
        ++st_.completed;
        if (s.clip.truncated) ++st_.truncated;
        out.push_back(std::move(s.clip));
    }

    void ClipRecorder::emit(std::vector<RawClip>& out) {
        // 락 밖: Sink 가 다른 락(큐)을 잡아도 교착이 생기지 않게
        for (auto& c : out) {
            if (sink_) sink_(std::move(c));
        }
    }

    void ClipRecorder::onPacket(capture::EncodedPacket&& pkt) {
        auto sp = std::make_shared<const capture::EncodedPacket>(std::move(pkt));
        std::vector<RawClip> done;
        {
            std::lock_guard<std::mutex> lk(m_);
            ring_.push(sp);
            for (auto it = open_.begin(); it != open_.end();) {
                if (sp->pts_steady_ns <= it->until_ns) {
                    it->clip.packets.push_back(sp);
                    ++it;
                } else {
                    // POST 를 넘은 첫 패킷 = 마감 신호(이 패킷은 포함하지 않음)
                    complete(*it, false, done);
                    it = open_.erase(it);
                }
            }
        }
        emit(done);
    }

    bool ClipRecorder::request(ClipRequest req) {
        std::vector<RawClip> done;
        bool ok = true;
        {
            std::lock_guard<std::mutex> lk(m_);
            ++st_.requested;
            const std::uint64_t pre = req.pre_ns ? *req.pre_ns : p_.pre_ns;
            const std::uint64_t target = req.event_ts_ns > pre ? req.event_ts_ns - pre : 0;
            const std::uint64_t until = std::max(req.event_ts_ns, req.judged_ts_ns) + p_.post_ns;
            if (p_.merge && ring_.newest_ns() <= until) {
                auto diff = [](std::uint64_t a, std::uint64_t b) { return a > b ? a - b : b - a; };
                for (auto& s : open_) {
                    if (s.clip.extra_event_ids.size() >= p_.merge_max_extra) continue;
                    if (diff(s.target_ns, target) > p_.merge_tol_ns || diff(s.base_until_ns, until) > p_.merge_tol_ns)
                        continue;
                    spdlog::debug("clip: {} merged into {} (start diff {:.2f}s, end diff {:.2f}s)", req.event_id,
                                  s.clip.req.event_id, diff(s.target_ns, target) / 1e9,
                                  diff(s.base_until_ns, until) / 1e9);
                    s.until_ns = std::max(s.until_ns, until);
                    if (req.event_id != s.clip.req.event_id &&
                        std::find(s.clip.extra_event_ids.begin(), s.clip.extra_event_ids.end(), req.event_id) ==
                            s.clip.extra_event_ids.end())
                        s.clip.extra_event_ids.push_back(req.event_id);
                    ++st_.merged;
                    return true;
                }
            }
            if (open_.size() >= p_.max_sessions) {
                ++st_.rejected_busy;
                spdlog::warn("clip: {} sessions open -> request {} rejected", open_.size(), req.event_id);
                return false;
            }
            ClipRing::Slice sl = ring_.from(target);
            if (sl.packets.empty()) {
                ++st_.no_data;
                spdlog::warn("clip: ring empty -> no clip for {}", req.event_id);
                return false;
            }
            Session s;
            // 끝 = 판정 + POST. Fall·STARTED 는 발생(onset)이 판정보다 일러 클립이 넘어지는·머무는 과정 전체를 덮는다.
            s.until_ns = until;
            s.base_until_ns = until;
            s.target_ns = target;
            // 이벤트가 늦게 도착해(트랙 소멸 ENDED 는 max_missed_sec 만큼 늦음) 링이 이미 POST 를 넘었으면
            // until 이후 패킷을 잘라내고 즉시 마감 — 다음 패킷을 기다릴 필요가 없다.
            const bool already_past = ring_.newest_ns() > s.until_ns;
            if (already_past) {
                while (!sl.packets.empty() && sl.packets.back()->pts_steady_ns > s.until_ns)
                    sl.packets.pop_back();
            }
            s.clip.req = std::move(req);
            s.clip.packets = std::move(sl.packets);
            s.clip.truncated = sl.truncated;
            if (sl.truncated)
                spdlog::info("clip: {} starts {:.1f}s after requested (ring shorter than PRE)",
                             s.clip.req.event_id,
                             (s.clip.start_ns() - target) / 1e9);
            if (already_past || s.clip.packets.empty()) {
                if (s.clip.packets.empty()) {   // 링 전체가 until 이후 = 이벤트가 window 보다 늦음
                    ++st_.no_data;
                    spdlog::warn("clip: event {} older than ring window -> no clip", s.clip.req.event_id);
                    ok = false;
                } else {
                    complete(s, false, done);
                }
            } else {
                open_.push_back(std::move(s));
            }
        }
        emit(done);
        return ok;
    }

    void ClipRecorder::tick(std::uint64_t now_steady_ns) {
        std::vector<RawClip> done;
        {
            std::lock_guard<std::mutex> lk(m_);
            for (auto it = open_.begin(); it != open_.end();) {
                if (now_steady_ns > it->until_ns + p_.stall_timeout_ns) {
                    spdlog::warn("clip: {} stalled (no packets past event+POST) -> closing with {} packets",
                                 it->clip.req.event_id, it->clip.packets.size());
                    complete(*it, true, done);
                    it = open_.erase(it);
                } else {
                    ++it;
                }
            }
        }
        emit(done);
    }

    void ClipRecorder::flush() {
        std::vector<RawClip> done;
        {
            std::lock_guard<std::mutex> lk(m_);
            for (auto& s : open_) complete(s, true, done);
            open_.clear();
        }
        emit(done);
    }

    void ClipRecorder::onInputRestart() {
        std::vector<RawClip> done;
        std::size_t dropped_packets = 0;
        {
            std::lock_guard<std::mutex> lk(m_);
            for (auto& s : open_) complete(s, true, done);
            open_.clear();
            dropped_packets = ring_.size();
            ring_.clear();
        }
        if (!done.empty() || dropped_packets)
            spdlog::info("clip: input restart -> closed {} open clip(s), cleared ring ({} packets)",
                         done.size(), dropped_packets);
        emit(done);
    }

    ClipRecorder::Stats ClipRecorder::stats() const {
        std::lock_guard<std::mutex> lk(m_);
        Stats s = st_;
        s.open = open_.size();
        s.ring_packets = ring_.size();
        s.ring_bytes = ring_.bytes();
        s.ring_span_sec = ring_.empty() ? 0.0 : (ring_.newest_ns() - ring_.oldest_ns()) / 1e9;
        return s;
    }

}