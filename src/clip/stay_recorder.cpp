#include "clip/stay_recorder.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <utility>

namespace edge::clip {

    namespace {
        constexpr std::size_t kInterruptedKeep = 256;   // 중단된 체류 id 기억 상한(ENDED 는 곧 온다 — 넘으면 오래된 것부터)
        // Stay::run_from_ns: 키프레임을 기다리는 run 에 합류해 아직 한 프레임도 담기지 않은 체류
        constexpr std::uint64_t kNoFrameYet = ~0ULL;
    }

    StayRecorder::StayRecorder(Params p, RingFrom ring_from, Sink sink)
        : p_(p), ring_from_(std::move(ring_from)), sink_(std::move(sink)) {
        if (p_.segment_ns == 0) p_.segment_ns = 1;
    }

    std::int64_t StayRecorder::toWallMs(const Run& r, std::uint64_t steady_ns) const {
        const auto d = static_cast<std::int64_t>(steady_ns) - static_cast<std::int64_t>(r.stamp_ts_ns);
        return r.stamp_wall_ms + (d >= 0 ? d + 500'000 : d - 500'000) / 1'000'000;   // 반올림(부호 대칭)
    }

    std::size_t StayRecorder::openCount() const {
        return static_cast<std::size_t>(
            std::count_if(stays_.begin(), stays_.end(), [](const Stay& s) { return !s.capped; }));
    }

    void StayRecorder::emit(SegmentEnd end, std::uint64_t end_ns, bool truncated) {
        Run& r = *run_;
        if (r.seg.empty()) return;
        RawSegment s;
        s.run_id = r.id;
        s.index = r.next_index++;
        s.end = end;
        s.truncated = r.seg_truncated || truncated;
        s.run_base_ns = r.base_ns;
        s.start_ns = r.seg.front()->pts_steady_ns;
        s.end_ns = std::max<std::uint64_t>(end_ns, s.start_ns + 1'000'000ULL);   // 배타적 끝은 시작보다 크다(서버: end <= start 는 거부)
        s.start_wall_ms = toWallMs(r, s.start_ns);
        s.end_wall_ms = toWallMs(r, s.end_ns);
        s.episode_ids = std::move(r.seg_episodes);
        if (s.episode_ids.size() > kMaxSegmentEpisodes) {
            const std::size_t over = s.episode_ids.size() - kMaxSegmentEpisodes;
            st_.episode_ids_dropped += over;
            spdlog::warn("clip stay: {} had {} stays open -> listing the first {}, {} not listed in this segment "
                         "(the server links them by the other segments of the run)",
                         s.run_id + "-s" + std::to_string(s.index), s.episode_ids.size(), kMaxSegmentEpisodes, over);
            s.episode_ids.resize(kMaxSegmentEpisodes);
        }
        s.packets = std::move(r.seg);
        r.seg.clear();
        r.seg_episodes.clear();
        r.seg_truncated = false;
        ++st_.segments;
        if (end == SegmentEnd::RunEnd) ++st_.run_end;
        if (end == SegmentEnd::Interrupted) ++st_.interrupted;
        spdlog::debug("clip stay: {} cut {:.2f}s, {} packets, end={}, episodes={}{}", s.eventId(),
                      (s.end_ns - s.start_ns) / 1e9, s.packets.size(), static_cast<int>(end), s.episode_ids.size(),
                      s.truncated ? ", truncated" : "");
        if (sink_) sink_(std::move(s));
    }

    void StayRecorder::append(const PacketPtr& pkt) {
        Run& r = *run_;
        const std::uint64_t pts = pkt->pts_steady_ns;
        // 같은 패킷이 링 조각과 onPacket 양쪽으로 올 수 있다(run 을 여는 순간과 겹침) → PTS 가 늘 때만 받는다
        if (!r.seg.empty() || r.next_index > 0 || r.restart) {
            if (pts <= r.last_pts) return;
        }
        // 체류당 상한: 이 패킷이 상한을 넘긴 체류는 여기서부터 조각에 적지 않는다
        for (auto& s : stays_) {
            if (s.capped || pts <= s.start_ns + p_.max_stay_ns) continue;
            s.capped = true;
            ++st_.stays_capped;
            r.until_ns = std::max(r.until_ns, s.start_ns + p_.max_stay_ns);
            spdlog::info("clip stay: {} reached the per-stay limit ({:.0f}s) -> no longer covered by segments "
                         "(its ENDED keeps its own clip)", s.id, p_.max_stay_ns / 1e9);
        }
        if (!r.closing && openCount() == 0) r.closing = true;
        if (r.closing && pts > r.until_ns) {
            finishRun();   // 끝을 넘은 첫 패킷 = 마감 신호(이 패킷은 포함하지 않음)
            return;
        }
        if (pkt->keyframe && !r.seg.empty() && pts - r.seg.front()->pts_steady_ns >= p_.segment_ns)
            emit(SegmentEnd::Continues, pts, false);   // 이 키프레임이 다음 조각의 첫 패킷 → end(k) == start(k+1)
        // 키프레임이 오지 않아 자를 곳이 없다(인코더 이상): 조각이 끝없이 자라지 않게 3 × 조각 길이에서 Interrupted 로 닫는다.
        // Interrupted 는 run 의 마지막 조각이다(계약: Continues 가 아닌 조각 뒤에 같은 run 의 index 는 없다) → run 을 여기서
        // 끝내고, 체류는 열린 채로 둔다. 다음 키프레임에서 새 run(index 0)이 시작한다 — 그때까지의 패킷은 버린다.
        if (!r.seg.empty() && pts - r.seg.front()->pts_steady_ns >= 3 * p_.segment_ns) {
            spdlog::warn("clip stay: run {} had no keyframe for {:.0f}s -> segment closed as interrupted, a new run starts at "
                         "the next keyframe", r.id, (pts - r.seg.front()->pts_steady_ns) / 1e9);
            emit(SegmentEnd::Interrupted, pts, true);
            r.id = r.instance_id + "-r" + std::to_string(next_run_seq_++);
            r.next_index = 0;
            r.restart = true;
            r.last_pts = pts;
            return;
        }
        if (r.seg.empty()) {
            if (!pkt->keyframe) return;   // 조각은 키프레임으로 시작한다(링 조각·자르기는 키프레임. 키프레임 없이 닫힌 뒤에는 기다린다)
            if (r.restart) {              // 키프레임 없이 닫힌 뒤의 새 run: 시간축 기준을 여기로 옮긴다
                // 끝을 기다리던 중인데 첫 키프레임이 정확히 끝 시각(until_ns)에 왔다: 꼬리는 [.., 끝 + POST) 라 이 프레임에
                // 걸친 체류가 없다(아래 tails 정리·lastStayClosed 와 같은 배타 기준). 그대로 두면 finishRun 의 포함 비교
                // (<= until_ns)가 이 한 프레임을 episode_ids 없는 RunEnd 로 내보낸다 → 조각 없이 끝낸다.
                // 이 run id 는 아직 세지 않았으므로(runs 는 바로 아래에서 센다) 통계는 건드리지 않는다.
                if (r.closing && pts >= r.until_ns) {
                    spdlog::info("clip stay: run {} dropped at its first keyframe (nothing left to cover, no segment sent)", r.id);
                    run_.reset();
                    return;
                }
                r.restart = false;
                r.base_ns = pts;
                r.seg_truncated = true;   // 체류의 앞부분은 앞 run 에 있다
                for (auto& s : stays_)    // 기다리는 동안 합류한 체류는 여기부터 담긴다(앞 run 에 있던 체류는 그대로)
                    if (s.run_from_ns == kNoFrameYet) s.run_from_ns = pts;
                ++st_.runs;
                spdlog::info("clip stay: run {} started at the first keyframe after the gap", r.id);
            }
            for (const auto& s : stays_)
                if (!s.capped) r.seg_episodes.push_back(s.id);
            // 끝난 체류: 끝 + POST 가 이 조각에 걸치면 여기에도 적는다(체류는 ENDED + POST 까지 열린 것으로 본다)
            r.tails.erase(std::remove_if(r.tails.begin(), r.tails.end(),
                                         [&](const auto& t) { return t.second <= pts; }), r.tails.end());
            for (const auto& t : r.tails) r.seg_episodes.push_back(t.first);
        }
        r.seg.push_back(pkt);
        r.last_pts = pts;
    }

    // 마지막 프레임 + 1 프레임 길이. duration 을 모르면 잘려 나갈 다음 패킷의 시각, 그것도 없으면 직전 프레임 간격.
    std::uint64_t StayRecorder::lastFrameEnd(std::size_t keep) const {
        const auto& seg = run_->seg;
        if (keep == 0 || keep > seg.size()) return 0;
        const auto& last = *seg[keep - 1];
        if (last.duration_ns > 0) return last.pts_steady_ns + last.duration_ns;
        if (keep < seg.size()) return seg[keep]->pts_steady_ns;
        if (keep >= 2) return last.pts_steady_ns + (last.pts_steady_ns - seg[keep - 2]->pts_steady_ns);
        return last.pts_steady_ns;   // 프레임 하나뿐이고 길이도 모름 → emit 이 시작 + 1 ms 로 올린다
    }

    bool StayRecorder::coveredToEnd() const {
        if (!run_ || !run_->closing || run_->seg.empty()) return false;
        const auto& b = *run_->seg.back();
        return b.pts_steady_ns + b.duration_ns >= run_->until_ns;
    }

    void StayRecorder::finishRun() {
        Run& r = *run_;
        if (!r.seg.empty()) {
            // 끝 시각까지만. 끝 시각이 열린 조각보다 앞이면(이미 보낸 조각 안) 첫 GOP 만 남긴다 — 앞 조각이 Continues 로
            // 나갔으므로 run 을 닫는 조각이 하나는 있어야 한다.
            std::size_t keep = 0;
            while (keep < r.seg.size() && r.seg[keep]->pts_steady_ns <= r.until_ns) ++keep;
            if (keep == 0) {
                keep = 1;
                while (keep < r.seg.size() && !r.seg[keep]->keyframe) ++keep;
            }
            const std::uint64_t end_ns = lastFrameEnd(keep);
            r.seg.resize(keep);
            emit(SegmentEnd::RunEnd, end_ns, false);
        }
        spdlog::info("clip stay: run {} ended ({} segment(s))", r.id, r.next_index);
        run_.reset();
    }

    void StayRecorder::lastStayClosed() {
        Run& r = *run_;
        // 이 run 이 덮을 구간이 없으면 조각 없이 버린다. finishRun 으로 가면 덮지 않는 체류(이 run 보다 앞에서 끝났거나 앞
        // run 이 이미 끝까지 덮은 체류)를 episode_ids 에 적은 1-GOP RunEnd 조각이 나간다.
        //   until_ns = 끝난·capped 체류를 덮으려면 받아야 하는 마지막 시각. 키프레임 없이 닫힌 뒤에도 지우지 않는다 —
        //   앞 run 의 체류가 남긴 값이 새 run 의 첫 패킷보다 뒤이면(POST 꼬리가 틈을 넘김) 새 run 이 그 꼬리를 덮는다.
        //   - 조각을 아직 내보내지 않았고(next_index 0) until_ns <= base_ns: 이 run 의 첫 패킷 뒤로 덮을 것이 없다.
        //     (until_ns == 0 만 보면 안 된다: 키프레임 없이 닫힌 뒤의 새 run 에는 앞 run 의 until_ns 가 남아 있다.)
        //   - 키프레임을 기다리는 중(restart — 담은 프레임 없음, last_pts = 앞 run 을 닫은 시각): until_ns 가 그 시각을
        //     넘지 않으면 버린다. 넘으면 기다린다 — 꼬리 안에 키프레임이 오면 그 꼬리만 적은 run 이 되고, 아니면
        //     until_ns 를 넘는 첫 패킷(또는 정확히 until_ns 에 온 첫 키프레임)에서 조각 없이 끝난다(append).
        //   이미 Continues 조각이 나간 run 은 닫는 조각이 있어야 하므로 버리지 않는다.
        const bool no_span = r.restart ? r.until_ns <= r.last_pts : (r.next_index == 0 && r.until_ns <= r.base_ns);
        if (no_span) {
            spdlog::info("clip stay: run {} discarded ({} packets, no stay to cover, no segment sent)", r.id, r.seg.size());
            if (!r.restart) --st_.runs;   // 버린 run 은 세지 않는다(runs = 조각을 낸 run). restart 대기 중인 run id 는 아직 세지 않았다
            run_.reset();
            return;
        }
        r.closing = true;
        // ENDED 는 늦게 온다(떠남 확정·F2 보류·소멸 판정) → 대개 끝 시각의 패킷이 이미 있다
        if (r.last_pts > r.until_ns) finishRun();
    }

    void StayRecorder::interruptRun(const char* why) {
        if (!run_) return;
        if (coveredToEnd()) {   // 끝까지 받았다 → 잘린 것이 아니다
            finishRun();
        } else {
            Run& r = *run_;
            emit(SegmentEnd::Interrupted, lastFrameEnd(r.seg.size()), true);
            spdlog::info("clip stay: run {} interrupted ({}) after {} segment(s)", r.id, why, r.next_index);
            run_.reset();
        }
        // 그때 열려 있던 체류: 끊기기 전까지는 조각에 있다 → 뒤늦게 오는 ENDED 도 "덮임". 단 조각에 한 프레임이라도
        // 담긴 체류만이다 — 처음 담은 run 의 첫 패킷(run_from_ns)을 같이 기억해 ENDED 에서 같은 규칙으로 잰다.
        // 키프레임을 기다리는 run 에 합류해 한 프레임도 담기지 않은 체류(kNoFrameYet)는 기억하지 않는다
        // → 그 ENDED 는 모르는 체류로 false(자기 클립).
        for (auto it = stays_.begin(); it != stays_.end();) {
            if (it->capped) { ++it; continue; }
            if (it->run_from_ns != kNoFrameYet) interrupted_.emplace_back(std::move(it->id), it->run_from_ns);
            it = stays_.erase(it);
        }
        while (interrupted_.size() > kInterruptedKeep) interrupted_.pop_front();
    }

    bool StayRecorder::onStayStarted(const StayStart& s) {
        std::lock_guard<std::mutex> lk(m_);
        if (s.episode_id.empty()) return false;
        if (const auto it = std::find_if(stays_.begin(), stays_.end(), [&](const Stay& x) { return x.id == s.episode_id; });
            it != stays_.end())
            return !it->capped;   // 같은 체류의 STARTED 가 다시 옴 — 상태를 바꾸지 않는다
        // 추적 상한이 찼다: ENDED 를 잃은 capped 체류가 자리를 차지하고 있으면 가장 오래된 것부터 내보낸다(stays_ 는 수용 순서).
        // capped 체류는 이미 조각에 적히지 않으므로 잊어도 녹화는 달라지지 않는다 — 뒤늦은 ENDED 는 모르는 체류로 false(자기 클립).
        if (stays_.size() >= p_.max_stays) {
            const auto old = std::find_if(stays_.begin(), stays_.end(), [](const Stay& x) { return x.capped; });
            if (old != stays_.end()) {
                spdlog::warn("clip stay: {} stays tracked -> forgetting {} (capped, its ENDED never came)", stays_.size(), old->id);
                stays_.erase(old);
                ++st_.stays_evicted;
            }
        }
        if (stays_.size() >= p_.max_stays || openCount() >= p_.max_open_stays) {
            ++st_.stays_rejected;
            spdlog::warn("clip stay: {} stays open ({} tracked) -> {} is not covered by segments (its ENDED keeps its own clip)",
                         openCount(), stays_.size(), s.episode_id);
            return false;
        }
        if (!run_) {
            const std::uint64_t target = s.start_ns > p_.pre_ns ? s.start_ns - p_.pre_ns : 0;
            ClipRing::Slice sl = ring_from_ ? ring_from_(target) : ClipRing::Slice{};
            if (sl.packets.empty() || !sl.packets.front()->keyframe) {
                ++st_.stays_rejected;
                spdlog::warn("clip stay: ring empty -> no recording for {}", s.episode_id);
                return false;
            }
            // 늦은 STARTED 가 이미 체류당 상한을 넘었다(링의 첫 패킷이 상한 시각 뒤): run 을 열어도 첫 패킷에서 capped 가 되어
            // 조각 없이 바로 끝난다 → run 을 만들지 않고 거절한다(runs·stays_covered 에 세지 않는다. ENDED 는 모르는 체류로 false).
            if (sl.packets.front()->pts_steady_ns > s.start_ns + p_.max_stay_ns) {
                ++st_.stays_rejected;
                spdlog::warn("clip stay: {} is already past the per-stay limit ({:.0f}s) -> no recording (its ENDED keeps its "
                             "own clip)", s.episode_id, p_.max_stay_ns / 1e9);
                return false;
            }
            Run r;
            r.instance_id = s.instance_id;
            r.id = s.instance_id + "-r" + std::to_string(next_run_seq_++);
            r.base_ns = sl.packets.front()->pts_steady_ns;
            r.stamp_ts_ns = s.stamp_ts_ns;
            r.stamp_wall_ms = s.stamp_wall_ms;
            r.seg_truncated = sl.truncated;
            run_ = std::move(r);
            ++st_.runs;
            stays_.push_back({s.episode_id, s.start_ns, false, run_->base_ns});
            spdlog::info("clip stay: run {} started for {} ({:.1f}s before the stay start{})", run_->id, s.episode_id,
                         (static_cast<double>(s.start_ns) - static_cast<double>(run_->base_ns)) / 1e9,
                         sl.truncated ? ", ring shorter than PRE -> truncated" : "");
            // 링에 이미 있는 구간(체류 시작 − PRE ~ 지금)을 같은 규칙으로 흘려 넣는다 — 조각 길이를 넘으면 여기서도 자른다
            for (const auto& pk : sl.packets) {
                if (!run_) break;   // 상한이 조각 길이보다 짧은 설정 등으로 흘려 넣는 중에 run 이 끝남
                append(pk);
            }
        } else {
            // 늦은 STARTED 가 이미 체류당 상한을 넘었다(run 의 마지막 패킷이 상한 시각 뒤): 합류시켜도 다음 패킷에서 capped 가 될
            // 뿐이고, 그 사이 closing 이 풀려 다 받은 run 이 INTERRUPTED 로 나갈 수 있다 → 위의 !run_ 분기와 같이 거절한다
            // (다시 시작해 키프레임을 기다리는 run 의 last_pts 는 앞 run 을 닫은 시각이라, 그 사이에 상한을 넘긴 STARTED 는
            // 여기를 지나 합류할 수 있다 — 잃는 것은 없고 첫 패킷에서 capped 가 된다.)
            if (run_->last_pts > s.start_ns + p_.max_stay_ns) {
                ++st_.stays_rejected;
                spdlog::warn("clip stay: {} is already past the per-stay limit ({:.0f}s) -> not added to run {} (its ENDED keeps "
                             "its own clip)", s.episode_id, p_.max_stay_ns / 1e9, run_->id);
                return false;
            }
            // 열린 run 에 합류. 끝을 기다리던 중이면 다시 이어 간다.
            run_->closing = false;
            stays_.push_back({s.episode_id, s.start_ns, false, run_->restart ? kNoFrameYet : run_->base_ns});
            if (!run_->seg.empty() &&
                std::find(run_->seg_episodes.begin(), run_->seg_episodes.end(), s.episode_id) == run_->seg_episodes.end())
                run_->seg_episodes.push_back(s.episode_id);
            spdlog::debug("clip stay: {} joins run {} ({} open)", s.episode_id, run_->id, openCount());
        }
        ++st_.stays_covered;
        return true;
    }

    bool StayRecorder::onStayEnded(const std::string& episode_id, std::uint64_t end_ns) {
        std::lock_guard<std::mutex> lk(m_);
        const auto it = std::find_if(stays_.begin(), stays_.end(), [&](const Stay& x) { return x.id == episode_id; });
        if (it == stays_.end()) {
            const auto in = std::find_if(interrupted_.begin(), interrupted_.end(),
                                         [&](const auto& x) { return x.first == episode_id; });
            if (in != interrupted_.end()) {
                // 중단된 run 의 체류도 아래와 같은 규칙: 끝 + POST 가 그 체류를 처음 담은 run 의 첫 패킷보다 앞이면
                // 조각에 한 프레임도 없다(run 이 닫혔어도 덮이지 않은 것은 덮이지 않은 것이다)
                const bool before_run = end_ns + p_.post_ns <= in->second;
                interrupted_.erase(in);
                if (before_run) {
                    ++st_.ended_uncovered;
                    spdlog::info("clip stay: {} ended before its interrupted run begins -> not covered (its ENDED keeps its "
                                 "own clip)", episode_id);
                    return false;
                }
                ++st_.ended_covered;
                return true;
            }
            ++st_.ended_uncovered;
            return false;
        }
        if (it->capped) {
            stays_.erase(it);
            ++st_.ended_uncovered;
            return false;
        }
        // 체류의 끝 + POST 가 run 의 첫 패킷보다 앞: 이 run 은 그 체류를 한 프레임도 담지 않았다(STARTED 가 링이 닿는
        // 범위보다 늦게 수용됨) → 덮이지 않은 것이다. ENDED 가 자기 클립을 요청한다.
        // 기준은 그 체류를 처음 담은 run 의 첫 패킷(run_from_ns)이다 — 지금 run 의 base_ns 가 아니다. 키프레임 없이 닫힌
        // 뒤의 새 run 은 base_ns 가 뒤로 옮겨지므로, 앞 run 이 덮은 체류의 늦은 ENDED 를 base_ns 로 재면 "덮이지 않음"이 된다.
        const bool before_run = run_ && (it->run_from_ns == kNoFrameYet || end_ns + p_.post_ns <= it->run_from_ns);
        stays_.erase(it);
        if (before_run) {
            ++st_.ended_uncovered;
            // 덮지 않는다고 답한 체류를 열린 조각에 적은 채 내보내지 않는다(run 을 연 조각·합류한 조각·키프레임 없이 닫힌
            // 뒤의 새 run 의 조각 어디에 적혔든 지금 열린 조각에서 뺀다). 이미 나간 조각은 그대로다. 꼬리(tails)에는
            // 넣지 않으므로 다음 조각에도 적히지 않는다. 다른 체류가 없던 조각이면 episode_ids 가 빈 채로 나갈 수 있다(헤더 주석).
            auto& listed = run_->seg_episodes;
            listed.erase(std::remove(listed.begin(), listed.end(), episode_id), listed.end());
            spdlog::info("clip stay: {} ended before run {} begins -> not covered (its ENDED keeps its own clip)", episode_id,
                         run_->id);
            if (openCount() == 0) lastStayClosed();
            return false;
        }
        ++st_.ended_covered;
        if (run_) {
            Run& r = *run_;
            r.until_ns = std::max(r.until_ns, end_ns + p_.post_ns);
            r.tails.emplace_back(episode_id, end_ns + p_.post_ns);   // POST 꼬리가 걸친 다음 조각에도 적는다
            if (openCount() == 0) lastStayClosed();
        }
        return true;
    }

    void StayRecorder::onPacket(const PacketPtr& pkt) {
        if (!pkt) return;
        std::lock_guard<std::mutex> lk(m_);
        if (run_) append(pkt);
    }

    void StayRecorder::tick(std::uint64_t now_steady_ns) {
        std::lock_guard<std::mutex> lk(m_);
        if (!run_ || !run_->closing) return;
        if (now_steady_ns > run_->until_ns + p_.stall_timeout_ns) {
            if (!coveredToEnd())
                spdlog::warn("clip stay: run {} stalled (no packets up to its end) -> closing with {} packets", run_->id,
                             run_->seg.size());
            interruptRun("stalled");
        }
    }

    void StayRecorder::flush() {
        std::lock_guard<std::mutex> lk(m_);
        interruptRun("shutdown");
    }

    void StayRecorder::onInputRestart() {
        std::lock_guard<std::mutex> lk(m_);
        interruptRun("input restart");
    }

    StayRecorder::Stats StayRecorder::stats() const {
        std::lock_guard<std::mutex> lk(m_);
        Stats s = st_;
        s.open_stays = openCount();
        s.run_open = run_.has_value();
        s.segment_packets = run_ ? run_->seg.size() : 0;
        return s;
    }

}
