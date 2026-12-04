#include "clip/clip_recorder.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstdint>
#include <utility>

namespace edge::clip {

    ClipRecorder::ClipRecorder(Params p, Sink sink)
        : p_(p), sink_(std::move(sink)), ring_(p.ring) {}

    void ClipRecorder::complete(Session& s, bool truncated, std::vector<RawClip>& out) {
        // 병합 대기(끝 + tol) 동안 받은 패킷은 끝 뒤로 잘라낸다 — 클립 = [시작, 끝]
        bool past_end = false;   // 끝을 넘은 패킷을 이미 받았다 = 끝까지의 패킷은 다 있다
        while (s.clip.packets.size() > 1 && s.clip.packets.back()->pts_steady_ns > s.until_ns) {
            s.clip.packets.pop_back();
            past_end = true;
        }
        // 병합 대기 중에 닫히는 경우(flush·EOS·입력 재시작·stall)에도 내용이 끝까지 있으면 잘린 클립이 아니다.
        // 기준: 끝을 넘은 패킷을 봤거나(정상 마감과 같은 패킷 목록), 마지막 패킷의 표시 구간이 끝에 닿았다
        // (PTS + duration >= 끝 — 빠진 것은 많아야 PTS == 끝인 한 프레임, 시간으로는 [시작, 끝) 전부).
        // duration 을 모르는 패킷(0)은 PTS 만으로 본다 → 끝 직전 프레임에서 닫히면 보수적으로 truncated.
        // 시작 쪽이 모자란 것(링이 PRE 보다 짧음, s.clip.truncated)은 그대로 둔다.
        const bool covered = past_end || (!s.clip.packets.empty() && s.clip.end_ns() >= s.until_ns);
        s.clip.truncated = s.clip.truncated || (truncated && !covered);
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
        onPacket(std::make_shared<const capture::EncodedPacket>(std::move(pkt)));
    }

    ClipRing::Slice ClipRecorder::ringFrom(std::uint64_t target_ns) const {
        std::lock_guard<std::mutex> lk(m_);
        return ring_.from(target_ns);
    }

    void ClipRecorder::onPacket(PacketPtr sp) {
        if (!sp) return;
        std::vector<RawClip> done;
        {
            std::lock_guard<std::mutex> lk(m_);
            ring_.push(sp);
            const std::uint64_t hold = p_.merge ? p_.merge_tol_ns : 0;   // 병합 대기
            for (auto it = open_.begin(); it != open_.end();) {
                if (sp->pts_steady_ns <= it->until_ns + hold) {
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
            const std::uint64_t judged = std::max(req.event_ts_ns, req.judged_ts_ns);
            const std::uint64_t until = judged + (req.post_ns ? *req.post_ns : p_.post_ns);
            const std::uint64_t hold = p_.merge ? p_.merge_tol_ns : 0;
            if (p_.merge) {
                // 같은 id 재요청: 이미 열린 클립(대표든 extra 든)에 있으면 아무것도 하지 않는다. 상한·판정 차·트랙 검사보다
                // 먼저, 모든 열린 세션을 본다 — 아니면 상한이 찬 세션의 재요청이 새 세션(같은 id 의 두 번째 클립)을 열거나
                // 다른 세션에 extra 로 붙는다. 합쳐진 것이 아니므로 merged 가 아니라 duplicate 로 센다.
                for (const auto& s : open_) {
                    if (req.event_id == s.clip.req.event_id ||
                        std::find(s.clip.extra_event_ids.begin(), s.clip.extra_event_ids.end(), req.event_id) !=
                            s.clip.extra_event_ids.end()) {
                        ++st_.duplicate;
                        spdlog::debug("clip: {} requested again while its clip is open -> ignored", req.event_id);
                        return true;
                    }
                }
            }
            if (p_.merge && ring_.newest_ns() <= until + hold) {
                auto diff = [](std::uint64_t a, std::uint64_t b) { return a > b ? a - b : b - a; };
                // 세션에 든 요청 중 이 요청과 판정 시각이 가장 가까운 것과의 차
                const auto nearest = [&](const Session& s) {
                    std::uint64_t best = UINT64_MAX;
                    for (const std::uint64_t j : s.judged) best = std::min(best, diff(j, judged));
                    return best;
                };
                // 이 요청이 붙을 수 있는 세션인가: extra 상한, 가장 가까운 판정과의 차 ≤ tol, 합친 뒤 판정 폭 ≤ 상한, S3.
                const auto qualifies = [&](const Session& s) {
                    if (s.clip.extra_event_ids.size() >= p_.merge_max_extra) return false;
                    if (s.judged.empty() || nearest(s) > p_.merge_tol_ns) return false;
                    const auto mm = std::minmax_element(s.judged.begin(), s.judged.end());
                    if (std::max(*mm.second, judged) - std::min(*mm.first, judged) > p_.merge_max_span_ns) return false;
                    // S3: 다른 트랙(둘 다 앎)이고 둘 다 keyframe 이 있으면 합치지 않는다 — 합치면 extra 가 되는 쪽의
                    // 사진(다른 사람)이 버려진다. 한쪽만 있으면 아래에서 있는 쪽이 대표가 된다.
                    // track_id < 0(모름)이면 이 규칙을 건너뛴다(옛 규칙 = 합침). 실제 요청에는 생기지 않는다:
                    // 클립 대상 이벤트(Fall·Loitering·Transit·UnknownDetected)는 모두 Event::fall/loitering/transit/
                    // unknown 팩토리로 만들고, 넘기는 id 는 트래커 id(ObjectTracker::next_id_, 0 부터 증가)이거나 그 id 를
                    // 키로 쓰는 state_/pending_unknown_ 의 키다(12-04 호출처 전수 확인). −1 은 ClipRequest 를 직접 만드는
                    // 코드(자가 검증, 앞으로 생길 다른 호출처)를 위한 값이고, main 은 그런 요청이 오면 1 회 warn 한다.
                    if (req.track_id >= 0 && s.clip.req.track_id >= 0 && req.track_id != s.clip.req.track_id &&
                        !req.keyframe_jpeg.empty() && !s.clip.req.keyframe_jpeg.empty()) {
                        spdlog::debug("clip: {} (trk {}) not merged into {} (trk {}): different tracks, both have a keyframe",
                                      req.event_id, req.track_id, s.clip.req.event_id, s.clip.req.track_id);
                        return false;
                    }
                    return true;
                };
                // 고르는 순서(사용자 결정 12-04): 자기 keyframe 이 없는 요청은 같은 트랙의 세션(대표의 트랙 = 요청의 트랙,
                // 둘 다 앎)이 있으면 그쪽에 붙는다 — 그 사람의 클립·사진에 그 사람의 이벤트가 모이게(나가는 EXITED 가
                // 옆 사람 클립에 붙지 않게). 없으면 지금처럼 붙을 수 있는 첫 세션. keyframe 이 있는 요청은 S3 가 이미
                // 다른 트랙의 keyframe 세션을 막으므로 첫 세션 그대로.
                Session* pick = nullptr;
                if (req.keyframe_jpeg.empty() && req.track_id >= 0) {
                    for (auto& s : open_) {
                        if (s.clip.req.track_id == req.track_id && qualifies(s)) {
                            pick = &s;
                            break;
                        }
                    }
                }
                if (!pick) {
                    for (auto& s : open_) {
                        if (qualifies(s)) {
                            pick = &s;
                            break;
                        }
                    }
                }
                if (pick) {
                    Session& s = *pick;
                    // 합집합 시작: 더 이른 시작이면 링에서 세션 첫 패킷 앞까지 덧붙인다(키프레임부터 연속)
                    // 로그용: 합치기 전 세션의 요청 시작·끝과의 차(아래에서 target_ns·until_ns 를 바꾸기 전에 계산)
                    const double start_diff_s = (static_cast<double>(target) - static_cast<double>(s.target_ns)) / 1e9;
                    const double end_diff_s = (static_cast<double>(until) - static_cast<double>(s.until_ns)) / 1e9;
                    if (target < s.target_ns && !s.clip.packets.empty()) {
                        const std::uint64_t first = s.clip.packets.front()->pts_steady_ns;
                        // 세션 첫 패킷(키프레임)이 이미 target 이전이면 덧붙일 것이 없다
                        if (first > target) {
                            ClipRing::Slice sl = ring_.from(target);
                            std::vector<PacketPtr> head;
                            for (auto& pk : sl.packets) {
                                if (pk->pts_steady_ns >= first) break;
                                head.push_back(pk);
                            }
                            if (!head.empty()) s.clip.packets.insert(s.clip.packets.begin(), head.begin(), head.end());
                            // 링에 target 이전 키프레임이 더는 없다(링이 짧음·세션이 링보다 오래됨) → 요청한 시작보다 늦게
                            // 시작하는 클립 = 새 세션에서 Slice.truncated 를 받는 것과 같은 표시
                            if (s.clip.packets.front()->pts_steady_ns > target) {
                                s.clip.truncated = true;
                                spdlog::info("clip: {} joins {} but the ring no longer reaches its start -> clip starts "
                                             "{:.1f}s after requested (truncated)",
                                             req.event_id, s.clip.req.event_id,
                                             (s.clip.packets.front()->pts_steady_ns - target) / 1e9);
                            }
                        }
                        s.target_ns = target;
                    }
                    spdlog::debug("clip: {} merged into {} (judged {:.2f}s from the nearest of {}, start {:+.2f}s, end {:+.2f}s)",
                                  req.event_id, s.clip.req.event_id, nearest(s) / 1e9, s.judged.size(), start_diff_s,
                                  end_diff_s);
                    s.judged.push_back(judged);
                    s.until_ns = std::max(s.until_ns, until);
                    // 대표: keyframe 있는 쪽 > priority 큰 쪽 > 먼저 연 쪽
                    const auto rank = [](const ClipRequest& r) {
                        return std::make_pair(r.keyframe_jpeg.empty() ? 0 : 1, r.priority);
                    };
                    if (rank(req) > rank(s.clip.req)) {
                        spdlog::debug("clip: {} becomes the primary of {}'s clip (keyframe/priority)", req.event_id,
                                      s.clip.req.event_id);
                        std::swap(s.clip.req, req);
                    }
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
            s.target_ns = target;
            s.judged.push_back(judged);
            // 이벤트가 늦게 도착해(트랙 소멸 ENDED 는 max_missed_sec 만큼 늦음) 링이 이미 POST 를 넘었으면
            // until 이후 패킷을 잘라내고 즉시 마감 — 다음 패킷을 기다릴 필요가 없다.
            // 병합을 켜면 끝 + tol 까지는 열어 둔다(늦게 온 다른 요청이 붙을 수 있게, 마감 때 끝 뒤를 잘라냄)
            const bool already_past = ring_.newest_ns() > s.until_ns + hold;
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
                if (now_steady_ns > it->until_ns + (p_.merge ? p_.merge_tol_ns : 0) + p_.stall_timeout_ns) {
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