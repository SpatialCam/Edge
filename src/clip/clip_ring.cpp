#include "clip/clip_ring.hpp"

#include <algorithm>

namespace edge::clip {

    ClipRing::ClipRing(Params p) : p_(p) {}

    void ClipRing::popFront() {
        bytes_ -= q_.front()->data.size();
        q_.pop_front();
        ++evicted_;
    }

    void ClipRing::push(PacketPtr p) {
        if (!p) return;
        // 링 맨 앞은 항상 키프레임: 빈 링에 들어오는 delta 프레임은 시작점이 될 수 없어 받지 않는다
        // (기동 직후 첫 IDR 전 / 상한 초과로 GOP 앞부분이 빠진 직후).
        if (q_.empty() && !p->keyframe) {
            ++evicted_;
            return;
        }
        bytes_ += p->data.size();
        q_.push_back(std::move(p));

        const std::uint64_t newest = q_.back()->pts_steady_ns;
        // 마지막 패킷은 절대 버리지 않는다(size() > 1) — 방금 넣은 것까지 지우면 링이 빈다.
        while (q_.size() > 1 &&
               ((newest > q_.front()->pts_steady_ns &&
                 newest - q_.front()->pts_steady_ns > p_.window_ns) ||
                bytes_ > p_.max_bytes)) {
            popFront();
            // 앞 GOP 의 키프레임이 빠졌으면 남은 delta 프레임은 시작점이 될 수 없다 → 같이 버림
            while (!q_.empty() && !q_.front()->keyframe) popFront();
                }
    }

    ClipRing::Slice ClipRing::from(std::uint64_t target_ns) const {
        Slice s;
        if (q_.empty()) return s;

        // target 이하 마지막 키프레임. 링은 PTS 오름차순(인코더 bframes=0 → 표시순 = 디코딩순).
        std::size_t start = q_.size();
        for (std::size_t i = 0; i < q_.size(); ++i) {
            if (q_[i]->pts_steady_ns > target_ns) break;
            if (q_[i]->keyframe) start = i;
        }
        if (start == q_.size()) {
            // target 이전 키프레임이 없음 → 첫 키프레임부터(링 맨 앞은 항상 키프레임)
            start = 0;
            s.truncated = q_.front()->pts_steady_ns > target_ns;
        }
        s.packets.assign(q_.begin() + static_cast<std::ptrdiff_t>(start), q_.end());
        return s;
    }

}