#pragma once

#include "capture/encoded_packet.hpp"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <vector>

namespace edge::clip {

    // 링과 여러 세션이 같은 패킷을 공유한다(클립 구간이 겹쳐도 bytes 복사 없음).
    // 불변(const) — 공유 중 수정되지 않음을 타입으로 보장.
    using PacketPtr = std::shared_ptr<const capture::EncodedPacket>;

    /**
     * 최근 window 만큼의 인코딩 패킷 링 (클립 버퍼).
     *
     * 보관 규칙: 최신 패킷 PTS 기준 window 보다 오래된 것과 바이트 상한 초과분을 앞에서 버린다.
     * 그 결과 맨 앞이 키프레임이 아니면 그 GOP 는 시작점으로 쓸 수 없으므로 함께 버린다
     * → 링의 맨 앞은 항상 키프레임(또는 빈 링). 그래서 실제 보관 길이는 window − (최대 GOP).
     *
     * thread-safe 아님 — ClipRecorder 가 자기 mutex 아래에서만 쓴다.
     */
    class ClipRing {
    public:
        struct Params {
            std::uint64_t window_ns = 17'000'000'000ULL;  // PRE 8 + POST 2 + GOP 1 + 늦은 이벤트 여유 6
            std::size_t max_bytes = 16u << 20;            // 비트레이트 폭주 대비 상한 (정상 ~1.7 MB)
        };

        explicit ClipRing(Params p);

        void push(PacketPtr p);

        struct Slice {
            std::vector<PacketPtr> packets;
            // 요청 시작보다 늦게 시작함(그 이전 키프레임이 링에 없음: 기동 직후/상한 초과/이벤트가 너무 늦음)
            bool truncated = false;
        };
        /**
         * target 이전(이하) 마지막 키프레임부터 링 끝까지.
         * 그런 키프레임이 없으면 링의 첫 키프레임부터 + truncated. 링이 비면 빈 Slice.
         * → 클립은 요청보다 최대 GOP 만큼 길어질 수 있고(정상), 짧아지면 truncated 로 표시.
         */
        Slice from(std::uint64_t target_ns) const;

        std::size_t size() const { return q_.size(); }
        std::size_t bytes() const { return bytes_; }
        bool empty() const { return q_.empty(); }
        std::uint64_t newest_ns() const { return q_.empty() ? 0 : q_.back()->pts_steady_ns; }
        std::uint64_t oldest_ns() const { return q_.empty() ? 0 : q_.front()->pts_steady_ns; }
        std::uint64_t evicted() const { return evicted_; }

        // 전부 비움(evicted 로 세지 않음). 세션이 복사해 간 패킷은 shared_ptr 라 그대로 유효.
        void clear() { q_.clear(); bytes_ = 0; }

    private:
        void popFront();

        Params p_;
        std::deque<PacketPtr> q_;
        std::size_t bytes_ = 0;
        std::uint64_t evicted_ = 0;
    };

}