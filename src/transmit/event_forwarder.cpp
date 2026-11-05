#include "transmit/event_forwarder.hpp"

#include "graph/spatio_temporal_graph.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <exception>
#include <utility>

namespace edge::transmit {

    EventForwarder::EventForwarder(Params params,
                                   common::BoundedQueue<graph::Event>& in,
                                   IEventSender& sender,
                                   IEventStore* store,
                                   Encoder encoder)
        : params_(std::move(params)),
          in_(in),
          sender_(sender),
          store_(store),
          encoder_(std::move(encoder)),
          stamper_(params_.camera_id),
          delay_(params_.backoff_base) {
        // 설정 오류 방어: max < base 면 "×2 후 max 로 자르기" 가 오히려 줄어든다.
        if (params_.backoff_max < params_.backoff_base) params_.backoff_max = params_.backoff_base;
        if (params_.memory_capacity == 0) params_.memory_capacity = 1;
    }

    EventForwarder::~EventForwarder() { stop(); }

    void EventForwarder::start() {
        if (thread_.joinable()) return;
        thread_ = std::thread(&EventForwarder::run, this);
    }

    void EventForwarder::stop() {
        in_.shutdown();   // pop_for 대기를 즉시 깨운다
        if (thread_.joinable()) thread_.join();
    }

    void EventForwarder::run() {
        spdlog::info("worker[transmit] started (store={}, memory_cap={}, backoff={}..{}ms)",
                     store_ ? "on" : "off", params_.memory_capacity,
                     params_.backoff_base.count(), params_.backoff_max.count());
        while (true) {
            try {
                if (!step()) break;
            } catch (const std::exception& e) {
                // 계약상 하위 구성요소는 예외를 안 던진다. 그래도 워커는 죽이지 않고,
                // 같은 예외로 바쁜 루프가 되지 않게 잠깐 쉰다.
                spdlog::error("worker[transmit] step error: {}", e.what());
                std::this_thread::sleep_for(params_.idle_tick);
            }
        }
        spdlog::info("worker[transmit] stopped");
    }

    bool EventForwarder::hasWork() const {
        return !memory_.empty() || (store_ && store_maybe_nonempty_);
    }

    bool EventForwarder::step() {
        // 1) 얼마나 기다릴지: 보낼 게 있고 backoff 가 아니면 0(바로 전송),
        //    backoff 중이면 재시도 시각까지, 할 일이 없으면 idle_tick.
        //    어느 경우든 새 이벤트가 오면 즉시 깬다(cv).
        std::chrono::milliseconds wait{0};
        if (!in_.is_shutdown()) {
            const auto now = Clock::now();
            if (!hasWork()) {
                wait = params_.idle_tick;
            } else if (now < next_attempt_) {
                wait = std::min(std::chrono::ceil<std::chrono::milliseconds>(next_attempt_ - now),
                                params_.idle_tick);
            }
        }

        // 2) 수용 (최대 1건)
        auto ev = in_.pop_for(wait);
        if (ev) {
            accept(*ev);
        } else if (in_.is_shutdown()) {
            finish();   // shutdown + 큐 비었음
            return false;
        }

        // 종료 중엔 남은 이벤트 수용만 (전송은 RPC deadline 만큼 종료를 늦춘다)
        if (in_.is_shutdown()) return true;

        // 3) 배출 (최대 1건). 수용과 1:1 로 번갈아 → 이벤트가 몰려도 배출이 굶지 않고,
        //    backlog 가 길어도 새 이벤트 수용이 늦지 않다.
        migrateMemoryToStore();
        if (Clock::now() >= next_attempt_) sendOne();
        return true;
    }

    void EventForwarder::accept(const graph::Event& ev) {
        // 스탬프는 이벤트당 정확히 1회, 여기서. 이후 재전송은 같은 bytes(같은 event_id).
        const EventStamp st = stamper_.stamp(ev.timestamp_ns);
        std::string rec;
        try {
            rec = encoder_(ev, st);
        } catch (const std::exception& e) {
            ++encode_failed_;
            spdlog::error("transmit: encode failed ({}) | id={} {}", e.what(), st.event_id,
                          graph::describe(ev));
            return;
        }
        ++accepted_;

        // 직렬화에 성공한 이벤트만 알린다 — 메타데이터가 나가지 않을 이벤트의 클립을 만들지 않게.
        if (on_accept_) {
            try {
                on_accept_(ev, st);
            } catch (const std::exception& e) {
                spdlog::error("transmit: accept hook failed ({}) | id={}", e.what(), st.event_id);
            }
        }

        // 메모리에 대기분이 있으면 순서 보존을 위해 뒤에 붙인다(저장소 복구 시 함께 옮겨짐).
        if (store_ && memory_.empty()) {
            if (store_->append(rec) == StoreStatus::Ok) {
                store_maybe_nonempty_ = true;
                return;
            }
            // Error = "결과 모름". 저장됐을 수도 있지만 잃지 않는 쪽(메모리에도 보관)을
            // 택한다 → 중복 가능, 서버가 event_id 로 흡수.
        }
        pushMemory(std::move(rec));
    }

    void EventForwarder::pushMemory(std::string record) {
        if (memory_.size() >= params_.memory_capacity) {
            memory_.pop_front();
            const auto n = ++mem_dropped_;
            if (n == 1 || n % 100 == 0)
                spdlog::warn("transmit: memory buffer full (cap={}) -> dropped oldest (total={})",
                             params_.memory_capacity, n);
        }
        memory_.push_back(std::move(record));
        mem_pending_ = memory_.size();
    }

    void EventForwarder::migrateMemoryToStore() {
        if (!store_ || memory_.empty()) return;
        // 저장소가 죽어 있으면 append 가 바로 Error (재연결은 저장소가 주기 제한).
        std::size_t moved = 0;
        while (!memory_.empty() && store_->append(memory_.front()) == StoreStatus::Ok) {
            memory_.pop_front();
            ++moved;
        }
        if (moved > 0) {
            store_maybe_nonempty_ = true;
            mem_pending_ = memory_.size();
            spdlog::info("transmit: store available -> moved {} event(s) from memory", moved);
        }
    }

    void EventForwarder::sendOne() {
        // 출처 선택: 메모리에 있으면 메모리 먼저(= 저장소를 못 쓰는 상황).
        // 아니면 저장소의 가장 오래된 것.
        bool from_store = false;
        std::string rec;
        if (!memory_.empty()) {
            rec = memory_.front();
        } else if (store_ && store_maybe_nonempty_) {
            PeekResult p = store_->peekOldest();
            if (p.status == StoreStatus::Empty) {
                store_maybe_nonempty_ = false;
                return;
            }
            if (p.status != StoreStatus::Ok) {
                // 저장소가 막 죽었다. backlog 는 저장소에 남아 있고 복구 후 이어 보낸다.
                // 바쁜 루프 방지로 idle_tick 뒤에 다시 본다(서버 backoff 와는 무관).
                next_attempt_ = Clock::now() + params_.idle_tick;
                return;
            }
            rec = std::move(p.record);
            from_store = true;
        } else {
            return;
        }

        const SendResult r = sender_.sendOnce(rec);

        switch (r.outcome) {
        case SendOutcome::Ok: {
            if (from_store) {
                const StoreStatus st = store_->removeOldest(rec);
                if (st == StoreStatus::Mismatch)
                    spdlog::warn("transmit: sent {} but store head changed (trimmed?)", r.event_id);
                else if (st == StoreStatus::Error)
                    spdlog::warn("transmit: sent {} but could not remove it -> may resend "
                                 "(server dedups by event_id)", r.event_id);
            } else {
                memory_.pop_front();
                mem_pending_ = memory_.size();
            }
            const auto n = ++sent_;
            onSent();
            spdlog::debug("transmit: ok id={}", r.event_id);
            if (params_.log_every_sent > 0 && n % params_.log_every_sent == 0) {
                spdlog::info("transmit: sent={}, store_pending={}, memory={}, event_q={}, "
                             "drop_event_q={}",
                             n, store_ ? store_->pendingCount() : 0, memory_.size(),
                             in_.size(), in_.dropped());
            }
            break;
        }
        case SendOutcome::Transient:
            onTransient(r);
            break;
        case SendOutcome::Permanent:
            // 서버가 거부 → 같은 bytes 로 재시도해도 같다. 막고 있으면 뒤 이벤트가 전부
            // 멈추므로(head-of-line blocking) 빼내고 다음으로 진행한다. backoff 는 안 건다.
            spdlog::error("transmit: rejected id={} ({})", r.event_id, r.detail);
            if (from_store) {
                const StoreStatus st = store_->deadLetterOldest(rec);
                if (st == StoreStatus::Ok) ++dead_;
                else if (st == StoreStatus::Error)
                    spdlog::warn("transmit: could not dead-letter {} -> will retry", r.event_id);
            } else {
                memory_.pop_front();
                mem_pending_ = memory_.size();
                ++rejected_;
            }
            break;
        }
    }

    void EventForwarder::onSent() {
        delay_ = params_.backoff_base;
        next_attempt_ = Clock::time_point{};
        if (server_down_) {
            server_down_ = false;
            spdlog::info("transmit: server reachable again -> draining (store_pending={}, "
                         "memory={})",
                         store_ ? store_->pendingCount() : 0, memory_.size());
        }
    }

    void EventForwarder::onTransient(const SendResult& r) {
        ++transient_;
        next_attempt_ = Clock::now() + delay_;
        if (!server_down_) {
            server_down_ = true;
            spdlog::warn("transmit: server unavailable ({}) -> keeping events, retry with "
                         "backoff {}..{}ms",
                         r.detail, params_.backoff_base.count(), params_.backoff_max.count());
        } else {
            spdlog::debug("transmit: retry failed ({}), next in {}ms", r.detail, delay_.count());
        }
        delay_ = std::min(delay_ * 2, params_.backoff_max);
    }

    void EventForwarder::finish() {
        migrateMemoryToStore();
        if (!memory_.empty()) {
            spdlog::error("transmit: {} event(s) held only in memory are lost at shutdown "
                          "(store {})",
                          memory_.size(), store_ ? "unavailable" : "disabled");
        }
        const Stats s = stats();
        spdlog::info("transmit: totals accepted={}, sent={}, transient_failures={}, "
                     "dead_lettered={}, rejected_dropped={}, memory_dropped={}, "
                     "encode_failed={}, store_pending={}",
                     s.accepted, s.sent, s.transient_failures, s.dead_lettered,
                     s.rejected_dropped, s.memory_dropped, s.encode_failed,
                     store_ ? store_->pendingCount() : 0);
    }

    EventForwarder::Stats EventForwarder::stats() const {
        Stats s;
        s.accepted = accepted_.load();
        s.sent = sent_.load();
        s.transient_failures = transient_.load();
        s.dead_lettered = dead_.load();
        s.rejected_dropped = rejected_.load();
        s.memory_dropped = mem_dropped_.load();
        s.encode_failed = encode_failed_.load();
        s.memory_pending = mem_pending_.load();
        return s;
    }

}