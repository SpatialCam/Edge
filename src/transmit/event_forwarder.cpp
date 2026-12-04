#include "transmit/event_forwarder.hpp"

#include "graph/spatio_temporal_graph.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstdint>
#include <exception>
#include <functional>
#include <utility>
#include <vector>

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
        // 인증 상태: 공유 객체가 있으면 그것(클립 업로더와 함께 보류/해제), 없으면 자기 것. 하한·max 보정은 AuthGate 가.
        if (params_.auth_gate) {
            gate_ = params_.auth_gate;
        } else {
            own_gate_ = std::make_unique<AuthGate>(
                AuthGate::Params{params_.auth_backoff_base, params_.auth_backoff_max, params_.auth_log_every});
            gate_ = own_gate_.get();
        }
        lat_us_.reserve(std::max<std::size_t>(params_.rpc_latency_window, 1));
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
        const EventStamp st = stamper_.stamp(ev.timestamp_ns, ev.judgedNs());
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
        // 인증 거부 보류 중(이 워커든 클립 업로더든): 재시도 시각까지 보내지 않는다.
        if (const auto hold = gate_->holdUntil(Clock::now())) {
            next_attempt_ = *hold;
            return;
        }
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

        const auto t0 = Clock::now();
        const SendResult r = sender_.sendOnce(rec);
        const auto rpc_time = Clock::now() - t0;

        // 큰 레코드 안전망: 조건을 채우면 이 레코드만 내보내고 다음으로(backoff 없음 — 서버는 응답하고 있다).
        if (checkBigRecord(rec, from_store, r)) return;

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
            recordLatency(rpc_time);
            onSent();
            spdlog::debug("transmit: ok id={}", r.event_id);
            if (params_.log_every_sent > 0 && n % params_.log_every_sent == 0) {
                const LatencySummary l = rpcLatency();
                spdlog::info("transmit: sent={}, store_pending={}, memory={}, event_q={}, "
                             "drop_event_q={}, rpc p50={:.1f}ms p95={:.1f}ms max={:.1f}ms (last {})",
                             n, store_ ? store_->pendingCount() : 0, memory_.size(),
                             in_.size(), in_.dropped(), l.p50_ms, l.p95_ms, l.max_ms, l.count);
            }
            break;
        }
        case SendOutcome::Transient:
            onTransient(r);
            break;
        case SendOutcome::Unauthorized:
            // 레코드는 그대로(저장소/메모리 head). 같은 레코드부터 auth backoff 뒤 재시도.
            onUnauthorized(r);
            break;
        case SendOutcome::Permanent:
            // 서버가 거부 → 같은 bytes 로 재시도해도 같다. 막고 있으면 뒤 이벤트가 전부
            // 멈추므로(head-of-line blocking) 빼내고 다음으로 진행한다. backoff 는 안 건다.
            // PERMISSION_DENIED·INVALID_ARGUMENT·ack=false 는 서버 interceptor 의 인증을 통과해야 나온다
            // → 인증 보류 해제 신호. nginx 가 만들 수 있는 UNKNOWN/INTERNAL 은 해제하지 않는다.
            spdlog::error("transmit: rejected id={} ({})", r.event_id, r.detail);
            if (r.server_authenticated) onServerAccepted();
            // dead-letter 로 못 옮겼으면(저장소 오류: 연결 끊김·EVAL 실패·OOM) 레코드가 그대로 맨 앞에 있다. backoff 가
            // 없으면 같은 레코드를 쉬지 않고 다시 보내게 된다(RPC + 거부 로그 반복) → idle_tick 뒤에 다시 본다.
            if (!discardHead(rec, from_store, r.event_id)) next_attempt_ = Clock::now() + params_.idle_tick;
            break;
        }
    }

    bool EventForwarder::checkBigRecord(const std::string& rec, bool from_store, const SendResult& r) {
        const bool counts = r.outcome == SendOutcome::Transient && r.resource_exhausted &&
                            params_.big_record_bytes > 0 && rec.size() > params_.big_record_bytes;
        if (!counts) {
            exhausted_streak_ = 0;   // 다른 결과, 또는 작은 레코드(= 과부하로 보고 계속 재시도)
            return false;
        }
        // 같은 레코드인가: bytes 를 들고 있지 않고 크기 + 해시로 본다(레코드가 수 MB 일 수 있다).
        // 다른 레코드면(맨 앞이 바뀜 — 용량 초과로 밀려남 등) 앞 레코드의 횟수를 이어 세지 않고 이 레코드의 1 번째로 시작한다.
        const std::size_t h = std::hash<std::string>{}(rec);
        const bool same = exhausted_streak_ > 0 && exhausted_size_ == rec.size() && exhausted_hash_ == h;
        exhausted_size_ = rec.size();
        exhausted_hash_ = h;
        exhausted_streak_ = same ? exhausted_streak_ + 1 : 1;
        if (exhausted_streak_ < std::max(1, params_.big_record_max_exhausted)) return false;

        spdlog::warn("transmit: id={} is {} bytes (> {}) and got RESOURCE_EXHAUSTED {} times in a row ({}) -> {} "
                     "(larger than the server's receive limit?), continuing with the next event",
                     r.event_id, rec.size(), params_.big_record_bytes, exhausted_streak_, r.detail,
                     from_store ? "moving it to dead-letter" : "dropping it (memory mode)");
        // 저장소 Error 면 레코드가 그대로 맨 앞에 있다 → 횟수를 유지하고 보통 Transient 처럼 backoff 뒤 다시 본다
        if (!discardHead(rec, from_store, r.event_id)) return false;
        ++transient_;   // 이 결과도 일시 실패로 센다(backoff 는 걸지 않는다)
        ++big_discarded_;
        exhausted_streak_ = 0;
        // 다음 레코드는 처음 간격부터: 앞의 재시도로 늘어난 backoff 를 이어받지 않는다(서버는 응답하고 있다)
        delay_ = params_.backoff_base;
        next_attempt_ = Clock::time_point{};
        return true;
    }

    bool EventForwarder::discardHead(const std::string& rec, bool from_store, const std::string& id) {
        if (!from_store) {
            memory_.pop_front();
            mem_pending_ = memory_.size();
            ++rejected_;
            return true;
        }
        // dead-letter 에는 필터를 거친 사본을 넣는다. 필터가 실패하면 원본 그대로(잃지 않는 쪽).
        std::string stored;
        if (dead_filter_) {
            try {
                stored = dead_filter_(rec);
            } catch (const std::exception& e) {
                spdlog::warn("transmit: dead-letter filter failed ({}) -> {} stored unchanged", e.what(), id);
                stored.clear();
            }
        }
        const StoreStatus st = stored.empty() ? store_->deadLetterOldest(rec) : store_->deadLetterOldest(rec, stored);
        if (st == StoreStatus::Ok) ++dead_;
        else if (st == StoreStatus::Error)
            spdlog::warn("transmit: could not dead-letter {} -> will retry", id);
        // Mismatch = 맨 앞이 이미 바뀌었다(용량 초과로 밀려남) → 더 할 일 없음
        return st != StoreStatus::Error;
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
        onServerAccepted();
    }

    void EventForwarder::onServerAccepted() {
        const AuthGate::AcceptInfo a = gate_->accept(Clock::now());
        if (a.recovered)
            spdlog::info("transmit: device credentials accepted again after {}s ({} rejection(s) in this "
                         "episode) -> draining (store_pending={}, memory={})",
                         a.blocked_for.count(), a.rejections, store_ ? store_->pendingCount() : 0, memory_.size());
    }

    void EventForwarder::onTransient(const SendResult& r) {
        ++transient_;
        const auto now = Clock::now();
        next_attempt_ = now + delay_;
        if (!server_down_) {
            server_down_ = true;
            down_since_ = now;
            last_hint_ = Clock::time_point{};
            spdlog::warn("transmit: server unavailable ({}) -> keeping events, retry with "
                         "backoff {}..{}ms",
                         r.detail, params_.backoff_base.count(), params_.backoff_max.count());
        } else {
            spdlog::debug("transmit: retry failed ({}), next in {}ms", r.detail, delay_.count());
        }
        // 장기 단절 진단: 인증서 문제도 단절과 같은 UNAVAILABLE 이라, 오래 이어지면 점검 항목을 알린다.
        if (!params_.unavailable_hint.empty() && now - down_since_ >= params_.unavailable_hint_after &&
            (last_hint_ == Clock::time_point{} || now - last_hint_ >= params_.unavailable_hint_every)) {
            last_hint_ = now;
            spdlog::error("transmit: server unreachable for {}s (last: {}), store_pending={}, memory={} -> {}",
                          std::chrono::duration_cast<std::chrono::seconds>(now - down_since_).count(), r.detail,
                          store_ ? store_->pendingCount() : 0, memory_.size(), params_.unavailable_hint);
        }
        delay_ = std::min(delay_ * 2, params_.backoff_max);
    }

    void EventForwarder::onUnauthorized(const SendResult& r) {
        ++auth_failures_;
        const auto now = Clock::now();
        const AuthGate::RejectInfo info = gate_->reject(now);
        next_attempt_ = now + info.next_in;
        // 서버에는 닿았다 → 네트워크 단절 상태·backoff 는 해제 (인증이 고쳐지면 바로 정상 간격으로)
        server_down_ = false;
        delay_ = params_.backoff_base;
        const std::size_t pending = store_ ? store_->pendingCount() : 0;
        const double next_s = info.next_in.count() / 1000.0;
        switch (info.report) {
        case AuthGate::Report::First:
            spdlog::error("transmit: server rejected device credentials ({}) -> keeping events "
                          "(store_pending={}, memory={}), retry in {:.0f}s (clip uploads held too). Check "
                          "DEVICE_SECRET_FILE / CAMERA_ID and the camera registration on the server",
                          r.detail, pending, memory_.size(), next_s);
            break;
        case AuthGate::Report::Summary:
            spdlog::warn("transmit: still rejected by server ({}) for {}s, {} more rejection(s) -> keeping events "
                         "(store_pending={}, memory={}), next retry in {:.0f}s",
                         r.detail, info.blocked_for.count(), info.since_last_report, pending, memory_.size(), next_s);
            break;
        case AuthGate::Report::Quiet:
            spdlog::debug("transmit: still unauthorized ({}), next in {:.0f}s", r.detail, next_s);
            break;
        }
    }

    void EventForwarder::recordLatency(Clock::duration d) {
        const auto us64 = std::chrono::duration_cast<std::chrono::microseconds>(d).count();
        const auto us = static_cast<std::uint32_t>(std::min<std::int64_t>(std::max<std::int64_t>(us64, 0), UINT32_MAX));
        ++rpc_ok_;
        rpc_ok_total_us_ += us;
        if (us > rpc_ok_max_us_.load()) rpc_ok_max_us_ = us;   // 쓰는 쪽은 워커 하나
        const std::size_t cap = std::max<std::size_t>(params_.rpc_latency_window, 1);
        if (lat_us_.size() < cap) {
            lat_us_.push_back(us);
        } else {
            lat_us_[lat_pos_] = us;
            lat_pos_ = (lat_pos_ + 1) % cap;
        }
    }

    EventForwarder::LatencySummary EventForwarder::rpcLatency() const {
        LatencySummary s;
        if (lat_us_.empty()) return s;
        std::vector<std::uint32_t> v(lat_us_);
        std::sort(v.begin(), v.end());
        auto at = [&](double p) { return v[static_cast<std::size_t>(p * static_cast<double>(v.size() - 1) + 0.5)] / 1000.0; };
        s.count = v.size();
        s.p50_ms = at(0.50);
        s.p95_ms = at(0.95);
        s.max_ms = v.back() / 1000.0;
        return s;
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
                     "auth_failures={}, dead_lettered={}, rejected_dropped={}, memory_dropped={}, "
                     "encode_failed={}, big_record_discarded={}, store_pending={}",
                     s.accepted, s.sent, s.transient_failures, s.auth_failures, s.dead_lettered,
                     s.rejected_dropped, s.memory_dropped, s.encode_failed, s.big_record_discarded,
                     store_ ? store_->pendingCount() : 0);
        if (s.rpc_ok > 0) {
            const LatencySummary l = rpcLatency();
            spdlog::info("transmit: rpc latency (SendMetadata ok) n={}, mean={:.1f}ms, max={:.1f}ms | last {}: "
                         "p50={:.1f}ms p95={:.1f}ms",
                         s.rpc_ok, s.rpc_ok_total_us / 1000.0 / static_cast<double>(s.rpc_ok),
                         s.rpc_ok_max_us / 1000.0, l.count, l.p50_ms, l.p95_ms);
        }
    }

    EventForwarder::Stats EventForwarder::stats() const {
        Stats s;
        s.accepted = accepted_.load();
        s.sent = sent_.load();
        s.transient_failures = transient_.load();
        s.dead_lettered = dead_.load();
        s.rejected_dropped = rejected_.load();
        s.big_record_discarded = big_discarded_.load();
        s.memory_dropped = mem_dropped_.load();
        s.encode_failed = encode_failed_.load();
        s.memory_pending = mem_pending_.load();
        s.auth_failures = auth_failures_.load();
        s.rpc_ok = rpc_ok_.load();
        s.rpc_ok_total_us = rpc_ok_total_us_.load();
        s.rpc_ok_max_us = rpc_ok_max_us_.load();
        return s;
    }

}