#include "clip/clip_uploader.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>

namespace edge::clip {

    namespace {
        std::int64_t wallNowMs() {
            return std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count();
        }
    }

    ClipUploader::ClipUploader(Params p, ClipSpool& spool, IClipSender& sender)
        : p_(p), spool_(spool), sender_(sender), delay_(p.backoff_base) {
        // 인증 상태: 공유 객체(이벤트 전송 워커와 함께 보류/해제)가 없으면 자기 것. 하한·max 보정은 AuthGate 가.
        if (p_.auth_gate) {
            gate_ = p_.auth_gate;
        } else {
            own_gate_ = std::make_unique<transmit::AuthGate>(
                transmit::AuthGate::Params{p_.auth_retry_base, p_.auth_retry_max, p_.auth_log_every});
            gate_ = own_gate_.get();
        }
    }

    void ClipUploader::onServerAccepted() {
        const auto a = gate_->accept(Clock::now());
        if (a.recovered)
            spdlog::info("clip upload: device credentials accepted again after {}s ({} rejection(s) in this episode)",
                         a.blocked_for.count(), a.rejections);
    }

    ClipUploader::~ClipUploader() { stop(); }

    void ClipUploader::start() {
        if (running_.exchange(true)) return;
        stopping_ = false;
        thread_ = std::thread(&ClipUploader::run, this);
    }

    void ClipUploader::stop() {
        if (!running_.exchange(false)) return;
        stopping_ = true;
        sender_.cancel();   // 진행 중인 스트림을 끊는다 (그 클립은 retry 로 스풀에 남음)
        notify();
        if (thread_.joinable()) thread_.join();
        const auto s = stats();
        spdlog::info("clip upload: totals sent={} ({:.1f} MB), transient={}, unsupported={}, unauthorized={}, "
                     "dead={}, cancelled={}, spool pending={}", s.sent, s.sent_bytes / 1e6, s.transient,
                     s.unsupported, s.unauthorized, s.dead, s.cancelled,
                     spool_.stats().pending + spool_.stats().memory);
    }

    ClipUploader::DrainResult ClipUploader::drain(std::chrono::milliseconds grace, const std::atomic<bool>* abort,
                                                  std::chrono::milliseconds poll) {
        DrainResult r;
        const auto t0 = std::chrono::steady_clock::now();
        poll = std::max(poll, std::chrono::milliseconds(1));
        blocked_ = 0;   // 오래전 실패는 묻지 않는다 — 유예 중 결과로만 판단
        notify();       // idle·backoff 대기 중인 워커를 바로 깨움(한 번만 — 매번 깨우면 유예 중 backoff 가 사라짐)
        int why_blocked = 0;
        auto left = [&] {
            const auto s = spool_.stats();
            return s.pending + s.memory;
        };
        for (;;) {
            r.left = left();
            r.waited = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0);
            if (r.left == 0) { r.end = DrainEnd::Empty; break; }
            if (!running_.load()) { r.end = DrainEnd::NotRunning; break; }
            if (grace.count() <= 0 || r.waited >= grace) { r.end = DrainEnd::Timeout; break; }
            if (abort && abort->load()) { r.end = DrainEnd::Aborted; break; }
            why_blocked = blocked_.load();
            if (why_blocked == 0 && gate_->holdUntil(Clock::now())) why_blocked = 2;
            if (why_blocked != 0) { r.end = DrainEnd::Unreachable; break; }
            std::this_thread::sleep_for(std::min(poll, grace - r.waited));
        }
        if (grace.count() > 0) {
            const char* why = r.end == DrainEnd::Empty     ? "all sent"
                              : r.end == DrainEnd::Timeout ? "grace over"
                              : r.end == DrainEnd::Aborted ? "skipped by a signal"
                              : r.end == DrainEnd::NotRunning ? "uploader not running"
                              : why_blocked == 1 ? "server unreachable"
                              : why_blocked == 2 ? "credentials rejected"
                                                 : "server has no clip service";
            if (r.left == 0)
                spdlog::info("clip upload: shutdown grace: {} in {:.1f}s (limit {:.1f}s)", why, r.waited.count() / 1000.0,
                             grace.count() / 1000.0);
            else
                spdlog::info("clip upload: shutdown grace: {} after {:.1f}s (limit {:.1f}s), about {} clip(s) stay in the "
                             "spool for the next run", why, r.waited.count() / 1000.0, grace.count() / 1000.0, r.left);
        }
        return r;
    }

    void ClipUploader::notify() {
        {
            std::lock_guard<std::mutex> lk(wm_);
            woken_ = true;
        }
        wcv_.notify_all();
    }

    void ClipUploader::waitFor(std::chrono::milliseconds d) {
        std::unique_lock<std::mutex> lk(wm_);
        wcv_.wait_for(lk, d, [&] { return woken_ || stopping_.load(); });
        woken_ = false;
    }

    bool ClipUploader::step() {
        // 인증 거부 보류 중(이 워커든 이벤트 전송 워커든): 새 클립 notify 로 깨어나도 보류 시각 전에는 보내지 않는다.
        if (gate_->holdUntil(Clock::now())) return false;
        auto item = spool_.next();
        if (!item) return false;

        const ClipSendResult r = sender_.sendOnce(item->meta, item->payload);

        if (stopping_.load() && r.outcome != ClipOutcome::Ok) {
            // 종료로 끊긴 전송(CANCELLED 등)은 결과를 믿지 않는다 → 보관, 다음 실행이 보냄
            spool_.retry(*item);
            ++cancelled_;
            return true;
        }

        blocked_ = r.outcome == ClipOutcome::Transient      ? 1
                   : r.outcome == ClipOutcome::Unauthorized ? 2
                   : r.outcome == ClipOutcome::Unsupported  ? 3
                                                            : 0;
        if (r.outcome != ClipOutcome::Transient) streak_name_.clear();   // 연속 Transient 가 끊김
        switch (r.outcome) {
        case ClipOutcome::Ok: {
            spool_.done(*item);
            ++sent_;
            sent_bytes_ += item->payload.size();
            const std::int64_t lag = wallNowMs() - item->wall_ms;
            last_lag_ms_ = lag;
            stuck_latched_ = false;   // 업로드가 통한다 → 앞을 막는 클립 dead-letter 를 다시 허용
            if (server_down_) {
                spdlog::info("clip upload: server reachable again (spool pending={})", spool_.stats().pending);
                server_down_ = false;
            }
            if (item->name == last_failed_name_) {
                last_failed_name_.clear();      // 막혀 있던 클립도 나갔다 → 실패 이력 정리
                other_ok_since_fail_ = false;
            } else if (!last_failed_name_.empty()) {
                other_ok_since_fail_ = true;    // 실패한 클립이 아닌 다른 클립이 실제로 성공
            }
            // 서버 정상 + 막힌 클립 없음 → 실패 집계 창을 닫는다(몇 시간 전 실패까지 다음 요약에 섞이지 않게)
            if (last_failed_name_.empty()) fail_window_count_ = 0;
            // info: 클립은 이벤트당 1개(분당 수 건)라 로그 부담이 없고, lag = 이벤트 발생 → 서버 저장 ack
            // (실시간 경로의 T_clip 실측값. backlog 재전송분은 단절 시간만큼 크게 나온다).
            spdlog::info("clip upload: {} ok ({} KB, lag {:.2f}s)", item->event_id, item->payload.size() / 1024,
                         lag / 1000.0);
            delay_ = p_.backoff_base;
            onServerAccepted();
            break;
        }
        case ClipOutcome::Unauthorized: {
            spool_.retry(*item);
            ++unauthorized_;
            const auto now = Clock::now();
            server_down_ = false;   // 서버에는 닿았다
            other_ok_since_fail_ = false;   // 서버 상태가 바뀜 → 다음 Transient 는 다시 첫 warn 대상
            delay_ = p_.backoff_base;
            const auto info = gate_->reject(now);
            const double next_s = info.next_in.count() / 1000.0;
            switch (info.report) {
            case transmit::AuthGate::Report::First:
                spdlog::error("clip upload: server rejected device credentials ({}) -> keeping clips (spool "
                              "pending={}), retry in {:.0f}s (event sending held too)",
                              r.detail, spool_.stats().pending, next_s);
                break;
            case transmit::AuthGate::Report::Summary:
                spdlog::warn("clip upload: still rejected by server ({}) for {}s, {} more rejection(s) -> keeping "
                             "clips (spool pending={}), next retry in {:.0f}s",
                             r.detail, info.blocked_for.count(), info.since_last_report, spool_.stats().pending,
                             next_s);
                break;
            case transmit::AuthGate::Report::Quiet:
                spdlog::debug("clip upload: still unauthorized ({}), next in {:.0f}s", r.detail, next_s);
                break;
            }
            break;
        }
        case ClipOutcome::Transient: {
            ++transient_;
            const auto now = Clock::now();
            if (item->name != streak_name_) {
                streak_name_ = item->name;
                streak_count_ = 0;
                streak_reachable_ = 0;
                streak_since_ = now;
                streak_accept_at_.reset();
                streak_per_accept_ = 0;
                streak_accepts_ = 0;
            }
            ++streak_count_;
            // 앞을 막는 클립: 서버가 닿는다고 확인된 동안의 실패만 센다 = 이 연속이 시작된 뒤의 accept(공유 게이트 —
            // 이벤트 전송·이벤트 클립)가 지금부터 유효 시간 안에 있다. 증거보다 앞선 실패·증거 없는 실패는 세지 않는다
            // (단절일 수 있다 → 몇 번이든 보관·재시도. 헤더 주석).
            // accept 하나가 뒷받침하는 실패는 stuckPerAcceptCap 번까지만 센다: 재시도 간격은 믿을 수 없다(녹화 중에는 조각이
            // 스풀에 들어올 때마다 notify 가 backoff 대기를 끊는다) → 횟수로 막는다. accept 는 시각으로 구분한다 —
            // lastAccept 값이 바뀌면 다른 accept, 같으면 같은 accept(같은 시각에 찍힌 두 accept 는 하나로 본다 = 덜 센다).
            if (p_.stuck_max_transient > 0) {
                const auto ok_at = gate_->lastAccept();
                if (ok_at && *ok_at > streak_since_ && now - *ok_at <= p_.stuck_evidence_max_age) {
                    if (!streak_accept_at_ || *streak_accept_at_ != *ok_at) {
                        streak_accept_at_ = ok_at;
                        streak_per_accept_ = 0;
                        ++streak_accepts_;
                    }
                    if (streak_per_accept_ < stuckPerAcceptCap(p_.stuck_max_transient)) {
                        ++streak_per_accept_;
                        ++streak_reachable_;
                    }
                }
            }
            if (p_.stuck_max_transient > 0 && streak_reachable_ >= p_.stuck_max_transient) {
                if (!stuck_latched_) {
                    spool_.dead(*item);
                    ++dead_;
                    ++stuck_dead_;
                    spdlog::warn("clip upload: {} failed {} times in a row over {}s, {} of them while other requests reached "
                                 "the server (backed by {} different accepts; {}) -> dead-letter, moving on (spool "
                                 "pending={}); no further stuck dead-letter until one upload succeeds",
                                 item->name, streak_count_,
                                 std::chrono::duration_cast<std::chrono::seconds>(now - streak_since_).count(),
                                 streak_reachable_, streak_accepts_, r.detail, spool_.stats().pending);
                    streak_name_.clear();
                    stuck_latched_ = true;   // 업로드 하나가 성공할 때까지 다시 버리지 않는다
                    stuck_latch_warned_ = false;
                    // 로그 상태: 서버는 닿고 막힌 클립은 사라졌다 → 끊김 상태·집계 창을 닫는다
                    // (다음 성공에 "server reachable again" 이 찍히거나 다음 요약에 이 클립의 실패가 섞이지 않게).
                    server_down_ = false;
                    if (item->name == last_failed_name_) {
                        last_failed_name_.clear();
                        other_ok_since_fail_ = false;
                    }
                    if (last_failed_name_.empty()) fail_window_count_ = 0;
                    blocked_ = 0;               // 서버는 닿는다 — 유예 종료를 "미도달"로 끝내지 않는다
                    delay_ = p_.backoff_base;   // 다음 클립은 바로, 새 backoff 로
                    break;
                }
                if (!stuck_latch_warned_) {
                    // 잠금 중: 이벤트는 받는데 클립 경로가 죽은 서버일 수 있다 → 조각을 차례로 버리지 않는다.
                    spdlog::warn("clip upload: {} also failed {} times while other requests reached the server ({}), but a "
                                 "stuck clip was already dead-lettered and no upload has succeeded since -> keeping it "
                                 "(spool pending={}). The server's clip path may be down",
                                 item->name, streak_reachable_, r.detail, spool_.stats().pending);
                    stuck_latch_warned_ = true;
                }
            }
            spool_.retry(*item);
            onTransient(*item, r.detail);
            waitFor(delay_);
            delay_ = std::min(delay_ * 2, p_.backoff_max);
            break;
        }
        case ClipOutcome::Unsupported:
            spool_.retry(*item);
            ++unsupported_;
            spdlog::warn("clip upload: server does not implement clips ({}) -> keeping clips, retry in {}s",
                         r.detail, p_.unsupported_retry.count() / 1000);
            server_down_ = true;
            other_ok_since_fail_ = false;
            waitFor(p_.unsupported_retry);
            break;
        case ClipOutcome::Permanent:
            spool_.dead(*item);
            ++dead_;
            spdlog::warn("clip upload: {} rejected ({}) -> dead-letter", item->name, r.detail);
            if (r.server_authenticated) onServerAccepted();   // 형식 거부·PERMISSION_DENIED 는 인증 통과 뒤에만
            break;
        }
        return true;
    }

    void ClipUploader::onTransient(const ClipSpool::Item& item, const std::string& detail) {
        const auto now = std::chrono::steady_clock::now();
        // 같은 클립이 다시 실패했고, 그 클립이 실패한 뒤 다른 클립이 실제로 성공했다 = 그 클립만의 문제.
        // 끊김으로 보지 않는다 → "keeping clips"/"reachable again" 이 클립마다 번갈아 찍히지 않게 (N4).
        // 다른 클립이 실패하거나 인증 거부·Unsupported 를 거치면 플래그가 지워져 첫 warn 이 다시 나온다.
        // 한계: 막힌 클립만 계속 시도되는 동안 온 진짜 단절은 다음 새 클립이 실패할 때 warn 이 나온다
        // (그 전에는 debug + 주기 요약).
        const bool same_clip_again = item.name == last_failed_name_ && other_ok_since_fail_;
        if (item.name != last_failed_name_) other_ok_since_fail_ = false;   // 다른 클립 실패 = 단절 신호
        last_failed_name_ = item.name;

        // 집계 창: 닫혀 있거나(성공으로 닫힘) 마지막 실패에서 한 주기 넘게 지났으면 새 창.
        // 첫 실패는 아래 warn/debug 로 이미 보이므로 요약은 한 주기 뒤.
        if (fail_window_count_ == 0 || now - last_fail_at_ >= p_.transient_log_every) {
            fail_window_count_ = 0;
            fail_window_since_ = now;
            summary_due_ = now + p_.transient_log_every;
        }
        last_fail_at_ = now;
        ++fail_window_count_;
        fail_window_detail_ = detail;
        fail_window_name_ = item.name;

        if (same_clip_again) {
            spdlog::debug("clip upload: {} failed again ({}) -> kept, other clips still go", item.name, detail);
        } else if (!server_down_) {
            spdlog::warn("clip upload: {} -> keeping clips, retry with backoff {}..{}ms", detail,
                         p_.backoff_base.count(), p_.backoff_max.count());
            server_down_ = true;
        } else {
            spdlog::debug("clip upload: retry failed ({}), next in {}ms", detail, delay_.count());
        }

        // 요약: 실패가 이어지는 동안 transient_log_every 마다 한 번 (S2 — 침묵하는 무한 재시도 방지)
        if (now >= summary_due_) {
            spdlog::warn("clip upload: {} transient failure(s) in the last {}s (last: {}, clip {}) -> keeping clips "
                         "(spool pending={}). Check the server / proxy if this persists",
                         fail_window_count_,
                         std::chrono::duration_cast<std::chrono::seconds>(now - fail_window_since_).count(),
                         fail_window_detail_, fail_window_name_, spool_.stats().pending);
            fail_window_count_ = 0;
            summary_due_ = now + p_.transient_log_every;
        }
    }

    void ClipUploader::run() {
        spdlog::info("worker[clip_upload] started (backoff={}..{}ms, unsupported_retry={}s, stuck dead-letter={})",
                     p_.backoff_base.count(), p_.backoff_max.count(), p_.unsupported_retry.count() / 1000,
                     p_.stuck_max_transient > 0 ? fmt::format("after {} transient in a row while the server is reachable", p_.stuck_max_transient)
                                                : std::string("off"));
        while (running_.load()) {
            if (!step()) waitFor(p_.idle_tick);
        }
        spdlog::info("worker[clip_upload] stopped");
    }

    ClipUploader::Stats ClipUploader::stats() const {
        Stats s;
        s.sent = sent_;
        s.transient = transient_;
        s.unsupported = unsupported_;
        s.dead = dead_;
        s.cancelled = cancelled_;
        s.unauthorized = unauthorized_;
        s.sent_bytes = sent_bytes_;
        s.stuck_dead = stuck_dead_;
        s.last_lag_ms = last_lag_ms_;
        return s;
    }

}