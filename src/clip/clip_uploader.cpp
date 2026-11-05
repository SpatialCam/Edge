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
        : p_(p), spool_(spool), sender_(sender), delay_(p.backoff_base) {}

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
        spdlog::info("clip upload: totals sent={} ({:.1f} MB), transient={}, unsupported={}, dead={}, "
                     "cancelled={}, spool pending={}", s.sent, s.sent_bytes / 1e6, s.transient, s.unsupported,
                     s.dead, s.cancelled, spool_.stats().pending + spool_.stats().memory);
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
        auto item = spool_.next();
        if (!item) return false;

        const ClipSendResult r = sender_.sendOnce(item->meta, item->payload);

        if (stopping_.load() && r.outcome != ClipOutcome::Ok) {
            // 종료로 끊긴 전송(CANCELLED 등)은 결과를 믿지 않는다 → 보관, 다음 실행이 보냄
            spool_.retry(*item);
            ++cancelled_;
            return true;
        }

        switch (r.outcome) {
        case ClipOutcome::Ok: {
            spool_.done(*item);
            ++sent_;
            sent_bytes_ += item->payload.size();
            const std::int64_t lag = wallNowMs() - item->wall_ms;
            last_lag_ms_ = lag;
            if (server_down_) {
                spdlog::info("clip upload: server reachable again (spool pending={})", spool_.stats().pending);
                server_down_ = false;
            }
            // info: 클립은 이벤트당 1개(분당 수 건)라 로그 부담이 없고, lag = 이벤트 발생 → 서버 저장 ack
            // (실시간 경로의 T_clip 실측값. backlog 재전송분은 단절 시간만큼 크게 나온다).
            spdlog::info("clip upload: {} ok ({} KB, lag {:.2f}s)", item->event_id, item->payload.size() / 1024,
                         lag / 1000.0);
            delay_ = p_.backoff_base;
            break;
        }
        case ClipOutcome::Transient:
            spool_.retry(*item);
            ++transient_;
            if (!server_down_) {
                spdlog::warn("clip upload: {} -> keeping clips, retry with backoff {}..{}ms",
                             r.detail, p_.backoff_base.count(), p_.backoff_max.count());
                server_down_ = true;
            }
            waitFor(delay_);
            delay_ = std::min(delay_ * 2, p_.backoff_max);
            break;
        case ClipOutcome::Unsupported:
            spool_.retry(*item);
            ++unsupported_;
            spdlog::warn("clip upload: server does not implement clips ({}) -> keeping clips, retry in {}s",
                         r.detail, p_.unsupported_retry.count() / 1000);
            server_down_ = true;
            waitFor(p_.unsupported_retry);
            break;
        case ClipOutcome::Permanent:
            spool_.dead(*item);
            ++dead_;
            spdlog::warn("clip upload: {} rejected ({}) -> dead-letter", item->name, r.detail);
            break;
        }
        return true;
    }

    void ClipUploader::run() {
        spdlog::info("worker[clip_upload] started (backoff={}..{}ms, unsupported_retry={}s)",
                     p_.backoff_base.count(), p_.backoff_max.count(), p_.unsupported_retry.count() / 1000);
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
        s.sent_bytes = sent_bytes_;
        s.last_lag_ms = last_lag_ms_;
        return s;
    }

}