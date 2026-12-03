#include "transmit/profile_sync_agent.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <utility>

namespace edge::transmit {
    namespace {
        constexpr int kOk = 0, kDeadline = 4, kResource = 8, kUnimplemented = 12, kUnavailable = 14, kUnauth = 16;
    }

    ProfileSyncAgent::ProfileSyncAgent(Params p, std::unique_ptr<IProfileChangesSource> source)
        : p_(std::move(p)), src_(std::move(source)) {
        since_ = std::max<std::int64_t>(0, p_.start_version);
        p_.max_pages = std::max(1, p_.max_pages);
    }

    ProfileSyncAgent::~ProfileSyncAgent() { stop(); }

    void ProfileSyncAgent::start() {
        if (t_.joinable() || !src_) return;
        spdlog::info("profile sync: ON camera={} since={} every {:.0f}s", p_.camera_id, since_.load(),
                     p_.period.count() / 1000.0);
        t_ = std::thread([this] { run(); });
    }

    void ProfileSyncAgent::stop() {
        {
            std::lock_guard<std::mutex> lk(m_);
            stop_ = true;
        }
        cv_.notify_all();
        if (t_.joinable()) t_.join();
    }

    bool ProfileSyncAgent::waitFor(std::chrono::milliseconds d) {
        std::unique_lock<std::mutex> lk(m_);
        cv_.wait_for(lk, d, [this] { return stop_; });
        return !stop_;
    }

    std::vector<identity::SyncBatch> ProfileSyncAgent::drain() {
        if (!has_inbox_.load(std::memory_order_acquire)) return {};
        std::lock_guard<std::mutex> lk(m_);
        has_inbox_.store(false, std::memory_order_release);
        return std::exchange(inbox_, {});
    }

    ProfileSyncAgent::Stats ProfileSyncAgent::stats() const {
        std::lock_guard<std::mutex> lk(m_);
        return st_;
    }

    void ProfileSyncAgent::run() {
        auto backoff = p_.backoff_min;
        bool warned_unimpl = false;
        bool in_reset_seq = false;
        while (true) {
            std::chrono::milliseconds next = p_.period;
            for (int page = 0; page < p_.max_pages; ++page) {
                {
                    std::lock_guard<std::mutex> lk(m_);
                    if (stop_) return;
                    ++st_.fetches;
                }
                auto pg = src_->fetch(p_.camera_id, since_.load(), p_.max_changes);
                std::lock_guard<std::mutex> lk(m_);
                if (pg.status == kOk) {
                    ++st_.ok;
                    backoff = p_.backoff_min;
                    if (warned_unimpl) {
                        spdlog::info("profile sync: server answers now");
                        warned_unimpl = false;
                    }
                    pg.batch.camera_id = p_.camera_id;
                    pg.batch.has_more = pg.has_more;
                    // reset 이 시작된 뒤에는 변경 없는 마지막 페이지도 넣는다(적용 쪽 sweep 시점)
                    if (pg.batch.reset) in_reset_seq = true;
                    const bool any = !pg.batch.changes.empty() || pg.batch.reset || in_reset_seq ||
                                     pg.batch.version != since_.load();
                    if (!pg.has_more) in_reset_seq = false;
                    if (any) {
                        spdlog::info("profile sync: {} change(s) since {} -> version {}{}{}", pg.batch.changes.size(),
                                     since_.load(), pg.batch.version, pg.batch.reset ? " (reset)" : "",
                                     pg.has_more ? " (more)" : "");
                        since_ = pg.batch.version;
                        inbox_.push_back(std::move(pg.batch));
                        ++st_.pages_queued;
                        has_inbox_.store(true, std::memory_order_release);
                    }
                    if (pg.has_more) continue;   // 기다리지 않고 다음 페이지
                    break;
                }
                if (pg.status == kUnavailable || pg.status == kDeadline || pg.status == kResource) {
                    ++st_.transient;
                    next = backoff;
                    backoff = std::min(p_.backoff_max, backoff * 2);
                    spdlog::debug("profile sync: transient {} ({}) -> retry in {} ms", pg.status, pg.message, next.count());
                } else if (pg.status == kUnauth) {
                    ++st_.unauth;
                    next = p_.unauth_retry;
                    spdlog::warn("profile sync: UNAUTHENTICATED -> check the device secret, retry in {:.0f}s",
                                 next.count() / 1000.0);
                } else if (pg.status == kUnimplemented) {
                    ++st_.unimplemented;
                    next = p_.unimplemented_retry;
                    if (!warned_unimpl)
                        spdlog::warn("profile sync: server has no ProfileSyncService yet -> keep the stored profiles, "
                                     "ask again every {:.0f}s", next.count() / 1000.0);
                    warned_unimpl = true;
                } else {
                    ++st_.errors;
                    next = p_.error_retry;
                    spdlog::warn("profile sync: status {} ({}) -> retry in {:.0f}s", pg.status, pg.message,
                                 next.count() / 1000.0);
                }
                break;
            }
            if (!waitFor(next)) return;
        }
    }
}
