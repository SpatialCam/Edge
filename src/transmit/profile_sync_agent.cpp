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
            on_queued_ = nullptr;
        }
        cv_.notify_all();
        if (src_) src_->cancel();   // 진행 중 RPC 를 deadline(5 s)까지 기다리지 않게
        if (t_.joinable()) t_.join();
    }

    void ProfileSyncAgent::setOnQueued(std::function<void()> f) {
        std::lock_guard<std::mutex> lk(m_);
        on_queued_ = std::move(f);
    }

    void ProfileSyncAgent::requestResync() {
        {
            std::lock_guard<std::mutex> lk(m_);
            resync_ = true;
            inbox_.clear();   // 거부된 batch 뒤에 이어 받은 페이지도 버린다(since 가 이미 어긋남)
            has_inbox_.store(false, std::memory_order_release);
        }
        cv_.notify_all();   // 기다리는 중이면 바로 다시 묻는다
    }

    bool ProfileSyncAgent::waitFor(std::chrono::milliseconds d) {
        std::unique_lock<std::mutex> lk(m_);
        cv_.wait_for(lk, d, [this] { return stop_ || resync_; });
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
        bool warned_unimpl = false, warned_unauth = false;
        int warned_status = -1;
        bool warned_resource = false;
        std::chrono::steady_clock::time_point resource_warned_at{};
        bool in_reset_seq = false;
        while (true) {
            std::chrono::milliseconds next = p_.period;
            for (int page = 0; page < p_.max_pages; ++page) {
                {
                    std::lock_guard<std::mutex> lk(m_);
                    if (stop_) return;
                    if (resync_) {
                        resync_ = false;
                        since_ = 0;
                        in_reset_seq = false;
                        spdlog::warn("profile sync: resync from version 0 (full list)");
                    }
                    ++st_.fetches;
                }
                const std::int64_t asked = since_.load();
                auto pg = src_->fetch(p_.camera_id, asked, p_.max_changes);
                std::function<void()> notify;
                {
                    std::lock_guard<std::mutex> lk(m_);
                    if (stop_) return;
                    if (resync_) {   // 응답을 기다리는 사이 resync 요청 → 이 응답은 옛 since 기준이라 버림
                        --page;
                        continue;
                    }
                    if (pg.status == kOk) {
                        ++st_.ok;
                        backoff = p_.backoff_min;
                        warned_unauth = false;
                        warned_status = -1;
                        warned_resource = false;
                        if (warned_unimpl) {
                            spdlog::info("profile sync: server answers now");
                            warned_unimpl = false;
                        }
                        pg.batch.camera_id = p_.camera_id;
                        pg.batch.has_more = pg.has_more;
                        // since=0 응답 = 서버 전체 목록 → 그 순서의 첫 페이지를 reset 으로(안 온 서버 프로필 정리)
                        if (asked == 0 && !in_reset_seq) pg.batch.reset = true;
                        if (pg.batch.reset) in_reset_seq = true;
                        // reset 순서 안에서는 변경 없는 마지막 페이지도 넣는다(적용 쪽 sweep 시점)
                        const bool any = !pg.batch.changes.empty() || in_reset_seq || pg.batch.version != asked;
                        if (!pg.has_more) in_reset_seq = false;
                        if (any) {
                            spdlog::info("profile sync: {} change(s) since {} -> version {}{}{}",
                                         pg.batch.changes.size(), asked, pg.batch.version,
                                         pg.batch.reset ? " (reset)" : "", pg.has_more ? " (more)" : "");
                            since_ = pg.batch.version;
                            inbox_.push_back(std::move(pg.batch));
                            ++st_.pages_queued;
                            has_inbox_.store(true, std::memory_order_release);
                            notify = on_queued_;
                        } else if (pg.has_more) {   // 변경도 진행도 없는 has_more(서버 버그) → 연속 요청하지 않음
                            spdlog::warn("profile sync: has_more without progress at version {} -> wait", asked);
                            pg.has_more = false;
                            in_reset_seq = false;
                        }
                    } else if (pg.status == kUnavailable || pg.status == kDeadline || pg.status == kResource) {
                        ++st_.transient;
                        next = backoff;
                        backoff = std::min(p_.backoff_max, backoff * 2);
                        if (pg.status == kResource) {
                            ++st_.resource_exhausted;
                            const auto now = std::chrono::steady_clock::now();
                            if (!warned_resource || now - resource_warned_at >= p_.resource_warn_every) {
                                spdlog::warn("profile sync: RESOURCE_EXHAUSTED ({}) at version {} (seen {} time(s)) -> retrying; "
                                             "if it never clears, the response is over the receive limit and profile "
                                             "changes are not applied", pg.message, asked, st_.resource_exhausted);
                                warned_resource = true;
                                resource_warned_at = now;
                            }
                        }
                        spdlog::debug("profile sync: transient {} ({}) -> retry in {} ms", pg.status, pg.message,
                                      next.count());
                    } else if (pg.status == kUnauth) {
                        ++st_.unauth;
                        next = p_.unauth_retry;
                        if (!warned_unauth)   // 이벤트 전송의 AuthGate 가 이미 크게 알린다 → 여기서는 첫 1회만
                            spdlog::warn("profile sync: UNAUTHENTICATED -> check the device secret, retry every {:.0f}s",
                                         next.count() / 1000.0);
                        warned_unauth = true;
                    } else if (pg.status == kUnimplemented) {
                        ++st_.unimplemented;
                        next = p_.unimplemented_retry;
                        if (!warned_unimpl)
                            spdlog::warn("profile sync: server has no ProfileSyncService yet -> keep the stored "
                                         "profiles, ask again every {:.0f}s", next.count() / 1000.0);
                        warned_unimpl = true;
                    } else {
                        ++st_.errors;
                        next = p_.error_retry;
                        if (warned_status != pg.status)   // 같은 status 는 첫 1회만 warn
                            spdlog::warn("profile sync: status {} ({}) -> retry every {:.0f}s", pg.status, pg.message,
                                         next.count() / 1000.0);
                        else
                            spdlog::debug("profile sync: status {} ({})", pg.status, pg.message);
                        warned_status = pg.status;
                    }
                }
                if (notify) notify();   // lock 밖
                // reset 중간 실패: in_reset_seq 는 유지(다음 사이클이 이어 받은 마지막 페이지도 넣어 sweep 되게).
                // 적용 쪽은 reset 이 끝날 때까지 version 을 저장하지 않으므로 그 사이 재시작해도 reset 을 다시 받는다.
                if (pg.status != kOk) break;
                if (!pg.has_more) break;
                if (page + 1 == p_.max_pages) next = std::chrono::milliseconds(0);   // 상한: 한 번 쉬고 바로 이어서
            }
            if (next.count() > 0 && !waitFor(next)) return;
            if (next.count() == 0) {
                std::lock_guard<std::mutex> lk(m_);
                if (stop_) return;
            }
        }
    }
}
