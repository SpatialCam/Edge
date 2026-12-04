// 프로필 동기화 폴링 스레드 자가 검증 (post-freeze G 4단계). 가짜 source — gRPC·서버 불필요.
//   a) since 가 페이지마다 이어지고(has_more 면 기다리지 않음) 페이지가 순서대로 받은함에
//   b) 변경 없는 OK 는 받은함에 넣지 않음, 주기마다 다시 물음
//   c) UNAVAILABLE → backoff 증가(1→2→4 배), OK 뒤 원래대로
//   d) UNIMPLEMENTED → 느린 주기, UNAUTHENTICATED → 자격 증명 주기
//   e) stop 이 대기 중에도 곧바로 끝남
//   f) drain → applyProfileChanges 로 갤러리에 반영(통합)
//   g) since=0 응답을 reset 으로 표시, resync, 깨우기 콜백, 종료 시 진행 중 fetch 취소
//   h) 다시 만들기 쌍(Remove + sub_embeddings 가 실린 Upsert)이 한 페이지로 와서 적용됨
//   i) RESOURCE_EXHAUSTED: 일시 장애로 재시도하되 warn 을 남긴다(연속 실패의 첫 1회, OK 뒤 다시 1회)
//   j) RESOURCE_EXHAUSTED 가 풀리지 않으면 warn 을 resource_warn_every 마다 다시 남긴다(매번은 아님)
#include "transmit/profile_sync_agent.hpp"
#include "identity/in_memory_profile_gallery.hpp"

#include <spdlog/spdlog.h>
#include <spdlog/sinks/ostream_sink.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <mutex>
#include <sstream>
#include <thread>

using namespace edge;
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;

namespace {
    int g_pass = 0, g_fail = 0;
#define CHECK(cond, ...)                                                   \
    do {                                                                   \
        if (cond) ++g_pass;                                                \
        else { ++g_fail; std::printf("  FAIL: "); std::printf(__VA_ARGS__); std::printf("\n"); } \
    } while (0)

    struct FakeSource : transmit::IProfileChangesSource {
        std::mutex m;
        std::deque<Page> script;          // 차례로 돌려줌, 다 쓰면 "변경 없음 OK"
        std::vector<std::int64_t> since_seen;
        std::vector<Clock::time_point> at;
        Page fetch(const std::string&, std::int64_t since, int) override {
            std::lock_guard<std::mutex> lk(m);
            since_seen.push_back(since);
            at.push_back(Clock::now());
            if (script.empty()) {
                Page p;
                p.batch.version = since;
                return p;
            }
            Page p = std::move(script.front());
            script.pop_front();
            return p;
        }
    };
    transmit::IProfileChangesSource::Page ok(std::int64_t version, int n_changes, bool more, bool reset = false) {
        transmit::IProfileChangesSource::Page p;
        p.batch.version = version;
        p.batch.reset = reset;
        p.has_more = more;
        for (int i = 0; i < n_changes; ++i) {
            identity::SyncChange c;
            c.upsert.profile_id = "p" + std::to_string(version) + "-" + std::to_string(i);
            p.batch.changes.push_back(c);
        }
        return p;
    }
    transmit::IProfileChangesSource::Page err(int code) {
        transmit::IProfileChangesSource::Page p;
        p.status = code;
        p.message = "fake";
        return p;
    }
    transmit::ProfileSyncAgent::Params fast(std::int64_t start = 0) {
        transmit::ProfileSyncAgent::Params p;
        p.camera_id = "cam-t";
        p.start_version = start;
        p.period = 300ms;
        p.backoff_min = 40ms;
        p.backoff_max = 400ms;
        p.unauth_retry = 250ms;
        p.unimplemented_retry = 500ms;
        p.error_retry = 250ms;
        return p;
    }
    template <class F> bool waitUntil(F f, std::chrono::milliseconds limit) {
        const auto end = Clock::now() + limit;
        while (Clock::now() < end) {
            if (f()) return true;
            std::this_thread::sleep_for(5ms);
        }
        return f();
    }
    double ms(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }
}

int main() {
    spdlog::set_level(spdlog::level::err);
    std::printf("[a,b] pages, since, has_more, no-change OK\n");
    {
        auto src = std::make_unique<FakeSource>();
        auto* s = src.get();
        s->script = {ok(3, 2, true, true), ok(5, 1, false)};
        transmit::ProfileSyncAgent a(fast(1), std::move(src));
        a.start();
        CHECK(waitUntil([&] { return a.sinceVersion() == 5; }, 1000ms), "since reaches 5 (now %lld)",
              static_cast<long long>(a.sinceVersion()));
        auto got = a.drain();
        CHECK(got.size() == 2 && got[0].reset && got[0].changes.size() == 2 && got[0].camera_id == "cam-t" &&
                  got[1].version == 5 && !got[1].reset,
              "two pages in order, reset only on the first, camera filled (%zu)", got.size());
        CHECK(waitUntil([&] { std::lock_guard<std::mutex> lk(s->m); return s->since_seen.size() >= 3; }, 1000ms),
              "asks again after the period");
        {
            std::lock_guard<std::mutex> lk(s->m);
            CHECK(s->since_seen[0] == 1 && s->since_seen[1] == 3 && s->since_seen[2] == 5, "since 1 -> 3 -> 5");
            CHECK(ms(s->at[0], s->at[1]) < 100.0, "has_more -> next page without waiting (%.0f ms)", ms(s->at[0], s->at[1]));
            CHECK(ms(s->at[1], s->at[2]) >= 250.0, "then waits the period (%.0f ms)", ms(s->at[1], s->at[2]));
        }
        CHECK(a.drain().empty(), "no-change OK queues nothing");
        a.stop();
    }
    std::printf("[c] transient backoff\n");
    {
        auto src = std::make_unique<FakeSource>();
        auto* s = src.get();
        s->script = {err(14), err(14), err(14), ok(2, 1, false), err(14)};
        transmit::ProfileSyncAgent a(fast(), std::move(src));
        a.start();
        CHECK(waitUntil([&] { std::lock_guard<std::mutex> lk(s->m); return s->at.size() >= 6; }, 3000ms), "6 fetches");
        a.stop();
        std::lock_guard<std::mutex> lk(s->m);
        const double g1 = ms(s->at[0], s->at[1]), g2 = ms(s->at[1], s->at[2]), g3 = ms(s->at[2], s->at[3]);
        const double g5 = ms(s->at[4], s->at[5]);
        CHECK(g1 >= 35 && g2 >= 75 && g3 >= 155 && g2 > g1 && g3 > g2, "backoff grows 40/80/160 ms (%.0f/%.0f/%.0f)", g1, g2, g3);
        CHECK(g5 >= 35 && g5 < 120, "after an OK the backoff restarts at the minimum (%.0f ms)", g5);
        CHECK(a.stats().transient == 4 && a.stats().ok >= 1, "stats transient %lld", a.stats().transient);
    }
    std::printf("[d] unimplemented / unauthenticated retry periods\n");
    {
        auto src = std::make_unique<FakeSource>();
        auto* s = src.get();
        s->script = {err(12), err(16)};
        transmit::ProfileSyncAgent a(fast(), std::move(src));
        a.start();
        CHECK(waitUntil([&] { std::lock_guard<std::mutex> lk(s->m); return s->at.size() >= 3; }, 2000ms), "3 fetches");
        a.stop();
        std::lock_guard<std::mutex> lk(s->m);
        CHECK(ms(s->at[0], s->at[1]) >= 480, "UNIMPLEMENTED waits the slow period (%.0f ms)", ms(s->at[0], s->at[1]));
        CHECK(ms(s->at[1], s->at[2]) >= 240 && ms(s->at[1], s->at[2]) < 450, "UNAUTHENTICATED waits its period (%.0f ms)",
              ms(s->at[1], s->at[2]));
    }
    std::printf("[e] stop while waiting\n");
    {
        auto p = fast();
        p.period = 10000ms;
        transmit::ProfileSyncAgent a(p, std::make_unique<FakeSource>());
        a.start();
        std::this_thread::sleep_for(50ms);
        const auto t0 = Clock::now();
        a.stop();
        CHECK(ms(t0, Clock::now()) < 200, "stop returns at once (%.0f ms)", ms(t0, Clock::now()));
    }
    std::printf("[g] since=0 marks reset; resync; wake callback; cancel on stop\n");
    {
        auto src = std::make_unique<FakeSource>();
        auto* s = src.get();
        s->script = {ok(4, 1, true), ok(6, 0, false), ok(7, 1, false)};
        transmit::ProfileSyncAgent a(fast(0), std::move(src));
        std::atomic<int> wakes{0};
        a.setOnQueued([&] { ++wakes; });
        a.start();
        CHECK(waitUntil([&] { return a.sinceVersion() == 6; }, 1000ms), "since 6");
        auto got = a.drain();
        CHECK(got.size() == 2 && got[0].reset && !got[1].reset && got[1].changes.empty() && !got[1].has_more,
              "since=0 first page marked reset; the empty last page of the sequence is still queued (%zu)", got.size());
        CHECK(wakes.load() == 2, "wake callback per queued page (%d)", wakes.load());
        CHECK(waitUntil([&] { return a.sinceVersion() == 7; }, 1000ms), "since 7");
        a.requestResync();
        CHECK(a.drain().empty(), "resync empties the inbox");
        CHECK(waitUntil([&] { std::lock_guard<std::mutex> lk(s->m); return s->since_seen.back() == 0; }, 300ms),
              "resync asks since=0 at once");
        auto again = a.drain();
        CHECK(waitUntil([&] { auto d = a.drain(); again.insert(again.end(), d.begin(), d.end()); return !again.empty(); },
                        500ms) && again[0].reset, "the resync answer is a reset");
        a.stop();
    }
    {
        struct Blocking : transmit::IProfileChangesSource {
            std::mutex m;
            std::condition_variable cv;
            bool cancelled = false, entered = false;
            Page fetch(const std::string&, std::int64_t, int) override {
                std::unique_lock<std::mutex> lk(m);
                entered = true;
                cv.wait_for(lk, 5s, [&] { return cancelled; });
                Page p;
                p.status = 1;   // CANCELLED
                return p;
            }
            void cancel() override {
                std::lock_guard<std::mutex> lk(m);
                cancelled = true;
                cv.notify_all();
            }
        };
        auto src = std::make_unique<Blocking>();
        auto* b = src.get();
        transmit::ProfileSyncAgent a(fast(), std::move(src));
        a.start();
        waitUntil([&] { std::lock_guard<std::mutex> lk(b->m); return b->entered; }, 500ms);
        const auto t0 = Clock::now();
        a.stop();
        CHECK(ms(t0, Clock::now()) < 300, "stop cancels an in-flight fetch (%.0f ms)", ms(t0, Clock::now()));
    }
    std::printf("[f] drain -> apply to the gallery\n");
    {
        identity::InMemoryProfileGallery g;
        std::vector<float> v(8, 0.0f);
        v[0] = 1.0f;
        const auto u = g.addUnknown(v, 1);
        auto src = std::make_unique<FakeSource>();
        auto page = ok(9, 0, false);
        identity::SyncChange c;
        c.upsert.profile_id = "p-dad";
        c.upsert.display_name = "아빠";
        c.upsert.merged_from = {u};
        page.batch.changes.push_back(c);
        src->script = {page};
        transmit::ProfileSyncAgent a(fast(), std::move(src));
        a.start();
        CHECK(waitUntil([&] { return a.sinceVersion() == 9; }, 1000ms), "since 9");
        identity::SyncApplyResult r;
        identity::SyncApplyState st;
        for (const auto& b : a.drain()) r = identity::applyProfileChanges(g, b, st, 8);
        a.stop();
        CHECK(g.has("p-dad") && !g.has(u) && g.syncVersion() == 9 && g.syncCamera() == "cam-t" && r.remaps.size() == 1,
              "applied: %s -> p-dad, gallery version 9", u.c_str());
    }
    std::printf("[h] rebuild pair (Remove + Upsert with sub_embeddings) in one page -> drain -> apply\n");
    {
        auto unit = [](int i) {
            std::vector<float> v(8, 0.0f);
            v[static_cast<std::size_t>(i)] = 1.0f;
            return v;
        };
        auto subs = [](const identity::InMemoryProfileGallery& g, const std::string& id) {
            for (const auto& p : g.profiles()) if (p.id == id) return p.subs.size();
            return std::size_t{0};
        };
        identity::InMemoryProfileGallery g;
        auto src = std::make_unique<FakeSource>();
        auto* s = src.get();
        // 1쪽: 등록(후보 3개). 2쪽: 후보 하나를 뺀 다시 만들기 쌍(같은 version) + 못 쓰는 원소 1개
        auto first = ok(4, 0, false);
        identity::SyncChange reg;
        reg.version = 4;
        reg.upsert.profile_id = "p-dad";
        reg.upsert.display_name = "아빠";
        reg.upsert.sub_embeddings = {unit(0), unit(1), unit(2)};
        first.batch.changes.push_back(reg);
        auto second = ok(6, 0, false);
        identity::SyncChange rem, re;
        rem.version = re.version = 6;
        rem.remove = true;
        rem.upsert.profile_id = "p-dad";
        re.upsert.profile_id = "p-dad";
        re.upsert.display_name = "아빠";
        re.upsert.embedding = unit(0);
        re.upsert.sub_embeddings = {unit(0), std::vector<float>(3, 0.5f), unit(1)};
        second.batch.changes = {rem, re};
        s->script = {first};
        transmit::ProfileSyncAgent a(fast(), std::move(src));
        a.start();
        CHECK(waitUntil([&] { return a.sinceVersion() == 4; }, 1000ms), "since 4");
        identity::SyncApplyState st;
        identity::SyncApplyResult r;
        for (const auto& b : a.drain()) r = identity::applyProfileChanges(g, b, st, 8);
        CHECK(subs(g, "p-dad") == 3 && r.created_from_subs == 1 && g.syncVersion() == 4,
              "page 1 (since=0 -> reset): p-dad created from 3 sub_embeddings (subs %zu)", subs(g, "p-dad"));
        {
            std::lock_guard<std::mutex> lk(s->m);
            s->script = {second};
        }
        CHECK(waitUntil([&] { return a.sinceVersion() == 6; }, 2000ms), "since 6");
        const auto pages = a.drain();
        CHECK(pages.size() == 1 && pages[0].changes.size() == 2 && !pages[0].reset && pages[0].changes[0].remove &&
                  pages[0].changes[1].upsert.sub_embeddings.size() == 3,
              "the pair arrives as one page in order (pages %zu)", pages.size());
        for (const auto& b : pages) r = identity::applyProfileChanges(g, b, st, 8);
        a.stop();
        const auto gone = g.rank(unit(2), 1);
        CHECK(subs(g, "p-dad") == 2 && r.removed == std::vector<std::string>{"p-dad"} && r.created_from_subs == 1 &&
                  r.bad_vectors == 1 && g.syncVersion() == 6 && !gone.empty() && gone[0].score < 0.5f,
              "rebuild applied: p-dad has 2 subs, the removed candidate no longer matches, version 6 (subs %zu, bad %d)",
              subs(g, "p-dad"), r.bad_vectors);
    }
    std::printf("[i] RESOURCE_EXHAUSTED -> transient retry + rate-limited warn\n");
    {
        std::ostringstream log;
        auto sink = std::make_shared<spdlog::sinks::ostream_sink_mt>(log);
        auto prev = spdlog::default_logger();
        auto lg = std::make_shared<spdlog::logger>("psc", sink);
        lg->set_level(spdlog::level::warn);
        lg->flush_on(spdlog::level::warn);
        spdlog::set_default_logger(lg);
        auto count = [&log] {
            const std::string s = log.str();
            int n = 0;
            const char* key = "RESOURCE_EXHAUSTED";
            for (std::size_t at = s.find(key); at != std::string::npos; at = s.find(key, at + 1)) ++n;
            return n;
        };
        auto src = std::make_unique<FakeSource>();
        auto* s = src.get();
        s->script = {err(8), err(8), err(8), ok(2, 1, false), err(8), err(14)};
        transmit::ProfileSyncAgent a(fast(1), std::move(src));
        a.start();
        CHECK(waitUntil([&] { return a.sinceVersion() == 2; }, 3000ms), "the fetch succeeds after 3 RESOURCE_EXHAUSTED");
        const int first = count();
        {
            std::lock_guard<std::mutex> lk(s->m);
            CHECK(s->at.size() >= 4 && ms(s->at[0], s->at[1]) >= 35 && ms(s->at[1], s->at[2]) >= 75,
                  "RESOURCE_EXHAUSTED backs off like other transient failures");
        }
        CHECK(waitUntil([&] { return a.stats().transient >= 5; }, 3000ms), "2 more failures after the OK");
        a.stop();
        const auto stt = a.stats();
        spdlog::set_default_logger(prev);
        CHECK(stt.resource_exhausted == 4 && stt.transient >= 5, "stats resource_exhausted %lld (transient %lld)",
              stt.resource_exhausted, stt.transient);
        CHECK(first == 1 && count() == 2, "one warn per streak: 1 for the first three, 1 more after the OK (%d, %d)", first,
              count());
    }
    std::printf("[j] RESOURCE_EXHAUSTED that never clears -> the warn repeats every resource_warn_every\n");
    {
        std::ostringstream log;
        auto sink = std::make_shared<spdlog::sinks::ostream_sink_mt>(log);
        auto prev = spdlog::default_logger();
        auto lg = std::make_shared<spdlog::logger>("psc", sink);
        lg->set_level(spdlog::level::warn);
        lg->flush_on(spdlog::level::warn);
        spdlog::set_default_logger(lg);
        auto src = std::make_unique<FakeSource>();
        for (int i = 0; i < 200; ++i) src->script.push_back(err(8));
        auto pr = fast(1);
        pr.backoff_min = pr.backoff_max = 30ms;       // 30 ms 마다 실패
        pr.resource_warn_every = 300ms;               // warn 은 300 ms 에 한 번
        transmit::ProfileSyncAgent a(pr, std::move(src));
        const auto t0 = Clock::now();
        a.start();
        CHECK(waitUntil([&] { return a.stats().resource_exhausted >= 25; }, 5000ms), "25 failures in a row");
        a.stop();
        const double took = ms(t0, Clock::now());
        spdlog::set_default_logger(prev);
        const std::string s = log.str();
        int warns = 0;
        const char* key = "RESOURCE_EXHAUSTED";
        for (std::size_t at = s.find(key); at != std::string::npos; at = s.find(key, at + 1)) ++warns;
        // 첫 실패에 1회 + 300 ms 마다 1회: 걸린 시간으로 상·하한을 잡는다(부하로 느려져도 성립)
        const int upper = 1 + static_cast<int>(took / 300.0);
        CHECK(warns >= 2 && warns <= upper && warns < a.stats().resource_exhausted / 4,
              "the warn repeats, but only every 300 ms: %d warn(s) for %lld failure(s) in %.0f ms (at most %d)", warns,
              a.stats().resource_exhausted, took, upper);
    }
    std::printf("\nprofile_sync_check: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
