// RedisEventStore 자가 검증 + 지연 측정 도구 (edge_capture 와 분리).
//
//   event_store_check [host] [port]     기본 127.0.0.1 6379
//
// 실제 redis-server 에 붙어 FIFO / compare-and-pop / 용량 trim / dead-letter /
// 재생성 후 잔존 / 연결 불가 강등을 확인하고, 3.4KB 레코드 append·peek·remove
// 지연을 잰다. 테스트 키는 "edge-selftest:<pid>" 접두사를 쓰고 끝에 지운다
// (운영 키 edge:<camera>:* 는 건드리지 않음).

#include "transmit/redis_event_store.hpp"

#include <hiredis/hiredis.h>
#include <spdlog/spdlog.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace edge::transmit;
using Clock = std::chrono::steady_clock;

namespace {

    int g_fail = 0;
    void check(bool ok, const char* what) {
        std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what);
        if (!ok) ++g_fail;
    }

    // NUL 과 0xFF 를 포함한 레코드 → 바이너리 안전성(%b, len 기준 복사) 확인
    std::string rec(int i, std::size_t size = 32) {
        std::string s(size, '\0');
        for (std::size_t k = 0; k < size; ++k) s[k] = static_cast<char>((i * 31 + k) & 0xFF);
        s[0] = static_cast<char>(i);
        s[1] = '\0';
        return s;
    }

    long long rawLlen(redisContext* c, const std::string& key) {
        auto* r = static_cast<redisReply*>(redisCommand(c, "LLEN %s", key.c_str()));
        long long n = (r && r->type == REDIS_REPLY_INTEGER) ? r->integer : -1;
        if (r) freeReplyObject(r);
        return n;
    }

    std::string rawLindex(redisContext* c, const std::string& key, int idx) {
        auto* r = static_cast<redisReply*>(redisCommand(c, "LINDEX %s %d", key.c_str(), idx));
        std::string out;
        if (r && r->type == REDIS_REPLY_STRING) out.assign(r->str, r->len);
        if (r) freeReplyObject(r);
        return out;
    }

    void rawDel(redisContext* c, const std::string& prefix) {
        for (const char* suf : {":outbox", ":deadletter"}) {
            auto* r = static_cast<redisReply*>(
                redisCommand(c, "DEL %s", (prefix + suf).c_str()));
            if (r) freeReplyObject(r);
        }
    }

    double pct(std::vector<double> v, double p) {
        std::sort(v.begin(), v.end());
        return v[static_cast<std::size_t>(p * (v.size() - 1))];
    }

}  // namespace

int main(int argc, char** argv) {
    const std::string host = argc > 1 ? argv[1] : "127.0.0.1";
    const int port = argc > 2 ? std::atoi(argv[2]) : 6379;
    const std::string prefix = "edge-selftest:" + std::to_string(::getpid());

    redisContext* raw = redisConnect(host.c_str(), port);
    if (!raw || raw->err) {
        std::printf("cannot connect to redis %s:%d (%s)\n", host.c_str(), port,
                    raw ? raw->errstr : "alloc");
        return 2;
    }
    rawDel(raw, prefix);

    RedisEventStore::Params p;
    p.host = host;
    p.port = port;
    p.key_prefix = prefix;

    std::printf("1. FIFO / binary-safe\n");
    {
        RedisEventStore s(p);
        check(s.available(), "connected");
        check(s.peekOldest().status == StoreStatus::Empty, "empty -> Empty");
        for (int i = 0; i < 5; ++i) s.append(rec(i));
        check(s.pendingCount() == 5, "pending = 5");
        auto h = s.peekOldest();
        check(h.status == StoreStatus::Ok && h.record == rec(0), "peek = oldest (bytes equal incl. NUL)");
        check(s.pendingCount() == 5, "peek does not remove");
        check(s.removeOldest(h.record) == StoreStatus::Ok, "remove oldest");
        check(s.peekOldest().record == rec(1), "next = rec1");
    }

    std::printf("2. compare-and-pop\n");
    {
        RedisEventStore s(p);
        check(s.pendingCount() == 4, "survives store re-creation (pending = 4)");
        check(s.removeOldest(rec(99)) == StoreStatus::Mismatch, "wrong expected -> Mismatch");
        check(s.pendingCount() == 4, "nothing removed on Mismatch");
    }
    rawDel(raw, prefix);

    std::printf("3. capacity (max_pending = 3)\n");
    {
        auto q = p;
        q.max_pending = 3;
        RedisEventStore s(q);
        for (int i = 0; i < 5; ++i) s.append(rec(i));
        check(s.pendingCount() == 3, "pending capped at 3");
        check(s.droppedCount() == 2, "dropped = 2");
        check(s.peekOldest().record == rec(2), "oldest two dropped (head = rec2)");

        // peek 후 용량 초과로 head 가 밀려나면, remove 가 아직 안 보낸 레코드를 지우면 안 된다
        auto head = s.peekOldest().record;
        s.append(rec(5));   // rec2 밀려남
        check(s.removeOldest(head) == StoreStatus::Mismatch, "head pushed out -> Mismatch");
        check(s.peekOldest().record == rec(3) && s.pendingCount() == 3, "unsent rec3 kept");
    }
    rawDel(raw, prefix);

    std::printf("4. dead-letter\n");
    {
        auto q = p;
        q.max_dead_letter = 2;
        RedisEventStore s(q);
        for (int i = 0; i < 4; ++i) s.append(rec(i));
        for (int i = 0; i < 3; ++i) {
            auto h = s.peekOldest().record;
            s.deadLetterOldest(h);
        }
        check(s.pendingCount() == 1, "outbox 4 -> 1");
        check(rawLlen(raw, prefix + ":deadletter") == 2, "deadletter capped at 2");
        check(s.deadLetteredCount() == 3, "dead-lettered = 3");
        check(s.deadLetterOldest(rec(99)) == StoreStatus::Mismatch, "wrong expected -> Mismatch");
        check(s.pendingCount() == 1, "nothing moved on Mismatch");
        // 바꿔 넣기(장면을 뺀 사본): 꺼내는 비교는 원본, dead-letter 에 들어가는 것은 사본
        const std::string head = s.peekOldest().record;
        check(s.deadLetterOldest(rec(99), "stripped") == StoreStatus::Mismatch && s.pendingCount() == 1,
              "replacement: wrong expected -> Mismatch, nothing moved");
        check(s.deadLetterOldest(head, "stripped") == StoreStatus::Ok && s.pendingCount() == 0,
              "replacement: head removed from the outbox");
        check(rawLindex(raw, prefix + ":deadletter", -1) == "stripped" && rawLlen(raw, prefix + ":deadletter") == 2,
              "replacement: dead-letter holds the replacement bytes (cap still applies)");
        check(s.deadLetteredCount() == 4, "dead-lettered = 4");
        // 실제 모양: 원본 110 KB·사본 20 KB, 둘 다 NUL 이 섞인 binary(합성 bytes). 사본이 한 바이트도 안 바뀌고 들어가야 한다
        std::string big(110 * 1024, '\0'), small(20 * 1024, '\0');
        for (std::size_t i = 0; i < big.size(); ++i) big[i] = static_cast<char>((i * 31 + 7) & 0xff);
        for (std::size_t i = 0; i < small.size(); ++i) small[i] = static_cast<char>((i * 17 + 3) & 0xff);
        s.append(big);
        s.append(rec(7));
        check(s.deadLetterOldest(big, small) == StoreStatus::Ok && s.peekOldest().record == rec(7) && s.pendingCount() == 1,
              "replacement (binary 110 KB -> 20 KB): head removed, next record is the head");
        check(rawLindex(raw, prefix + ":deadletter", -1) == small && rawLindex(raw, prefix + ":deadletter", 0) == "stripped" &&
                  rawLlen(raw, prefix + ":deadletter") == 2,
              "replacement (binary): dead-letter holds the 20 KB copy byte for byte, the original is not in Redis");
    }
    rawDel(raw, prefix);

    std::printf("5. redis unreachable -> Error, fast\n");
    {
        auto q = p;
        q.port = 1;   // 아무도 안 듣는 포트
        RedisEventStore s(q);
        check(!s.available(), "not available");
        const auto t0 = Clock::now();
        bool all_err = true;
        for (int i = 0; i < 100; ++i) {
            all_err &= s.append(rec(i)) == StoreStatus::Error;
            all_err &= s.peekOldest().status == StoreStatus::Error;
        }
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        check(all_err, "all ops -> Error");
        check(s.pendingCount() == -1, "pendingCount = -1");
        std::printf("       200 ops while down: %.2f ms (reconnect throttled)\n", ms);
        check(ms < 100.0, "no reconnect storm (< 100 ms)");
    }

    std::printf("5b. redis accepts TCP but never answers -> throttled, not stuck\n");
    {
        // listen 만 하고 accept/응답 안 하는 소켓: TCP 연결은 커널이 맺어 주지만
        // PING 은 command_timeout 까지 응답이 없다(멈춘 Redis 와 같은 증상).
        // throttle 이 없으면 매 호출이 connect+timeout(~500ms)에 묶인다.
        int ls = ::socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        a.sin_port = 0;
        socklen_t len = sizeof(a);
        const bool ok_sock = ls >= 0 &&
            ::bind(ls, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0 &&
            ::listen(ls, 64) == 0 &&
            ::getsockname(ls, reinterpret_cast<sockaddr*>(&a), &len) == 0;
        check(ok_sock, "dummy listener up");
        if (ok_sock) {
            auto q = p;
            q.port = ntohs(a.sin_port);
            const auto t0 = Clock::now();
            RedisEventStore s(q);   // 생성자 1회 시도: ~command_timeout
            const double ctor_ms =
                std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            const auto t1 = Clock::now();
            bool all_err = true;
            for (int i = 0; i < 10; ++i) all_err &= s.append(rec(i)) == StoreStatus::Error;
            const double ops_ms =
                std::chrono::duration<double, std::milli>(Clock::now() - t1).count();
            std::printf("       ctor %.0f ms, then 10 appends %.2f ms\n", ctor_ms, ops_ms);
            check(!s.available() && all_err, "unresponsive -> Error");
            check(ctor_ms < 2000.0, "first attempt bounded by timeouts");
            check(ops_ms < 100.0, "later ops throttled (no connect per call)");
        }
        if (ls >= 0) ::close(ls);
    }

    std::printf("6. latency, 3400 B record, N=1000 (append / peek / remove)\n");
    {
        RedisEventStore s(p);
        const std::string big = rec(7, 3400);
        std::vector<double> a, pk, rm;
        for (int i = 0; i < 1000; ++i) {
            auto t0 = Clock::now();
            s.append(big);
            auto t1 = Clock::now();
            auto h = s.peekOldest();
            auto t2 = Clock::now();
            s.removeOldest(h.record);
            auto t3 = Clock::now();
            a.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            pk.push_back(std::chrono::duration<double, std::micro>(t2 - t1).count());
            rm.push_back(std::chrono::duration<double, std::micro>(t3 - t2).count());
        }
        auto line = [](const char* n, const std::vector<double>& v) {
            std::printf("       %-7s median %7.1f us  p99 %7.1f us  max %7.1f us\n",
                        n, pct(v, 0.5), pct(v, 0.99), *std::max_element(v.begin(), v.end()));
        };
        line("append", a);
        line("peek", pk);
        line("remove", rm);
        check(s.pendingCount() == 0, "outbox drained");
    }

    // UnknownDetected 레코드는 scene_jpeg(post-freeze F) 로 커졌다: 보통 50–110 KB, 크기 상한은 없다
    // (CLIP_WIDTH/HEIGHT 를 키우면 수백 KB). 저장소에 값 크기 상한은 없다(개수 상한뿐) → 큰 값도 그대로 왕복하는지 확인. 합성 bytes.
    std::printf("7. large record (UnknownDetected with scene_jpeg): 100 KB / 600 KB, N=50\n");
    for (const std::size_t size : {std::size_t{100} * 1024, std::size_t{600} * 1024}) {
        RedisEventStore s(p);
        const std::string big = rec(11, size);
        std::vector<double> a, pk, rm;
        bool same = true;
        for (int i = 0; i < 50; ++i) {
            auto t0 = Clock::now();
            const bool ok = s.append(big) == StoreStatus::Ok;
            auto t1 = Clock::now();
            auto h = s.peekOldest();
            auto t2 = Clock::now();
            same = same && ok && h.status == StoreStatus::Ok && h.record == big;
            // 짝수 = 전송 성공(remove), 홀수 = 서버 거부(dead-letter) 경로
            const StoreStatus st = i % 2 == 0 ? s.removeOldest(h.record) : s.deadLetterOldest(h.record);
            auto t3 = Clock::now();
            same = same && st == StoreStatus::Ok;
            a.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            pk.push_back(std::chrono::duration<double, std::micro>(t2 - t1).count());
            rm.push_back(std::chrono::duration<double, std::micro>(t3 - t2).count());
        }
        std::printf("       %zu KB: append median %.0f us max %.0f us | peek median %.0f us max %.0f us | "
                    "remove/dead-letter median %.0f us max %.0f us\n", size / 1024, pct(a, 0.5),
                    *std::max_element(a.begin(), a.end()), pct(pk, 0.5), *std::max_element(pk.begin(), pk.end()),
                    pct(rm, 0.5), *std::max_element(rm.begin(), rm.end()));
        check(same, "large record: append / peek (bytes equal) / remove / dead-letter all ok");
        check(s.pendingCount() == 0 && rawLlen(raw, prefix + ":deadletter") == 25, "outbox drained, 25 dead-lettered");
        rawDel(raw, prefix);
    }

    rawDel(raw, prefix);
    redisFree(raw);
    std::printf(g_fail ? "\nFAILED: %d\n" : "\nALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}