#include "transmit/redis_event_store.hpp"

#include <hiredis/hiredis.h>
#include <spdlog/spdlog.h>

#include <sys/time.h>

#include <cstring>
#include <string>
#include <utility>

namespace edge::transmit {
    namespace {
        // ── Lua 스크립트 (EVAL 로 원자 실행) ─────────────────────────────
        // Redis 는 스크립트 본문 sha 로 컴파일 결과를 캐시하므로 매번 EVAL 해도
        // 파싱 비용은 첫 회뿐. 본문 전송(수백 B)은 이벤트 빈도에서 무시 가능.

        // KEYS[1]=outbox, ARGV[1]=record, ARGV[2]=max_pending → 버린 수
        constexpr const char* kAppendLua =
            "local n = redis.call('RPUSH', KEYS[1], ARGV[1]) "
            "local max = tonumber(ARGV[2])"
            "if n > max then"
            "   redis.call('LTRIM', KEYS[1], n - max, -1) "
            "   return n - max "
            "end "
            "return 0";

        // KEYS[1]=outbox, ARGV[1]=expected → 1 제거 / 0 맨 앞이 다름(또는 비었음)
        constexpr const char* kRemoveLua =
            "local head = redis.call('LINDEX', KEYS[1], 0)"
            "if head ~= ARGV[1] then return 0 end "
            "redis.call('LPOP', KEYS[1]) "
            "return 1";

        // KEYS[1]=outbox, KEYS[2]=deadletter, ARGV[1]=expected, ARGV[2]=max_dead_letter
        // → 1 이동 / 0 맨 앞이 다름. LPOP + RPUSH 가 한 스크립트라 반쪽 이동 없음.
        constexpr const char* kDeadLetterLua =
            "local head = redis.call('LINDEX', KEYS[1], 0) "
            "if head ~= ARGV[1] then return 0 end "
            "redis.call('LPOP', KEYS[1]) "
            "local n = redis.call('RPUSH', KEYS[2], head) "
            "local max = tonumber(ARGV[2]) "
            "if n > max then redis.call('LTRIM', KEYS[2], n - max, -1) end "
            "return 1";

        // 위와 같되 dead-letter 에는 ARGV[3](호출자가 민감한 필드를 뺀 사본)을 넣는다.
        constexpr const char* kDeadLetterReplaceLua =
            "local head = redis.call('LINDEX', KEYS[1], 0) "
            "if head ~= ARGV[1] then return 0 end "
            "redis.call('LPOP', KEYS[1]) "
            "local n = redis.call('RPUSH', KEYS[2], ARGV[3]) "
            "local max = tonumber(ARGV[2]) "
            "if n > max then redis.call('LTRIM', KEYS[2], n - max, -1) end "
            "return 1";

        struct ReplyDeleter {
            void operator()(redisReply* r) const { if (r) freeReplyObject(r); }
        };

        using Reply = std::unique_ptr<redisReply, ReplyDeleter>;

        timeval toTimeval(std::chrono::milliseconds ms) {
            timeval tv{};
            tv.tv_sec = static_cast<decltype(tv.tv_sec)>(ms.count() / 1000);
            tv.tv_usec = static_cast<decltype(tv.tv_usec)>((ms.count() % 1000) * 1000);
            return tv;
        }
    } // namespace

    struct RedisEventStore::Impl {
        Params params;
        std::string outbox_key;
        std::string dead_key;
        redisContext* ctx = nullptr;

        bool ever_attempted = false;
        bool reported_down = false; // 강등 로그를 상태 전이 때 한 번만 남기려고
        std::chrono::steady_clock::time_point last_attempt{};

        std::uint64_t dropped = 0;
        std::uint64_t dead_lettered = 0;

        explicit Impl(Params p)
            : params(std::move(p)),
              outbox_key(params.key_prefix + ":outbox"),
              dead_key(params.key_prefix + ":deadletter") {
        }

        ~Impl() { disconnect(); }

        void disconnect() {
            if (ctx) {
                redisFree(ctx);
                ctx = nullptr;
            }
        }

        // detail 은 값으로 받는다: 호출자가 흔히 ctx->errstr 를 넘기는데, 그 버퍼는
        // ctx 안에 있어 disconnect()(redisFree) 뒤엔 dangling. 해제 전에 복사돼야 한다.
        void markDown(const char* what, std::string detail) {
            disconnect();
            if (!reported_down) {
                spdlog::warn("event store: redis unavailable ({}: {}) -> buffering off, "
                             "retry every {}ms",
                             what, detail, params.reconnect_interval.count());
                reported_down = true;
            }
        }

        bool connect() {
            ever_attempted = true;
            last_attempt = std::chrono::steady_clock::now();

            redisContext* c = redisConnectWithTimeout(
                params.host.c_str(), params.port, toTimeval(params.connect_timeout));
            if (!c) {
                markDown("connect", "cannot allocate context");
                return false;
            }
            if (c->err) {
                std::string err = c->errstr;
                redisFree(c);
                markDown("connect", std::move(err));
                return false;
            }
            // 명령 timeout: Redis 가 응답 없이 멈춰도 전송 워커가 무한 대기하지 않게.
            if (redisSetTimeout(c, toTimeval(params.command_timeout)) != REDIS_OK) {
                std::string err = c->errstr;
                redisFree(c);
                markDown("set timeout", std::move(err));
                return false;
            }
            ctx = c;

            // 연결만 되고 서버가 응답 못 하는 경우(로딩 중 등)를 여기서 걸러낸다.
            Reply pong(static_cast<redisReply*>(redisCommand(ctx, "PING")));
            if (!pong || pong->type == REDIS_REPLY_ERROR) {
                markDown("ping", pong ? pong->str : ctx ? ctx->errstr : "no reply");
                return false;
            }

            checkDurability();

            const std::int64_t pending = llen();
            spdlog::info("event store: redis {}:{} connected (key={}, pending={}, max={})",
                         params.host, params.port, outbox_key, pending, params.max_pending);
            reported_down = false;
            return true;
        }

        // appendonly 가 꺼져 있으면 Redis 재시작/정전 시 버퍼가 통째로 사라질 수 있다.
        // CONFIG 가 막혀 있는(rename-command) 환경도 있으니 실패는 무시.
        void checkDurability() {
            Reply r(static_cast<redisReply*>(redisCommand(ctx, "CONFIG GET appendonly")));
            if (!r || r->type != REDIS_REPLY_ARRAY || r->elements != 2 ||
                r->element[1]->type != REDIS_REPLY_STRING) {
                spdlog::info("event store: cannot read redis 'appendonly' (ignored)");
                return;
            }
            if (std::strcmp(r->element[1]->str, "yes") != 0) {
                spdlog::warn("event store: redis appendonly={} -> buffered events may be lost "
                             "on redis restart/power loss (set 'appendonly yes', "
                             "'appendfsync everysec')",
                             r->element[1]->str);
            }
        }

        // 연결 보장. 끊겨 있으면 reconnect_interval 마다만 재시도.
        bool ensure() {
            if (ctx) return true;
            if (ever_attempted &&
                std::chrono::steady_clock::now() - last_attempt < params.reconnect_interval)
                return false;
            return connect();
        }

        // 명령 실행 공통부. 전송 계층 오류(ctx->err)면 연결을 버리고 nullptr.
        // Redis 가 ERROR 응답(OOM, 스크립트 오류 등)을 주면 연결은 유지하고 nullptr.
        template <typename... Args>
        Reply command(const char* what, const char* fmt, Args... args) {
            if (!ensure()) return nullptr;
            Reply r(static_cast<redisReply*>(redisCommand(ctx, fmt, args...)));
            if (!r) {
                markDown(what, ctx ? ctx->errstr : "no context");
                return nullptr;
            }
            if (r->type == REDIS_REPLY_ERROR) {
                spdlog::warn("event store: redis {} error: {}", what, r->str);
                return nullptr;
            }
            return r;
        }

        std::int64_t llen() {
            Reply r(static_cast<redisReply*>(redisCommand(ctx, "LLEN %s", outbox_key.c_str())));
            if (!r || r->type != REDIS_REPLY_INTEGER) return -1;
            return r->integer;
        }
    };

    RedisEventStore::RedisEventStore(Params params)
        : impl_(std::make_unique<Impl>(std::move(params))) {
        // 생성 시 1회 연결 시도. 실패해도 객체는 유효(호출자는 직접 전송으로 시작).
        impl_->connect();
    }

    RedisEventStore::~RedisEventStore() = default;

    StoreStatus RedisEventStore::append(const std::string& record) {
        // %b: 바이너리 안전 인자 (DTO bytes 엔 NUL 이 들어 있다 — %s 쓰면 잘림)
        Reply r = impl_->command("append", "EVAL %s 1 %s %b %lld",
                                 kAppendLua, impl_->outbox_key.c_str(),
                                 record.data(), record.size(),
                                 static_cast<long long>(impl_->params.max_pending));
        if (!r || r->type != REDIS_REPLY_INTEGER) return StoreStatus::Error;
        if (r->integer > 0) {
            impl_->dropped += static_cast<std::uint64_t>(r->integer);
            spdlog::warn("event store: outbox full (max={}) -> dropped {} oldest (total={})",
                         impl_->params.max_pending, r->integer, impl_->dropped);
        }
        return StoreStatus::Ok;
    }

    PeekResult RedisEventStore::peekOldest() {
        PeekResult out;
        Reply r = impl_->command("peek", "LINDEX %s 0", impl_->outbox_key.c_str());
        if (!r) return out; // Error
        if (r->type == REDIS_REPLY_NIL) {
            out.status = StoreStatus::Empty;
            return out;
        }
        if (r->type != REDIS_REPLY_STRING) return out;
        out.status = StoreStatus::Ok;
        out.record.assign(r->str, r->len); // len 기준 복사(바이너리 안전)
        return out;
    }

    StoreStatus RedisEventStore::removeOldest(const std::string& expected) {
        Reply r = impl_->command("remove", "EVAL %s 1 %s %b",
                                 kRemoveLua, impl_->outbox_key.c_str(),
                                 expected.data(), expected.size());
        if (!r || r->type != REDIS_REPLY_INTEGER) return StoreStatus::Error;
        return r->integer == 1 ? StoreStatus::Ok : StoreStatus::Mismatch;
    }

    StoreStatus RedisEventStore::deadLetterOldest(const std::string& expected, const std::string& stored) {
        // 같은 bytes 면 한 번만 보낸다(레코드가 수백 KB 일 수 있다)
        Reply r = stored == expected
            ? impl_->command("dead-letter", "EVAL %s 2 %s %s %b %lld",
                             kDeadLetterLua,
                             impl_->outbox_key.c_str(), impl_->dead_key.c_str(),
                             expected.data(), expected.size(),
                             static_cast<long long>(impl_->params.max_dead_letter))
            : impl_->command("dead-letter", "EVAL %s 2 %s %s %b %lld %b",
                             kDeadLetterReplaceLua,
                             impl_->outbox_key.c_str(), impl_->dead_key.c_str(),
                             expected.data(), expected.size(),
                             static_cast<long long>(impl_->params.max_dead_letter),
                             stored.data(), stored.size());
        if (!r || r->type != REDIS_REPLY_INTEGER) return StoreStatus::Error;
        if (r->integer != 1) return StoreStatus::Mismatch;
        ++impl_->dead_lettered;
        return StoreStatus::Ok;
    }

    std::int64_t RedisEventStore::pendingCount() {
        Reply r = impl_->command("llen", "LLEN %s", impl_->outbox_key.c_str());
        if (!r || r->type != REDIS_REPLY_INTEGER) return -1;
        return r->integer;
    }

    bool RedisEventStore::available() const { return impl_->ctx != nullptr; }
    std::uint64_t RedisEventStore::droppedCount() const { return impl_->dropped; }
    std::uint64_t RedisEventStore::deadLetteredCount() const { return impl_->dead_lettered; }
}

