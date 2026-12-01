#include "identity/unknown_id.hpp"

#include <cerrno>
#include <cstdio>
#include <random>

#include <sys/random.h>

namespace edge::identity {

    std::uint64_t randomUnknownBits() {
        std::uint64_t v = 0;
        auto* p = reinterpret_cast<unsigned char*>(&v);
        std::size_t got = 0;
        while (got < sizeof(v)) {
            const ssize_t n = ::getrandom(p + got, sizeof(v) - got, 0);
            if (n > 0) {
                got += static_cast<std::size_t>(n);
                continue;
            }
            if (n < 0 && errno == EINTR) continue;
            break;   // 커널이 getrandom 을 지원하지 않는 등 → 대체 경로
        }
        if (got == sizeof(v)) return v;
        std::random_device rd;   // libstdc++ Linux: /dev/urandom 또는 RDRAND
        return (static_cast<std::uint64_t>(rd()) << 32) ^ static_cast<std::uint64_t>(rd());
    }

    std::string formatUnknownId(std::uint64_t bits) {
        char hex[17];
        std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(bits));
        return std::string(kUnknownIdPrefix) + hex;
    }

    bool isRandomUnknownId(std::string_view id) {
        if (id.size() != kUnknownIdPrefix.size() + 16 || id.substr(0, kUnknownIdPrefix.size()) != kUnknownIdPrefix)
            return false;
        for (const char c : id.substr(kUnknownIdPrefix.size()))
            if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
        return true;
    }

    bool isLegacyUnknownId(std::string_view id) {
        // 예전 순번은 최대 1억(100000000, 9자리 — 옛 시퀀스 상한·옛 갤러리 파서 상한)이라 16자리 새 형식과
        // 겹치지 않는다.
        // 무작위 16진수가 우연히 숫자로만 이뤄질 수 있으므로(약 5e-4) 길이로 구분해야 한다.
        if (id.size() <= kUnknownIdPrefix.size() || id.size() > kUnknownIdPrefix.size() + 9 ||
            id.substr(0, kUnknownIdPrefix.size()) != kUnknownIdPrefix)
            return false;
        for (const char c : id.substr(kUnknownIdPrefix.size()))
            if (c < '0' || c > '9') return false;
        return true;
    }

}
