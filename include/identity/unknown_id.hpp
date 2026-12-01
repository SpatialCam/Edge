#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace edge::identity {

    /**
     * Unknown 로컬 ID: "unknown-" + 64비트 무작위 값의 소문자 16진수 16자리 (고정 24자).
     *   예) unknown-3f9a0c17e2b84d56
     *
     * 왜 무작위인가 (사용자 결정 2026-12-01): 예전 unknown-N(순번)은 재설치·갤러리 초기화·다른 카메라마다
     * 같은 번호가 다시 나와, 서버·대시보드가 (camera, unknown-N) 로 서로 다른 사람을 같은 사람처럼 묶었다
     * (통합 시험에서 unknown-0 이 3명 → "비슷한 후보" 오선택). 번호를 디스크에 예약해 막던 시퀀스 파일
     * 대신, 겹칠 확률이 사실상 0 인 무작위 값으로 뿌리에서 없앤다. 서버·proto 는 id 를 불투명 문자열로 다룬다.
     *
     * 난수원: getrandom(2)(커널 CSPRNG)에서 매번 8바이트. 실패하면 std::random_device.
     * 시각 등으로 시딩한 엔진은 쓰지 않는다 — 같은 시드면 같은 수열이 나와 재사용 문제가 되돌아온다.
     */
    inline constexpr std::string_view kUnknownIdPrefix = "unknown-";

    std::uint64_t randomUnknownBits();
    std::string formatUnknownId(std::uint64_t bits);

    // 새 형식인가: "unknown-" + 정확히 16자리 소문자 16진수
    bool isRandomUnknownId(std::string_view id);
    // 예전 형식인가: "unknown-" + 십진수 1~9자리 (갤러리·서버에 남아 있는 기존 id — 그대로 둔다)
    bool isLegacyUnknownId(std::string_view id);

}
