#pragma once

#include <sys/stat.h>
#include <sys/types.h>

namespace edge::common {

    /**
     * 비공개 디렉터리(0700)를 둘 부모로 믿을 수 있는지: 진짜 디렉터리이고, 소유자가 실행 사용자 또는 root 이며,
     * sticky bit(/tmp 의 1777 — 남의 항목을 지우거나 바꾸지 못함)가 있거나 group/other 쓰기 권한이 없다.
     *
     * 왜: 자식 디렉터리를 lstat 으로 확인한 뒤에도 그 안의 파일은 경로로 다시 연다. 부모가 sticky 없이 남에게
     * 쓰기 가능하면 확인과 사용 사이에 남이 자식을 rename·교체할 수 있다(TOCTOU). 소유자도 본다: sticky 여도
     * 부모의 주인은 그 안의 항목을 지우거나 바꿀 수 있다.
     *
     * @param ps  부모의 stat 결과(링크는 호출자가 따라감 — 사용자가 고른 경로라 대상 기준으로 판단).
     * @param me  실행 사용자(euid).
     * 클립 mux 임시 디렉터리($TMPDIR)와 클립 스풀 root 의 부모가 같은 규칙을 쓴다.
     */
    inline bool trustedParent(const struct stat& ps, uid_t me) {
        const bool trusted_owner = ps.st_uid == me || ps.st_uid == 0;
        const bool sticky = (ps.st_mode & S_ISVTX) != 0;
        const bool closed = (ps.st_mode & (S_IWGRP | S_IWOTH)) == 0;
        return S_ISDIR(ps.st_mode) && trusted_owner && (sticky || closed);
    }

}  // namespace edge::common
