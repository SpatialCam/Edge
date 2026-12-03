#pragma once

#include <sys/stat.h>
#include <sys/types.h>

namespace edge::common {

    /**
     * 비공개 디렉터리(0700)를 둘 부모로 믿을 수 있는지: 진짜 디렉터리이고, 소유자가 실행 사용자 또는 root 이며,
     * sticky bit(/tmp 의 1777 — 남의 항목을 지우거나 바꾸지 못함)가 있거나 남이 쓸 수 없다(아래 group 규칙).
     *
     * 왜: 자식 디렉터리를 lstat 으로 확인한 뒤에도 그 안의 파일은 경로로 다시 연다. 부모가 sticky 없이 남에게
     * 쓰기 가능하면 확인과 사용 사이에 남이 자식을 rename·교체할 수 있다(TOCTOU). 소유자도 본다: sticky 여도
     * 부모의 주인은 그 안의 항목을 지우거나 바꿀 수 있다.
     *
     * group 쓰기는 그 group 이 실행 사용자의 기본 group(egid)일 때만 허용한다: Ubuntu 기본(USERGROUPS_ENAB, umask
     * 002)에서는 사용자마다 자기 이름의 group 이라 group 쓰기(775)가 남에게 열린 것이 아니다. 기본 경로
     * data/clip_spool 의 data/ 가 바로 이 775 로 만들어진다(post-freeze 리뷰: 이것을 막으면 기존 스풀이 메모리로
     * 강등되고 남은 클립이 복구되지 않음). 대가: 기본 group 을 여럿이 쓰는 기기에서는 그 group 원이 바꿀 수 있다.
     *
     * @param ps  부모의 stat 결과(링크는 호출자가 따라감 — 사용자가 고른 경로라 대상 기준으로 판단).
     * @param me  실행 사용자(euid).
     * @param my_gid  실행 사용자의 기본 group(egid).
     * 클립 mux 임시 디렉터리($TMPDIR)와 클립 스풀 root 의 부모가 같은 규칙을 쓴다.
     */
    inline bool trustedParent(const struct stat& ps, uid_t me, gid_t my_gid) {
        const bool trusted_owner = ps.st_uid == me || ps.st_uid == 0;
        const bool sticky = (ps.st_mode & S_ISVTX) != 0;
        const bool group_ok = (ps.st_mode & S_IWGRP) == 0 || ps.st_gid == my_gid;
        const bool closed = (ps.st_mode & S_IWOTH) == 0 && group_ok;
        return S_ISDIR(ps.st_mode) && trusted_owner && (sticky || closed);
    }

}  // namespace edge::common
