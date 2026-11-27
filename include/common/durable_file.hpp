#pragma once

// 전원 차단에도 "이전 파일 또는 새 파일" 둘 중 하나만 남게 하는 파일 교체 (POSIX).
//
// rename 만으로는 부족하다: ext4 지연 할당에서 데이터가 디스크에 닿기 전에 rename(메타데이터)이 먼저
// 기록되면, 전원 차단 뒤 길이 0 인 새 파일이 남을 수 있다. 그래서
//   tmp 에 쓰기 → fsync(tmp) → rename(tmp → path) → fsync(디렉터리)
// 순서를 지킨다. 디렉터리 fsync 는 rename 자체(디렉터리 엔트리)를 확정한다.
//
// 스레드: 함수 단위로 독립. 같은 path 를 두 스레드가 동시에 쓰지 않는 것은 호출자 책임.

#include <string>

namespace edge::common {

    // content 를 path + ".tmp" 에 쓰고 위 순서로 path 를 교체한다.
    // @return 성공 여부. 실패 시 tmp 는 지우고 기존 path 는 그대로.
    bool writeFileDurably(const std::string& path, const std::string& content,
                          std::string* error = nullptr);

    // 다른 라이브러리(cv::FileStorage 등)가 이미 다 쓴 tmp 를 fsync 한 뒤 path 로 교체한다.
    // @return 성공 여부. 실패 시 tmp 는 지우고 기존 path 는 그대로.
    bool commitTmpDurably(const std::string& tmp, const std::string& path,
                          std::string* error = nullptr);

}
