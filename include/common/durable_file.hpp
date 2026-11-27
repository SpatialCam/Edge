#pragma once

// 전원 차단에도 "이전 파일 또는 새 파일" 둘 중 하나만 남게 하는 파일 교체 (POSIX).
//
// rename 만으로는 부족하다: ext4 지연 할당에서 데이터가 디스크에 닿기 전에 rename(메타데이터)이 먼저
// 기록되면, 전원 차단 뒤 길이 0 인 새 파일이 남을 수 있다. 그래서
//   tmp 에 쓰기 → fsync(tmp) → rename(tmp → path) → fsync(디렉터리)
// 순서를 지킨다. 디렉터리 fsync 는 rename 자체(디렉터리 엔트리)를 확정한다.
//
// 스레드/프로세스: 함수 단위로 독립. 같은 path 를 두 스레드나 두 프로세스가 동시에 쓰지 않는 것은 호출자
// 책임이다 (같은 path.tmp 를 함께 쓰면 내용이 섞인다). 엣지는 카메라당 프로세스 하나를 전제한다.

#include <string>

namespace edge::common {

    enum class DurableWrite {
        Failed,              // path 는 이전 내용 그대로 (tmp 는 지움)
        ReplacedNotSynced,   // path 는 새 내용이지만 디렉터리 fsync 실패 → 전원 차단 시 이전 내용으로 돌아갈 수 있음
        Durable,             // path 는 새 내용이고 전원 차단에도 유지
    };

    // content 를 path + ".tmp" 에 쓰고 위 순서로 path 를 교체한다.
    DurableWrite writeFileDurably(const std::string& path, const std::string& content,
                                  std::string* error = nullptr);

    // 다른 라이브러리(cv::FileStorage 등)가 이미 다 쓴 tmp 를 fsync 한 뒤 path 로 교체한다.
    DurableWrite commitTmpDurably(const std::string& tmp, const std::string& path,
                                  std::string* error = nullptr);

    // 두 경로가 같은 파일을 가리키는가 (존재하지 않아도 정규화해 비교: ., .., 중복 / , 상대 경로, 심볼릭 링크).
    bool samePath(const std::string& a, const std::string& b);

}
