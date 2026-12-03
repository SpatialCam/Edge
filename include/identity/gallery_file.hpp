#pragma once

#include <cstddef>
#include <string>

namespace edge::identity {
    class InMemoryProfileGallery;

    /**
     * 갤러리 파일 영속화 (YAML, cv::FileStorage).
     *
     * 왜 YAML / FileStorage:
     *  - 이미 의존하는 OpenCV core 에 있다 → 새 라이브러리 없음.
     *  - 사람이 편집 가능 → 시연용 Known 등록 경로: 저장된 파일에서
     *      id: "unknown-3f9a0c17e2b84d56"  ->  id: "seungjun",  known: 1,  label: "성준"
     *    으로 고치고 재시작하면 그 사람이 ResolvedKnown 으로 인식된다.
     *    (정식 경로는 서버 등록 → SyncService 동기화. 이 파일은 그 전까지의 대체 + 오프라인 백업)
     *
     * 저장 내용: 프로필별 id / known / label / observations / sum(감쇠 합, 512 float).
     *  v2(멀티 프로토타입): sum 대신 subs: [ {observations, sum}, ... ]. 하위 벡터가 2개 이상인 프로필이 있을 때만
     *  v2 로 쓰고, 아니면 v1 그대로 쓴다(예전 엣지로 롤백해도 읽힘). 읽기는 v1·v2 모두.
     *  v1 의 id 규칙: Unknown id 가 무작위(unknown-<16 hex>)로 바뀌었지만 id 는 문자열이라 형식 변경이
     *  없다. 예전 unknown-N 과 새 id 가 한 파일에 섞여도 된다. next_unknown(예전 카운터)은 읽은 값을
     *  그대로 다시 쓴다 → 예전 엣지로 롤백해도 이 파일을 읽고 옛 번호와 겹치지 않게 이어 간다.
     *  prototype 은 sum 에서 다시 계산되므로 저장하지 않는다 (중복 = 불일치 위험).
     *  타임스탬프는 저장하지 않는다: 프로세스 내 시각은 steady_clock(부팅 기준)이라
     *  재시작 후에는 비교 의미가 없다. 복원된 프로필은 last_seen=0 → Top-N 축출 시
     *  이전 세션 Unknown 이 이번 세션 Unknown 보다 먼저 빠진다 (의도된 동작).
     *
     * 안전:
     *  - 저장은 임시 파일에 쓴 뒤 fsync → rename → 디렉터리 fsync (common/durable_file).
     *    중간에 죽거나 전원이 끊겨도 기존 파일 또는 새 파일 중 하나가 온전히 남는다.
     *  - 로드는 형식/버전/차원/중복 id 를 검사하고, 하나라도 틀리면 전부 거부한다
     *    (반쯤 로드된 갤러리로 돌다가 그 상태를 저장해 원본을 덮어쓰는 사고 방지).
     */
    struct GalleryLoadResult {
        bool ok = false;           // 파일이 없거나(=새 갤러리) 정상 로드면 true
        bool file_found = false;
        std::size_t profiles = 0;
        std::size_t known = 0;
        std::string error;         // ok == false 일 때 원인
    };

    // 빈 갤러리에만 로드한다 (이미 프로필이 있으면 실패).
    GalleryLoadResult loadGallery(const std::string& path, InMemoryProfileGallery& gallery);

    // @return 파일이 새 내용으로 바뀌었는지. false 면 error 에 원인 (기존 파일 그대로).
    //         true 인데 error 가 채워져 있으면 "교체는 됐지만 디렉터리 fsync 실패"(전원 차단 시 이전 내용 가능) 경고.
    bool saveGallery(const std::string& path, const InMemoryProfileGallery& gallery,
                     std::string* error = nullptr);
}