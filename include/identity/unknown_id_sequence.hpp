#pragma once

#include <cstdint>
#include <string>

namespace edge::identity {

    /**
     * unknown-N 번호 발급기 — InMemoryProfileGallery 가 주입받는다 (nullable = 갤러리 내부 카운터, 기존 동작).
     *
     * 왜 필요한가: 번호는 발급 직후 UnknownDetected 로 서버에 나가고, 서버·대시보드는 (camera_id, unknown-N)
     *  으로 사람을 가리킨다 (REQ-02: 사용자가 이름을 붙이는 대상). 갤러리 파일은 정상 종료 때만 저장되므로
     *  크래시·kill -9·전원 차단 뒤에는 번호가 되돌아가 다른 사람에게 같은 번호가 붙는다.
     *
     * 계약:
     *  - next() 가 돌려준 번호는 다시 나오지 않는다 (영속 구현은 프로세스 재시작을 넘어서도).
     *  - raiseTo(n): 다음 번호를 최소 n 으로 끌어올린다 (갤러리 로드 결과 반영). 내려가지 않는다.
     *  - thread-safe 아님: 갤러리와 같은 orchestrator 스레드 전용.
     */
    class IUnknownIdSequence {
    public:
        virtual ~IUnknownIdSequence() = default;
        virtual int next() = 0;
        virtual void raiseTo(int min_next) = 0;
    };

    /**
     * 파일 영속 구현 — 블록 예약(hi/lo lease).
     *
     * 파일에는 "여기까지 예약됨" 값 H 하나만 있다. 발급 범위 [next, reserved) 를 다 쓰면 reserved 를
     * next + lease 로 먼저 디스크에 확정(fsync)한 뒤 발급한다 → 서버로 나간 번호는 항상 파일의 H 보다 작다.
     * 재시작은 H 부터 시작하므로 어떤 종료에서도 재사용이 없다. 크래시 뒤 공백은 최대 lease-1 (id 는 불투명).
     * 정상 종료 때 commit() 이 실제 next 를 써서 공백을 없앤다 (발급되지 않은 [next, H) 를 돌려받는 것뿐이라 안전).
     *
     * 왜 갤러리와 별도 파일: 갤러리를 일부러 지워도(시연 초기화 등) 카메라 수명 동안 번호가 단조 증가해야
     *  서버의 (camera_id, unknown-N) 이력과 겹치지 않는다. 처음부터 다시 하려면 두 파일을 함께 지운다.
     * 왜 Redis 가 아님: 내구성이 Redis 영속 설정(RDB 면 전원 차단 시 수 분치 유실)에 달리고, USE_REDIS=OFF
     *  빌드 폴백도 결국 파일이다. Redis 는 전송 버퍼(at-least-once) 용도로 둔다.
     *
     * 파일 형식: 한 줄 `spatialcam-unknown-seq v1 next=<N> crc=<crc32 hex>` (CRC 로 비트 손상 감지).
     * 깨진 파일: 진짜 값을 알 수 없으므로 start() 에서 max(갤러리 기준) + corrupt_jump 로 건너뛰고 즉시 재기록.
     * 쓰기 실패: 프로세스 안에서는 계속 단조 발급하고 블록마다 경고 (정체성 부가 기능 때문에 이벤트 감지를
     *  멈추지 않는다 — Re-ID 예외 시 Re-ID 만 끄는 기존 원칙과 같음). 그 세션은 재시작 시 재사용 위험이 있다.
     */
    class FileUnknownIdSequence : public IUnknownIdSequence {
    public:
        struct Params {
            std::string path;
            int lease = 16;            // 한 번에 예약할 번호 수 (1~1024)
            int corrupt_jump = 1000;   // 깨진 파일일 때 건너뛸 폭
        };

        enum class LoadState { NewFile, Loaded, Corrupt };
        struct LoadResult {
            LoadState state = LoadState::NewFile;
            int next = 0;               // 파일의 H (Corrupt/NewFile 이면 0)
            bool removed_tmp = false;   // 남아 있던 .tmp 를 지웠는지
            std::string error;          // Corrupt 사유
        };

        struct Stats {
            long long writes = 0;          // 성공한 파일 쓰기 (예약 + commit)
            long long write_failures = 0;
            double last_write_ms = 0.0;
            double max_write_ms = 0.0;
            double total_write_ms = 0.0;
        };

        explicit FileUnknownIdSequence(Params params);

        // 파일 읽기. 쓰지 않는다. 남은 .tmp 는 지운다.
        LoadResult load();
        // 갤러리 로드 뒤 호출: 깨진 파일이면 건너뛰기를 적용하고, 첫 블록을 예약(디스크 기록)한다.
        // @return 기록 성공 여부 (실패해도 발급은 계속된다)
        bool start();
        // 정상 종료: 실제 next 를 기록해 공백을 없앤다. @return 기록 성공 여부
        bool commit();

        int next() override;
        void raiseTo(int min_next) override;

        int peekNext() const { return next_; }
        int reserved() const { return reserved_; }
        const Stats& stats() const { return stats_; }
        const Params& params() const { return params_; }

        // 형식 도우미 (테스트용으로 공개)
        static std::string format(int next);
        static bool parse(const std::string& text, int& next, std::string* error);

    private:
        bool write(int value, const char* why);
        bool reserveBlock();

        Params params_;
        int next_ = 0;        // 다음에 발급할 번호
        int reserved_ = 0;    // 디스크에 확정된 예약 끝 (이 값 미만만 발급)
        bool corrupt_ = false;
        bool started_ = false;
        Stats stats_;
    };

}
