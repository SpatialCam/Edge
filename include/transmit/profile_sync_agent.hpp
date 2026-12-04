#pragma once

#include "identity/profile_sync_apply.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace edge::transmit {

    /**
     * 서버 프로필 변경분 한 페이지 가져오기 — ProfileSyncAgent 가 의존하는 추상(gRPC 구현은 GrpcProfileChangesSource).
     * 상태는 gRPC 코드로 돌려준다(분류는 agent 가). 스레드: agent 스레드 하나만 부른다.
     */
    class IProfileChangesSource {
    public:
        struct Page {
            int status = 0;                 // gRPC status code (0 = OK)
            std::string message;            // 실패 사유(로그용, 비밀값 없음)
            identity::SyncBatch batch;      // OK 일 때: changes / version / reset (camera_id 는 agent 가 채움)
            bool has_more = false;
        };
        virtual ~IProfileChangesSource() = default;
        virtual Page fetch(const std::string& camera_id, std::int64_t since_version, int max_changes) = 0;
        // 진행 중인 fetch 를 끊는다(다른 스레드에서, 종료용). 끊긴 fetch 는 실패 status 로 돌아온다. 기본: 아무것도 안 함.
        virtual void cancel() {}
    };

    /**
     * 서버→엣지 프로필 동기화 폴링 스레드 (post-freeze G 4단계). gRPC 를 모른다.
     *
     * - 주기 period(10 s, proto 권장). has_more 면 기다리지 않고 바로 다음 페이지(한 사이클 max_pages 까지).
     * - 받은 페이지는 순서대로 받은함에 넣기만 한다. 적용(갤러리·graph)은 orchestrator 스레드가 drain() 으로 꺼내서
     *   (갤러리 thread-safe 아님). since 는 페이지를 넣는 즉시 다음 값으로 — 적용·저장 전에 죽으면 파일의 옛 version 으로
     *   다시 받는다(적용은 멱등, proto 계약).
     * - 실패 분류: UNAVAILABLE·DEADLINE_EXCEEDED·RESOURCE_EXHAUSTED = 일시(backoff 1 s → 최대 60 s),
     *   RESOURCE_EXHAUSTED 는 warn 도 남긴다(연속 실패의 첫 1회 + resource_warn_every 마다): 서버 과부하일 수도 있지만
     *   응답이 수신 상한(8 MiB)을 넘은 것이면 같은 요청이 계속 실패해 동기화가 멈춘다 — 조용히 넘기지 않는다.
     *   UNAUTHENTICATED = 자격 증명(60 s), UNIMPLEMENTED = 서버 미구현(300 s, 첫 1회만 warn — 보관 중 프로필로 계속 동작),
     *   그 외 = 60 s warn.
     * - 시작 since = 갤러리에 저장된 version. 저장된 camera 가 지금 camera 와 다르면 0(다른 카메라의 갤러리 파일).
     * - since=0 응답은 서버 전체 목록이므로 그 순서의 첫 페이지를 reset 으로 표시한다(적용 쪽이 안 온 서버 프로필을 정리).
     * - requestResync(): 적용 쪽이 batch 를 거부했을 때 — 받은함을 비우고 since=0 부터 다시(전체 목록 = reset).
     * - 받은함에 넣으면 on_queued 를 부른다(lock 밖, agent 스레드) — 입력이 끊겨 프레임이 없어도 orchestrator 를 깨우게.
     */
    class ProfileSyncAgent {
    public:
        struct Params {
            std::string camera_id;
            std::int64_t start_version = 0;
            std::chrono::milliseconds period{10000};
            std::chrono::milliseconds backoff_min{1000}, backoff_max{60000};
            std::chrono::milliseconds unauth_retry{60000}, unimplemented_retry{300000}, error_retry{60000};
            int max_changes = 0;      // 0 = 서버 기본
            int max_pages = 20;       // 한 사이클 페이지 상한(무한 루프 방지)
            std::chrono::milliseconds resource_warn_every{300000};   // RESOURCE_EXHAUSTED 가 이어질 때 warn 간격
        };
        struct Stats {
            long long fetches = 0, ok = 0, transient = 0, unauth = 0, unimplemented = 0, errors = 0, pages_queued = 0;
            long long resource_exhausted = 0;   // transient 중 RESOURCE_EXHAUSTED (응답이 수신 상한을 넘었을 수 있다)
        };

        ProfileSyncAgent(Params p, std::unique_ptr<IProfileChangesSource> source);
        ~ProfileSyncAgent();   // stop() + join
        ProfileSyncAgent(const ProfileSyncAgent&) = delete;
        ProfileSyncAgent& operator=(const ProfileSyncAgent&) = delete;

        void start();
        void stop();
        // 받은함에 페이지를 넣은 뒤 부를 함수(입력 끊김 중에도 적용되게 orchestrator 깨우기). 그 대상보다 먼저 stop() 할 것.
        void setOnQueued(std::function<void()> f);
        void requestResync();
        // 받은 페이지를 순서대로 꺼낸다(orchestrator 스레드). 비었으면 빈 벡터 — 원자 플래그로 싸게 확인.
        std::vector<identity::SyncBatch> drain();
        std::int64_t sinceVersion() const { return since_.load(); }
        Stats stats() const;

    private:
        void run();
        bool waitFor(std::chrono::milliseconds d);   // stop 이면 false

        Params p_;
        std::unique_ptr<IProfileChangesSource> src_;
        std::atomic<std::int64_t> since_{0};
        std::atomic<bool> has_inbox_{false};
        bool resync_ = false;          // m_ 아래
        std::function<void()> on_queued_;   // m_ 아래
        mutable std::mutex m_;
        std::condition_variable cv_;
        bool stop_ = false;
        std::vector<identity::SyncBatch> inbox_;
        Stats st_;
        std::thread t_;
    };
}
