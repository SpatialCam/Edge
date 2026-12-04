#pragma once

#include <cstdint>
#include <deque>
#include <functional>
#include <filesystem>
#include <map>
#include <mutex>
#include <optional>
#include <string>

namespace edge::clip {

    /**
     * 업로드 대기 클립의 디스크 스풀 (write-ahead: 모든 클립을 먼저 디스크에 → 전송 → 성공 시 삭제).
     *
     * 저장 단위는 불투명 bytes 두 개: meta(직렬화된 ClipHeader — 형식은 업로더가 정함)와 payload(faststart MP4 또는 raw H.264).
     * 스풀은 proto 를 모른다 → 저장 엔진과 전송 형식이 분리된다(IEventStore 와 같은 원칙).
     *
     * 디렉터리:
     *   tmp/      쓰는 중. 재시작 시 전부 삭제.
     *   pending/  완성본. <name><ext>(payload) + <name>.hdr(meta). **.hdr 가 있어야 완성** —
     *             payload 를 먼저, .hdr 를 나중에 rename 한다(두 파일을 한 번에 원자적으로 옮길 수 없으므로
     *             순서 자체를 commit 표시로 쓴다). 재시작 시 .hdr 없는 payload 는 반쪽 commit → 삭제.
     *   dead/     영구 실패(서버가 형식 위반으로 거부). 개수 상한, 넘으면 오래된 것부터 삭제.
     * name = <event_wall_ms 13자리 zero-pad>_<event_id> → 사전순 = 발생 시간순.
     *
     * 전송 순서(next): 이번 실행에서 들어와 아직 실패한 적 없는 것(fresh) 중 **최신** → 메모리(디스크 장애 중
     * 받은 것) 오래된 순 → 디스크 backlog **오래된 순**. 장기 단절 복구 직후에도 새 이벤트 클립이 수백 MB
     * backlog 뒤에서 기다리지 않게(5 s 예산). 서버는 event_id 로 결합하므로 순서와 무관.
     * 앞을 막는 경우(head-of-line): retry 된 항목은 자리를 지킨다 — 디스크 항목은 backlog 맨 앞(가장 오래된
     * 것인 동안), 메모리 항목은 memory 맨 앞. 계속 Transient 인 클립 하나가 그 뒤를 막는다(메모리면 디스크
     * backlog 까지). fresh 는 언제나 먼저 나간다. 조각 스풀(fifo)은 업로더가
     * 서버 도달이 확인된 채 연속 N 번 실패한 조각을 dead/ 로 보내 푼다(clip_uploader.hpp "앞을 막는 클립"). 클립 INTERNAL 을 Transient 로 보는 근거·영향은
     * transmit/grpc_status_policy.hpp.
     *
     * 용량: pending 합 ≤ max_bytes, 그리고 파일시스템 여유 ≥ min_free_bytes. 넘으면 backlog 의 가장 오래된 것부터
     * 삭제(전송 중인 것은 제외). 클립은 best-effort — SRS 1시간 요구는 메타데이터(Redis) 대상.
     *
     * 디스크 실패(쓰기/rename/디렉터리 생성): 메모리 큐(memory_cap, 넘치면 오래된 것 삭제)로 강등하고
     * retry_disk_ms 마다 디스크를 다시 시도. 종료 시 persistMemory() 로 메모리분을 디스크에 남기려 시도.
     *
     * 스레드: put = 클립 워커, next/done/retry/dead = 업로더. 내부 mutex 로 직렬화. 한 번에 in-flight 1건 전제
     * (업로더 1개).
     */
    class ClipSpool {
    public:
        struct Params {
            std::string root;                                    // 비우면 디스크 사용 안 함(메모리만)
            std::uint64_t max_bytes = 40ULL << 30;              // 40 GiB
            std::uint64_t min_free_bytes = 5ULL << 30;          // 5 GiB — Redis AOF/OS 몫
            std::size_t max_dead = 1000;
            std::size_t memory_cap = 16;
            std::uint64_t retry_disk_ms = 5000;
            bool fsync = true;                                   // 테스트 속도용으로만 끔
            // true = 전송 순서를 언제나 오래된 것부터(디스크 이름순 → 메모리). 카메라 연속 녹화 조각용: 조각은 이어서
            // 재생하므로 앞 조각이 먼저 가야 하고, "새 것 먼저"로 보내면 밀린 동안 재생 목록에 구멍이 생긴다.
            // 용량이 차면 지금처럼 가장 오래된 것부터 버린다(서버는 빠진 index 를 "그 구간 없음"으로 본다).
            // false(기본) = 이벤트 클립 순서(위 "전송 순서").
            bool fifo = false;
            // 테스트 주입: 파일시스템 여유 바이트(기본 statvfs).
            std::function<std::uint64_t(const std::string&)> free_bytes;
        };

        struct Item {
            std::string name;          // 스풀 키 (파일명 줄기)
            std::string event_id;
            std::int64_t wall_ms = 0;
            std::string ext;           // ".mp4" | ".h264" | ".ts"(녹화 조각)
            std::string meta;
            std::string payload;
            bool in_memory = false;
        };

        enum class PutResult { Disk, Memory, Dropped };

        explicit ClipSpool(Params p);

        PutResult put(const std::string& event_id, std::int64_t event_wall_ms, const std::string& ext,
                      std::string meta, std::string payload);

        // 다음 업로드 대상(in-flight 로 표시). 없으면 nullopt. 디스크에서 읽기 실패한 항목은 버리고 다음으로.
        std::optional<Item> next();
        void done(const Item& it);    // 전송 성공 → 삭제
        void retry(const Item& it);   // 일시 실패 → 보관 유지(backlog 로 강등)
        void dead(const Item& it);    // 영구 실패 → dead/ (메모리 항목은 디스크가 되면 dead/ 에, 아니면 버림)

        // 종료 시: 메모리에만 있는 항목을 디스크에 써 보려 시도(다음 실행이 이어 보냄). 쓴 개수.
        std::size_t persistMemory();

        struct Stats {
            std::size_t pending = 0, fresh = 0, memory = 0, dead = 0;
            std::uint64_t pending_bytes = 0;
            std::uint64_t put_disk = 0, put_memory = 0, dropped = 0, evicted = 0, recovered = 0,
                          removed_partial = 0, done = 0, dead_lettered = 0, read_failed = 0;
            bool disk_ok = false;
        };
        Stats stats() const;

    private:
        struct Entry { std::string ext; std::uint64_t bytes = 0; std::int64_t wall_ms = 0; std::string event_id; };

        void recover();
        bool ensureDirs();                              // ensureDirsOnce + 거부 사유를 바뀔 때만 error 로그
        bool ensureDirsOnce(std::string& why);
        std::filesystem::path rootParent() const;      // root 의 (절대 경로 기준) 부모
        bool trustedDirParent(const std::filesystem::path& parent, std::string& why) const;   // common::trustedParent 규칙
        bool diskUsable(std::uint64_t now_ms);
        bool writeCommitted(const std::string& name, const std::string& ext,
                            const std::string& meta, const std::string& payload);
        bool makeRoom(std::uint64_t need);
        void removePending(const std::string& name, const Entry& e);
        void trimDead();
        std::uint64_t freeBytes() const;

        Params p_;
        std::string tmp_, pending_, dead_;
        mutable std::mutex m_;
        std::map<std::string, Entry> pending_idx_;   // 디스크 pending 전체 (이름순 = 시간순)
        std::deque<std::string> fresh_;              // 그중 이번 실행 신규·미실패 (뒤가 최신)
        std::deque<Item> memory_;                    // 디스크 장애 중 받은 것 (앞이 오래된 것)
        std::string inflight_;                       // 전송 중인 이름(퇴출 금지)
        bool disk_ok_ = false;
        std::uint64_t disk_retry_at_ms_ = 0;
        std::string last_disk_why_;                  // 마지막으로 알린 디스크 거부 사유(같으면 다시 안 찍음)
        Stats st_;
    };

}