#pragma once

// 전송 메타데이터(event_id, wall time) 부여.
//
// graph::Event 는 도메인 이벤트라 "몇 번째로 보낸 것인지", "벽시계로 언제인지"를
// 모른다 — 둘 다 전송 계층의 관심사다. graph 는 간격 계산(dwell, 낙하 전이)에
// steady_clock를 써야 하므로 Event.timestamp_ns 는 steady 로 유지하고,
// 서버로 나가는 시점에 여기서 한 번 wall clock 으로 환산한다.
//
// 스탬프는 이벤트당 정확히 한 번, 이벤트가 전송 계층에 들어오는 순간 찍는다.
// 재시도/재전송은 같은 스탬프를 재사용해야 서버가 event_id 로 중복을 거를 수 있다.
//
// header-only: 로직이 작고 grpc/proto 의존이 없어 USE_GRPC=OFF 빌드에서도 쓸 수 있다.

#include <chrono>
#include <cstdint>
#include <string>
#include <utility>

namespace edge::transmit {

    struct EventStamp {
        std::string event_id;
        std::int64_t wall_time_unix_ms = 0;
        // "<camera_id>-<process_start_unix_ms>" = event_id 의 접두어. 프로세스 안에서 상수.
        // graph 가 매긴 프로세스-로컬 번호(Loitering episode_seq)를 전역 키로 만들 때 쓴다
        // — 시계 환산값을 키로 쓰면 이벤트마다 따로 환산되어 수 ms 어긋날 수 있다.
        std::string instance_id;
        // 판정 프레임의 벽시계(EventDTO.judged_wall_ms). wall_time_unix_ms 와 같은 순간·같은 방식으로 환산 → 차이가 정확.
        // 0 = 모름(직접 만든 스탬프) → 매퍼가 wall_time_unix_ms 로 채운다.
        std::int64_t judged_wall_ms = 0;
    };

    // Loitering episode 키(LoiteringData.episode_id) = "<instance_id>-ep<graph 번호>". 매퍼(이벤트)와 체류 녹화
    // (ClipHeader.episode_ids)가 같은 값을 써야 서버가 조각을 체류에 연결한다 → 만드는 곳을 하나로 둔다.
    inline std::string episodeId(const std::string& instance_id, std::uint64_t episode_seq) {
        return instance_id + "-ep" + std::to_string(episode_seq);
    }

    /**
     * steady 시각(이벤트 발생) → Unix epoch ms.
     *
     * 순수 함수: 현재 시각 두 개를 인자로 받아 테스트에서 시계를 고정할 수 있다.
     *   wall = system_now - (steady_now - event_steady)
     * 이벤트 시각이 steady_now 보다 미래인 경우(호출 순서상 생기면 안 되지만
     * 방어적으로)는 age 를 0 으로 본다 — 부호 없는 뺄셈 언더플로 방지.
     */
    inline std::int64_t steadyToWallMs(std::uint64_t event_steady_ns,
                                       std::uint64_t steady_now_ns,
                                       std::int64_t system_now_ms) {
        const std::uint64_t age_ns =
            steady_now_ns > event_steady_ns ? steady_now_ns - event_steady_ns : 0;
        return system_now_ms - static_cast<std::int64_t>(age_ns / 1'000'000ULL);
    }

    /**
     * event_id 생성 + wall time 환산.
     *
     * event_id = "<camera_id>-<process_start_unix_ms>-<seq>".
     *   - seq: 이 프로세스 안에서 단조 증가 → 프로세스 내 유일.
     *   - process_start_unix_ms: 재시작 간 구분. 저장소(Redis 등)에 의존하지 않으므로
     *     저장소가 죽어 있어도 id 는 만들어진다.
     *   - camera_id: 여러 카메라가 한 서버로 보낼 때 구분.
     *
     * 단일 스레드 전제(전송 워커만 호출) — 내부 카운터에 락 없음.
     */
    class EventStamper {
    public:
        explicit EventStamper(std::string camera_id)
            : start_unix_ms_(systemNowMs()),
              instance_id_(std::move(camera_id) + '-' + std::to_string(start_unix_ms_)) {}

        // 시계를 주입하는 오버로드 (테스트용). 운영 코드는 아래 stamp(ts) 를 쓴다.
        // judged_steady_ns = 판정 프레임(Event::judgedNs()). 0 = 발생 시각과 같음.
        EventStamp stamp(std::uint64_t event_steady_ns,
                         std::uint64_t judged_steady_ns,
                         std::uint64_t steady_now_ns,
                         std::int64_t system_now_ms) {
            EventStamp s;
            s.event_id = instance_id_ + '-' + std::to_string(next_seq_++);
            s.instance_id = instance_id_;
            s.wall_time_unix_ms =
                steadyToWallMs(event_steady_ns, steady_now_ns, system_now_ms);
            // 같은 now 로 환산 → judged − wall 이 steady 간격과 같다(ms 내림 차이 ±1 ms)
            s.judged_wall_ms = judged_steady_ns
                                   ? steadyToWallMs(judged_steady_ns, steady_now_ns, system_now_ms)
                                   : s.wall_time_unix_ms;
            return s;
        }

        EventStamp stamp(std::uint64_t event_steady_ns, std::uint64_t judged_steady_ns = 0) {
            return stamp(event_steady_ns, judged_steady_ns, steadyNowNs(), systemNowMs());
        }

        std::int64_t startUnixMs() const { return start_unix_ms_; }

    private:
        // FrameGrabber 가 timestamp_ns 를 만드는 것과 같은 시계/단위여야 한다
        // (steady_clock::now().time_since_epoch() 의 ns).
        static std::uint64_t steadyNowNs() {
            return static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now().time_since_epoch()).count());
        }
        static std::int64_t systemNowMs() {
            return std::chrono::duration_cast<std::chrono::milliseconds>(
                       std::chrono::system_clock::now().time_since_epoch()).count();
        }

        // 선언 순서 = 초기화 순서: instance_id_ 가 start_unix_ms_ 를 쓴다.
        std::int64_t start_unix_ms_;
        std::string instance_id_;
        std::uint64_t next_seq_ = 0;
    };

}