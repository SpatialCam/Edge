// 장면 동반 대상(Event.present / EventDTO.present) 자가 검증.
//
// 합성 Detection 을 SpatioTemporalGraph 에 직접 넣는다 — 카메라·모델·CUDA·서버 불필요.
// Re-ID 는 가짜 추출기(박스 x 위치 → one-hot)와 가짜 갤러리로 정체성을 결정적으로 만든다.
//
// 검증 항목:
//   1) 동반 대상 포함 + 정렬(등록 → unknown-N → 미해석, 같은 묶음은 track_id 오름차순) + 주체 제외
//   2) ghost(이번 프레임 미매칭) 제외, 3) 클래스 필터(가구 제외, 반려동물 포함), 4) 최소 hits
//   5) 상한(scene_max_objects), 0 = 끔
//   6) 장면 시점: 움직이는 동반자 B 의 box 로 "정확히 어느 프레임인지" 확인
//      a/b/c) 트랙 소멸 후 판정(Loitering Ended / Transit ExitedFrame / 관측 단절 Ended) = 정확히 마지막 관측 L
//             (L-1 까지만 보인 대상은 빠짐), d) 주체가 몇 프레임 놓쳤다 재관측된 뒤 소멸 = 재관측 프레임,
//      e) 관측 중 판정(leave hysteresis Ended, Transit Settled) = 판정 프레임
//   7) UnknownDetected 는 present 비움, describe()(semantic_tag) 는 present 와 무관
//   8) (USE_GRPC) toDto/encode → EventDTO 파싱 round-trip
//   9) YOLO 클래스 흔들림(person → dog → person): 주체와 동반이 같은 정체성 규칙
//      (Re-ID 비대상 클래스로 관측된 프레임이면 빈 값, 사람으로 돌아오면 다시 실림)
//  10) 측정 로그(TRACKER_LOG_CLASS_SWITCH): 켜도 이벤트 동일, 전환·교차 클래스 겹침 집계, 기본 꺼짐
//      + 박스 로그(TRACKER_LOG_BOXES): 켜도 이벤트 동일, 대상 클래스만·prune·clear 줄 수, 상한에서 멈춤
//  11) 클래스 게이트: 소파에 앉은 사람 트랙·정체성 유지(게이트 OFF 대조군은 맞바뀜), 사람↔개 차단,
//      cat↔dog 깜빡임 유지 / 그룹 NMS: 같은 동물 cat+dog 박스 → 1개(confidence 최고), OFF 면 트랙 2개
//  12) 파편화: F1(떠남·Transit 에 2D 이동 필수) / F2(떠남 Ended 보류·같은 자리 재정착 시 episode 이어 붙이기)
//      a) 정지 + 평활 Z ±0.15 흐름 60 s → episode 1·Transit 0 (대조군 F1·F2 끔은 쪼개짐, F1 단독도 1)
//      b) 옆자리(반경 밖, ×2 안) 갔다 돌아옴 → 같은 episode_seq, Ended dwell = 전체
//      c) 다른 자리 정착 → 그때 Ended(마지막 반경 내 프레임 시각·박스) → Transit → 새 Started 순서
//      d) 떠나 계속 이동 → 떠남 확정 + 10 s 에 Ended / e) 보류 중 소멸·endObservation → 즉시 Ended(떠남)
//      f) 3D 로만 먼 Transit(2D 80 px) → Transit 아님, 대조군(F1 끔) Transit
//  13) F1·F2 reviewer 후속: a) 보류 ENDED 정체성·present = 마지막 반경 내 값(보류 중 Re-ID 해석돼도) b) 가려진 채 시간 초과
//      c) 같은 프레임 Fall + 보류 ENDED(ENDED 먼저) d) settle ≥ dwell 경로 e) 클래스 흔들림 중 보류 → 체류 클래스
//      f) 시간 초과 뒤 같은 자리 = 새 episode g) 연쇄 이어 붙이기는 최초 anchor 기준(S2) h) ExitedFrame 2D 면제(S3)
//  14) 가구 기준 위치(EventDTO.places) / 15) 가구 위치 reviewer 후속
//  16) 트랙 유지 시간(초): 1.5 s 끊김은 같은 트랙, 2.5 s 는 새 트랙 — 10 fps·30 fps 같은 결과
//  17) 가구 위치 3·4차: 착석·앞 구간 분리(경계 0.9 포함), 반려동물 의자 좌석·식탁 윗면/뒤, PlaceCache key 재사용
//      (부분 검출·해제 후 재검출·같은 트랙 재검출), 깊이 없는 프레임의 착석 기권, 의자 덮음 착석(깊이 없음·겹침 낮음),
//      사람 ON 은 앉거나 눕는 가구만(식탁 뒤 사람 → 없음, 변기 → ON, 개는 식탁 위 ON)
//  18) ② 박스 크기 비례 2D 반경 R = clamp(k·h, 0.05W, 0.15W): a) F1 — 큰 박스(h 600) 100 px 흔들림은 떠남 아님(k 0 은 떠남),
//      작은 박스·12a Z 흐름은 k 0 과 이벤트 동일, F2 켬이면 떠남→재병합 왕복이 없어짐 b) 상한 0.15W
//      c) Transit 2D 문턱 = max(0.15W, 2R) d) F2 같은 자리 = 2R(큰 h)
//  22) 발생 시각(a95b75a 유형별 lead): Loitering STARTED = 판정 − (dwell + lead_loiter 0.5), Fall = 판정 − (window +
//      lead_fall 1.0), Transit = 출발 − lead_transit_depart 0.5 ([30]) (판정 프레임은 judged_ns, episode_start 는 실제 구간 시작).
//      a/c 는 기본 lead 와 lead 0·2 에서 시각만 움직이고 판정 프레임은 그대로인지 본다. 트랙 소멸 뒤 Loitering ENDED = 마지막
//      반경 내 관측(걸어 나간 경우 화면 이탈보다 이르다), ExitedFrame 의 판정은 그대로 마지막 관측(시각은 출발 − lead).
//  19) ② 적용 범위 f1(GRAPH_RADIUS_BOX_SCOPE=f1): a) F1 이득은 그대로(100 px 흔들림 떠남 아님) b) F2 같은 자리는 고정 2R(128) —
//      180 px 실제 이동은 all 이면 이어 붙고 f1 이면 다른 자리 c) Transit 2D 는 고정 0.15W — 220 px 는 all 이면 기각, f1 이면 Transit
//      d) k 0 · 작은 박스 · 12a Z 흐름은 범위와 무관하게 이벤트 동일
//  25) F1 의 반대(post-freeze V5, move_2d_far_k): a) 3D 는 그대로인데 2D 로 100 px/s 걸어 나감 → STARTED 0 (끔이면 1)
//      b) 정지 + 박스 중심 100 px 흔들림(< 2R 128) → STARTED 1, 먼 2D 이동 0 c) 기본값 2
//      d) 정착 뒤 0.4 s 짧게 200 px 나갔다 옴(먼 프레임 2개) → 떠남 대기 없이 구간 끝(첫 STARTED 가 늦어짐), 끔이면 떠남 대기가 흡수
//      e) STARTED 뒤 한 프레임 150 px 튐 → 구간 그대로(N1: 먼 조건은 연속 2 프레임이어야 끝냄), 두 프레임이면 끝나고 F2 가
//      같은 episode 로 이음(STARTED 1, Ended 0) f) 2D 폴백(3D 없음): R~2R 사이 0.4 s·먼 한 프레임은 떠남 대기가 흡수, 먼 두
//      프레임은 바로 끝 g) 떠남 대기 중(2D 폴백, 100 px 밖) 200 px 로 가면 남은 대기를 기다리지 않고 두 번째 먼 프레임에
//      Ended (끔이면 밖 1 s 뒤) h) k 0~1 사이는 1 로(0 = 끔) i) 정착 전 구간은 먼 한 프레임에 바로 리셋(그대로)
//  20) Re-ID 겹침 게이트(함께 보였던 트랙만) · observe margin(경계 매칭은 touch 만)
//  21) Re-ID 리뷰 후속: a) 얼린 박스의 함께 보인 시간 경계 0.4 s / 0.5 s b) 1~2 프레임 깜빡임 트랙은 막지 않음
//      c) 게이트에 막힌 트랙의 Fall 은 그 프레임에 바로, profile 빈 값 (d = touch 횟수, [20] 의 20e 에 합침) e) warm-up 은 시간 기준(10·20·5 fps),
//      끊김 없는 트랙은 관측 누적 = 나이 f) 기본값 고정 g) warm-up 은 관측 누적 시간 — 1.2 s 미관측 뒤 다시 잡힌 트랙은
//      나이 1.7 s 여도 관측 1.5 s 가 될 때까지 해석 안 함
//  26) UnknownDetected 장면(post-freeze F, UnknownData.scene_jpeg): attachEventFrames 가 snapshot 과 같은 프레임의 축소본을
//      싣는다 — a) 즉시(해석 프레임) b) 얼굴 대기로 사진 프레임이 바뀌면 장면도 그 프레임(보낸 프레임 아님) c) 관측 단절
//      d) 프레임 없음 → 빈 값 e) 다른 이벤트의 대표 이미지 규칙은 그대로 f) (USE_GRPC) 매퍼가 scene_jpeg 로 싣고,
//      인코딩 실패면 비우되 이벤트는 나간다, 크기 상한 없음(1 MB 넘는 장면도 그대로) g) 축소 + JPEG 비용 측정(출력만)
//      i) include_scene=false(outbox 밀림)면 장면만 빠진 같은 레코드
//      j) 축소 예외(resize 가 못 받는 프레임)는 잡아서 장면·대표 이미지를 비움, 장면 없음 계측(no_frame / frame_failed)
//      h) dead-letter 용 사본(stripSceneForDeadLetter): 장면만 빠지고 snapshot 등은 그대로, 장면 없는 레코드는 바이트 동일
//  27) ExitedFrame 으로 치는 변(GRAPH_EXIT_EDGES, 기본 lr): a) 위·아래 변에만 닿은 채(화면 가운데) 소멸 → lr 이면 Transit 없음,
//      all 이면 EXITED(예전 동작) b) 왼쪽·오른쪽 변에 닿아 소멸 → 두 모드 모두 EXITED c) 위·아래 소멸에서도 열린 체류는
//      ENDED 로 닫힌다(경계 밖 소멸과 같음) d) 기본값 lr
//  28) 잠깐 보인 트랙 제외(GRAPH_MIN_SEEN_SEC, 기본 1.5): 자격 = 관측 누적 ≥ 값 또는 정체성 해석
//      a) 동반: 관측 0.8 s 트랙은 present 에서 빠지고 1.8 s 트랙은 남는다(끔이면 둘 다) b) 12/3 1번 trk 23 재현: 관측 0.8 s →
//      미관측 1.9 s → 1 프레임 재관측에 dwell 이 차도 STARTED·ENDED 없음(끔이면 둘 다 나감) c) 같은 구간에서 관측이 1.5 s 가
//      되면 그 프레임에 STARTED(미룸), 뒤에 ENDED 짝 d) 해석된 트랙은 관측 시간이 짧아도 주체·동반 e) Transit SETTLED 도
//      자격이 생기는 프레임으로 미룸, 그 전에 구간이 끝나면 없음 f) 0.5 s 짜리 트랙의 ExitedFrame 없음 g) Fall 은 면제
//      (관측 0.7 s 에도 나감), Fall 의 present 는 같은 조건 h) 기본값 1.5 i) 미뤄진 SETTLED 와 STARTED 가 같은 프레임에
//      풀려도(가끔만 관측되는 도착) STARTED 는 다음 관측 프레임에 나간다 — ENDED 만 나가지 않음. settle == dwell 도 같음
//  29) Fall 직후 Transit 억제(GRAPH_FALL_TRANSIT_SUPPRESS_SEC, 기본 5): a) 넘어지며 220 px 옮겨 가 멈춤 → Fall 만(끔이면
//      SETTLED 도) b) 누운 채 1.5 s 놓쳤다 같은 id 로 다시 잡혀 정착 → 억제 유지(끔이면 재관측 프레임에 SETTLED)
//      c) 억제 시간(2 s)이 지난 뒤 누운 채 다시 옮겨 가 멈춤 → SETTLED, 출발점은 누운 자리(억제가 A 를 소비)
//      d) 일어서서 걸어가 멈춤 → 5 s 안이어도 SETTLED e) 누운 채 왼쪽 변에서 소멸 → EXITED 없음(끔이면 있음)
//      f) Fall·Loitering 은 그대로 g) 기본값 5
//  30) Transit 시각 = 출발(EVENT_LEAD_TRANSIT_DEPART_SEC 0.5 / EVENT_TRANSIT_BACK_MAX_SEC 5): a) 같은 출발, 간 거리만 다름
//      (320·640 px) → 판정은 달라도 시각 = 마지막 반경 내 관측 − 0.5 s b) lead 0·1.0 c) 상한: 판정 − 시각이 넘으면 판정 − 상한,
//      상한 0 이면 시각 = 판정 d) ExitedFrame: 이동 중 이탈(보존된 출발점)도 출발 기준, 상한은 마지막 관측 기준
//      e) 같은 도착의 STARTED 보다 앞, present 는 판정 프레임 그대로 f) 입장 구간이 출발점이면 그 구간의 마지막 반경 내 관측
//      g) 기본값
//      h) 출발점이 지금 구간인 채 소멸(떠남 확정 전: 정착 구간 / 입장 구간) → 그 구간의 마지막 반경 내 관측 기준
//  31) 기본 Params 그대로(settle 1.0, dwell 3.0, min_seen 1.5, far_k 2, Fall 억제 5 s, max_missed 2 s): 들어옴 → 머묾 → 왼쪽으로 나감
//      → SETTLED, STARTED, ENDED, EXITED_FRAME 각 1 건, 순서와 시각
//  32) 늦게 내는 Loitering ENDED(트랙 소멸·F2 보류)의 동반 정체성: 스냅샷(마지막 반경 내 관측) 때 미해석이던 동반이 그 뒤
//      해석되면 내보낼 때 채운다(박스·목록은 스냅샷 그대로, 주체는 그대로 빈 값). 동반 트랙이 소멸했으면 스냅샷 값 그대로.
//      a) 체류 중 소멸 b) 보류 중 소멸 c) 보류 시간 초과 — b·c 는 동반이 남은 경우 / 해석 뒤 소멸한 대조군
//  34) Fall 전이 최소 시간(GRAPH_FALL_TRANSITION_MIN_SEC, 기본 0.15): 직립 → 첫 넘어짐 표본이 이보다 빠르면 Fall 아님.
//      a) 0.07 s → 없음, 1.5 s 누워 있어도 뒤늦게 나가지 않음(통계 1, 로그 1줄) b) 0.33 s(사이 표본 둘) → Fall c) 경계: 0.150 s 는
//      나감, 0.149 s 는 아님 d) 끔(0) → 한 프레임(33 ms)에 뒤집혀도 나감 e) 거절 뒤 일어섰다 보통 속도로 넘어짐 → 그 Fall 만
//      f) 직립↔넘어짐 반복 → 매번 거절(통계 = 횟수, info 로그는 트랙당 1 s 에 한 줄) g) 하강량이 늦게 참: 첫 넘어짐 표본
//      기준으로 잰다(0.2 s → 나가고 transition_sec 는 판정 프레임 기준 0.3, 0.07 s → 거절) h) 한계: 넘어짐 직전 한 프레임만
//      직립(흔들림)이면 실제 넘어짐도 거절 i) 기본값
//  33) 가림으로 끊긴 체류 이어받기(GRAPH_OCCLUSION_COVER_MIN, 기본 0.3). 기본 Params: A 가 머무는 중(STARTED 뒤) B 가 앞을
//      지나가고 A 는 가려진 채(마지막 박스의 0.4 가 B 에 덮임) 사라진다.
//      a) 소멸 뒤 새 트랙이 같은 자리에 정착 → episode 하나(ENDED·둘째 STARTED 없음, 같은 episode_seq·시작, Transit 없음)
//      b) 새 트랙이 옛 트랙이 지워지기 전에 이미 정착(소급) c) 덮임 0.2 → 지금처럼 소멸 프레임에 ENDED(대조군)
//      d) 가린 트랙이 그 자리에 멈춤 → 이어받지 못함(새 트랙이 아님), 보류 시간 뒤 ENDED e) 새 트랙 없음 → 보류 시간 뒤
//      ENDED, 시각은 원래(마지막 반경 내 관측) f) 새 트랙이 2R 밖에 정착 → 이어받지 못함 g) 떠남 보류(F2) 중에 가려져
//      소멸 → 그 보류를 이어받음 h) 잠깐 보인 새 트랙(자격 없음)은 이어받지 못함 i) 0 = 끔, 기본값
//      j) 정체성: 새 트랙이 미해석이면 episode 의 값, 해석됐으면 새 트랙의 값 k) 보류 중 remapProfile · endObservation
//
// 실행: ./scene_check   (실패 시 exit 1)

#include "graph/spatio_temporal_graph.hpp"
#include "identity/in_memory_profile_gallery.hpp"
#include "identity/profile_sync_apply.hpp"
#include "spatial/depth_map_query.hpp"
#include "transmit/event_frames.hpp"

#ifdef USE_GRPC
#include "transmit/clip_header_mapper.hpp"
#include "transmit/event_mapper.hpp"
#include "transmit/event_stamp.hpp"
#include "transmit/profile_change_mapper.hpp"
#include "edge_event.pb.h"
#endif

#include <spdlog/sinks/ostream_sink.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace edge;
using graph::Event;
using graph::EventType;
using graph::SceneObject;

namespace {

    int g_pass = 0, g_fail = 0;

#define CHECK(cond, ...)                                                        \
    do {                                                                        \
        if (cond) { ++g_pass; }                                                 \
        else {                                                                  \
            ++g_fail;                                                           \
            std::printf("  FAIL %s:%d: %s — ", __FILE__, __LINE__, #cond);      \
            std::printf(__VA_ARGS__);                                           \
            std::printf("\n");                                                  \
        }                                                                       \
    } while (0)

    // spdlog 출력을 문자열로 잡는다 (시작할 때의 설정 경고 확인용)
    struct LogCapture {
        std::ostringstream os;
        std::shared_ptr<spdlog::logger> prev;
        LogCapture() {
            prev = spdlog::default_logger();
            auto lg = std::make_shared<spdlog::logger>("capture", std::make_shared<spdlog::sinks::ostream_sink_mt>(os));
            lg->set_level(spdlog::level::warn);
            lg->set_pattern("%l %v");
            spdlog::set_default_logger(lg);
        }
        ~LogCapture() { spdlog::set_default_logger(prev); }
        std::size_t count(const std::string& needle) const {
            const std::string t = os.str();
            std::size_t n = 0;
            for (auto p = t.find(needle); p != std::string::npos; p = t.find(needle, p + 1)) ++n;
            return n;
        }
    };

    constexpr int kW = 1280, kH = 720;
    constexpr std::uint64_t kStep = 100'000'000ULL;   // 10 fps

    // COCO
    constexpr int kPerson = 0, kDog = 16, kCouch = 57;

    inference::Detection det(int x, int y, int w, int h, int cls = kPerson) {
        inference::Detection d{};
        d.box = cv::Rect(x, y, w, h);
        d.confidence = 0.9f;
        d.class_id = cls;
        return d;
    }

    // ---- 가짜 Re-ID: 박스 x / 100 → 16-d one-hot ----
    struct FakeExtractor : graph::IReIdExtractor {
        std::optional<inference::ReIdEmbedding> extract(const cv::Mat&, const cv::Rect& box) override {
            inference::ReIdEmbedding e;
            e.values.assign(16, 0.0f);
            e.values[std::min(15, std::max(0, box.x / 100))] = 1.0f;
            e.raw_norm = 1.0f;
            return e;
        }
    };

    int bucket(const std::vector<float>& v) {
        for (std::size_t i = 0; i < v.size(); ++i) if (v[i] > 0.5f) return static_cast<int>(i);
        return -1;
    }

    // 등록 프로필(known) 과 addUnknown 으로 생긴 unknown-N 을 bucket 으로 구분.
    struct FakeGallery : graph::IProfileGallery {
        std::map<int, graph::ProfileMatch> by_bucket;
        int next_unknown = 1;

        std::vector<graph::ProfileMatch> rank(const std::vector<float>& v, std::size_t) const override {
            auto it = by_bucket.find(bucket(v));
            if (it == by_bucket.end()) return {};
            return {it->second};
        }
        std::string addUnknown(const std::vector<float>& v, std::uint64_t) override {
            const std::string id = "unknown-" + std::to_string(next_unknown++);
            by_bucket[bucket(v)] = graph::ProfileMatch{id, 1.0f, false};
            return id;
        }
        bool observe(const std::string&, const std::vector<float>&, std::uint64_t) override { return true; }
        std::size_t size() const override { return by_bucket.size(); }
    };

    graph::SpatioTemporalGraph::Params baseParams() {
        graph::SpatioTemporalGraph::Params p;
        p.tracker.max_missed_sec = 0.35f;   // 10 fps 에서 4 번째 미검출에 소멸 (예전 max_missed=3 과 같음)
        p.loiter_dwell_sec = 1000.0f;   // 기본은 Loitering 끔 (시나리오별로 켬)
        p.settle_sec = 0.2f;
        p.reid.min_hits = 1;
        p.reid.min_track_sec = 0.0f;    // 시간 기준 warm-up 끔 — 기존 시나리오의 해석 프레임 유지 ([21e] 에서만 켬)
        p.reid.samples = 1;
        p.reid.sample_interval_sec = 0.0f;
        p.reid.max_per_frame = 16;
        p.reid.skip_border = false;
        // F1 반대(먼 2D 이동 = 즉시 떠남)는 끔: 기존 시나리오는 20 px/프레임 걷기·settle 0.2 s 로 떠남 대기(1 s)의 프레임
        // 단위 시각(Ended·보류 만료·중간 정착 Transit)을 확인한다. 이 규칙은 [25] 가 따로 켜서 확인.
        p.move_2d_far_k = 0.0f;
        // 잠깐 보인 트랙 제외(min_seen_sec)도 끔: 기존 시나리오는 몇 프레임짜리 트랙의 동반·주체 판정 프레임을 확인한다.
        // 이 규칙은 [28] 이 따로 켜서 확인.
        p.min_seen_sec = 0.0f;
        // 화면 속 주체 억제(기본 켬)도 끔: 기존 시나리오는 동결본 동작을 확인한다 — [14f] 는 tv 화면 속 사람의 STARTED 가
        // places 없이 나가는 것을 본다. 억제 동작은 tools/screen_check 가 확인.
        p.screen_suppress = false;
        return p;
    }

    std::vector<int> ids(const std::vector<SceneObject>& v) {
        std::vector<int> out;
        for (const auto& o : v) out.push_back(o.track_id);
        return out;
    }

    std::string str(const std::vector<int>& v) {
        std::string s = "[";
        for (std::size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + std::to_string(v[i]);
        return s + "]";
    }

    const Event* find(const std::vector<Event>& evs, EventType t, int track_id) {
        for (const auto& e : evs) if (e.type == t && e.track_id == track_id) return &e;
        return nullptr;
    }

    // ================= 1~5, 7: 판정 프레임 스냅샷 (Fall) =================
    //
    // A  = 주체(person, 서 있다 넘어짐)            → unknown-1 (UnknownDetected)
    // K  = person, 등록 프로필 bucket             → profile-dad (known)
    // U  = person                                → unknown-2
    // P  = person, 박스가 Re-ID 최소 크기 미달      → 미해석 (profile 빈 값)
    // D  = dog (Re-ID 비대상)                      → 미해석
    // C  = couch (event_classes 밖)               → 제외
    // G  = person, 낙하 프레임에만 미검출           → ghost 제외
    // N  = person, 낙하 직전 프레임에 등장 (hits 2) → 최소 hits 미달 제외
    struct FallScenario {
        std::vector<Event> all;          // 전체 이벤트
        std::map<char, int> tid;         // 이름 → track_id
    };

    FallScenario runFall(int scene_max, bool log_class_switch = false, bool log_boxes = false) {
        auto p = baseParams();
        p.scene_max_objects = scene_max;
        p.tracker.log_class_switch = log_class_switch;
        p.tracker.log_boxes = log_boxes;
        FakeExtractor ex;
        FakeGallery gal;
        gal.by_bucket[4] = graph::ProfileMatch{"profile-dad", 0.99f, true};   // K 의 x=400..499
        graph::SpatioTemporalGraph g(kW, kH, p, &ex, &gal);
        const cv::Mat frame(kH, kW, CV_8UC3, cv::Scalar(0, 0, 0));

        FallScenario s;
        std::uint64_t ts = kStep;
        auto step = [&](const cv::Rect& a, bool with_g, bool with_n) {
            std::vector<inference::Detection> d;
            d.push_back(det(a.x, a.y, a.width, a.height));        // A
            d.push_back(det(400, 100, 100, 250));                 // K
            d.push_back(det(700, 100, 100, 250));                 // U
            d.push_back(det(1100, 500, 20, 40));                  // P (너무 작음)
            d.push_back(det(900, 500, 120, 80, kDog));            // D
            d.push_back(det(200, 450, 300, 150, kCouch));         // C
            if (with_g) d.push_back(det(1150, 100, 100, 250));    // G
            if (with_n) d.push_back(det(550, 400, 60, 150));      // N
            auto evs = g.update(d, ts, frame);
            const char names[] = {'A', 'K', 'U', 'P', 'D', 'C'};
            for (int i = 0; i < 6; ++i) s.tid[names[i]] = d[i].track_id;
            std::size_t k = 6;
            if (with_g) s.tid['G'] = d[k++].track_id;
            if (with_n) s.tid['N'] = d[k++].track_id;
            for (auto& e : evs) s.all.push_back(std::move(e));
            ts += kStep;
        };

        for (int i = 0; i < 6; ++i) step(cv::Rect(100, 100, 100, 250), true, false);  // 서 있음
        step(cv::Rect(75, 180, 150, 180), true, true);    // 무너지는 중 (N 등장, hits 1)
        step(cv::Rect(40, 260, 220, 110), false, true);   // 넘어짐: G 미검출(ghost), N hits 2
        return s;
    }

    void testSnapshot() {
        std::printf("[1-5,7] decision-frame snapshot (Fall)\n");
        const FallScenario s = runFall(16);
        const auto& t = s.tid;

        const Event* fall = find(s.all, EventType::Fall, t.at('A'));
        CHECK(fall != nullptr, "no Fall event for A");
        if (!fall) return;

        // 기대: 등록(K) → unknown(U) → 미해석(P, D: track_id 오름차순). A·C·G·N 제외.
        std::vector<int> want{t.at('K'), t.at('U')};
        std::vector<int> unresolved{t.at('P'), t.at('D')};
        std::sort(unresolved.begin(), unresolved.end());
        want.insert(want.end(), unresolved.begin(), unresolved.end());
        CHECK(ids(fall->present) == want, "present=%s want=%s",
              str(ids(fall->present)).c_str(), str(want).c_str());

        std::map<int, const SceneObject*> by_id;
        for (const auto& o : fall->present) by_id[o.track_id] = &o;
        CHECK(!by_id.count(t.at('A')), "subject must not be in present");
        CHECK(!by_id.count(t.at('G')), "ghost (missed this frame) must be excluded");
        CHECK(!by_id.count(t.at('C')), "couch (non event class) must be excluded");
        CHECK(!by_id.count(t.at('N')), "new track with hits<3 must be excluded");
        CHECK(by_id.count(t.at('D')), "dog (event class) must be included");

        if (by_id.count(t.at('K'))) {
            const auto& k = *by_id[t.at('K')];
            CHECK(k.profile_id == "profile-dad" && k.profile_known, "K profile=%s known=%d",
                  k.profile_id.c_str(), k.profile_known);
            CHECK(k.box == cv::Rect(400, 100, 100, 250) && k.class_id == kPerson, "K box/class");
        }
        if (by_id.count(t.at('U'))) {
            const auto& u = *by_id[t.at('U')];
            CHECK(!u.profile_id.empty() && u.profile_id.rfind("unknown-", 0) == 0 && !u.profile_known,
                  "U profile=%s known=%d", u.profile_id.c_str(), u.profile_known);
        }
        if (by_id.count(t.at('P'))) {
            const auto& pp = *by_id[t.at('P')];
            CHECK(pp.profile_id.empty() && !pp.profile_known, "P must be unresolved (profile=%s)",
                  pp.profile_id.c_str());
        }
        if (by_id.count(t.at('D'))) {
            const auto& d = *by_id[t.at('D')];
            CHECK(d.profile_id.empty() && d.class_id == kDog, "D profile=%s class=%d",
                  d.profile_id.c_str(), d.class_id);
        }
        // 주체 정체성은 기존 경로 그대로
        CHECK(fall->profile_id.rfind("unknown-", 0) == 0, "A profile=%s", fall->profile_id.c_str());

        // 7) UnknownDetected 는 present 비움
        int unknowns = 0;
        for (const auto& e : s.all) {
            if (e.type != EventType::UnknownDetected) continue;
            ++unknowns;
            CHECK(e.present.empty(), "UnknownDetected trk=%d present=%zu", e.track_id, e.present.size());
        }
        // A, U, G (frame 0) + N (등장 프레임, reid min_hits=1). K 는 등록 프로필 매칭, P/D 는 Re-ID 안 됨
        CHECK(unknowns == 4, "UnknownDetected count=%d want 4 (A, U, G, N)", unknowns);

        // 7) semantic_tag 불변: present 유무와 무관
        Event bare = *fall;
        bare.present.clear();
        CHECK(graph::describe(*fall) == graph::describe(bare), "describe() changed by present");
        std::printf("  fall present=%s tag=\"%s\"\n", str(ids(fall->present)).c_str(),
                    graph::describe(*fall).c_str());

        // 5) 상한: 2 → 앞에서부터(등록, unknown)
        {
            const FallScenario c = runFall(2);
            const Event* f2 = find(c.all, EventType::Fall, c.tid.at('A'));
            CHECK(f2 && ids(f2->present) == (std::vector<int>{c.tid.at('K'), c.tid.at('U')}),
                  "cap=2 present=%s", f2 ? str(ids(f2->present)).c_str() : "-");
        }
        // 5) 0 = 끔
        {
            const FallScenario c = runFall(0);
            const Event* f0 = find(c.all, EventType::Fall, c.tid.at('A'));
            CHECK(f0 && f0->present.empty(), "cap=0 present=%zu", f0 ? f0->present.size() : 99);
        }
    }

    // ================= 6~9 공통: 움직이는 동반자 B =================
    // B 는 프레임 i 에서 x = 600 + 2i (2px 씩 이동, IoU 유지). 이벤트 present 에 실린 B 의 box 로
    // "정확히 어느 프레임의 장면인지"를 알 수 있다 → L-1 이나 소멸 판정 프레임의 장면을 쓰면 box 가 달라 잡힌다.
    constexpr int kBx0 = 600, kBy = 100;
    int frameIndex(std::uint64_t ts) { return static_cast<int>(ts / kStep) - 1; }   // ts = (i+1)·kStep
    cv::Rect boxB(int i) { return cv::Rect(kBx0 + 2 * i, kBy, 100, 250); }
    inference::Detection detB(int i) {
        const cv::Rect r = boxB(i);
        return det(r.x, r.y, r.width, r.height);
    }

    // present 가 정확히 {B} 이고 B 의 box 가 frame_idx 프레임의 box 인지
    void checkBAt(const Event* e, int b, int frame_idx, const char* what) {
        CHECK(e != nullptr, "%s: event missing", what);
        if (!e) return;
        CHECK(ids(e->present) == std::vector<int>{b}, "%s: present=%s want=[%d]", what,
              str(ids(e->present)).c_str(), b);
        if (e->present.size() == 1) {
            const cv::Rect got = e->present[0].box;
            CHECK(got == boxB(frame_idx), "%s: B box is frame %d, want frame %d", what,
                  (got.x - kBx0) / 2, frame_idx);
        }
    }

    const Event* findLoiter(const std::vector<Event>& evs, int track_id, graph::LoiterPhase ph) {
        for (const auto& e : evs)
            if (e.type == EventType::Loitering && e.track_id == track_id &&
                std::get<graph::LoiteringData>(e.payload).phase == ph) return &e;
        return nullptr;
    }

    // ================= 6a: Loitering Ended (트랙 소멸) — 정확히 마지막 관측 프레임 L =================
    // A 정지 → Started. L = A 의 마지막 관측. D 는 L-1 까지만 보임 → L 장면엔 없다(missed).
    // 소멸 판정 시점(L + max_missed + 1)의 화면엔 B(다른 box)와 C 가 있지만 present 는 L 의 B 하나.
    void testLoiterEnded() {
        std::printf("[6a] Loitering Ended after track loss = scene at exactly the last observation\n");
        auto p = baseParams();
        p.loiter_dwell_sec = 0.5f;
        graph::SpatioTemporalGraph g(kW, kH, p);
        std::vector<Event> all;
        const int L = 9;
        int a = -1, b = -1, dd = -1;
        for (int i = 0; i < 16; ++i) {
            std::vector<inference::Detection> d;
            if (i <= L) d.push_back(det(100, 100, 100, 250));     // A
            d.push_back(detB(i));                                  // B (계속 보임)
            if (i < L) d.push_back(det(900, 400, 100, 250));      // D: L-1 까지
            if (i > L) d.push_back(det(1100, 400, 100, 250));     // C: L 이후 등장
            for (auto& e : g.update(d, (i + 1) * kStep)) all.push_back(std::move(e));
            if (i <= L) a = d[0].track_id;
            b = d[i <= L ? 1 : 0].track_id;
            if (i < L) dd = d[2].track_id;
        }
        const Event* st = findLoiter(all, a, graph::LoiterPhase::Started);
        CHECK(st != nullptr, "A Started missing");
        if (st) {   // Started 는 관측 중 판정 → 그 프레임 장면 (D 도 아직 보임)
            std::vector<int> want{b, dd};
            std::sort(want.begin(), want.end());
            CHECK(ids(st->present) == want, "A Started present=%s want=%s",
                  str(ids(st->present)).c_str(), str(want).c_str());
        }
        const Event* en = findLoiter(all, a, graph::LoiterPhase::Ended);
        checkBAt(en, b, L, "6a Ended");
        if (en) CHECK(frameIndex(en->timestamp_ns) == L, "6a Ended ts frame=%d want %d",
                      frameIndex(en->timestamp_ns), L);
    }

    // ================= 6b: Transit ExitedFrame — 정확히 마지막 관측 프레임 L =================
    // A: x=640 에 정착(입장 구간) → 40px 씩 왼쪽 경계(x=0)까지 → L 다음부터 사라짐.
    void testExitedFrame() {
        std::printf("[6b] Transit ExitedFrame = scene at exactly the last observation\n");
        auto p = baseParams();
        graph::SpatioTemporalGraph g(kW, kH, p);
        std::vector<Event> all;
        int a = -1, b = -1, L = -1, ax = 640;
        for (int i = 0; L < 0 || i <= L + 6; ++i) {
            const bool a_vis = L < 0;
            if (a_vis && i >= 6) ax = std::max(0, ax - 40);
            std::vector<inference::Detection> d;
            if (a_vis) d.push_back(det(ax, 400, 100, 250));        // A (B 와 y 가 겹치지 않음)
            d.push_back(detB(i));
            for (auto& e : g.update(d, (i + 1) * kStep)) all.push_back(std::move(e));
            if (a_vis) {
                a = d[0].track_id;
                b = d[1].track_id;
                if (ax == 0) L = i;
            }
        }
        const Event* ex = nullptr;
        for (const auto& e : all)
            if (e.type == EventType::Transit && e.track_id == a &&
                std::get<graph::TransitData>(e.payload).end == graph::TransitEnd::ExitedFrame) ex = &e;
        checkBAt(ex, b, L, "6b ExitedFrame");
        // 판정(관측) 기준 = 마지막 관측 L. 시각 = 출발(정착 자리의 마지막 반경 내 관측 = 프레임 6: 40 px, 프레임 7 은 80 px 로 밖)
        // − lead_transit_depart 0.5 s = 0.7 − 0.5 = 0.2 s
        if (ex) CHECK(frameIndex(ex->judgedNs()) == L && ex->timestamp_ns == 7 * kStep - 500'000'000ULL,
                      "6b judged frame=%d want %d, stamped at departure - 0.5 s (ts %lld ms, want 200)",
                      frameIndex(ex->judgedNs()), L, static_cast<long long>(ex->timestamp_ns / 1'000'000ULL));
    }

    // ================= 6c: endObservation (관측 단절 Ended) — 정확히 마지막 update 프레임 L =================
    void testEndObservation() {
        std::printf("[6c] endObservation Ended = scene at exactly the last observation\n");
        auto p = baseParams();
        p.loiter_dwell_sec = 0.5f;
        graph::SpatioTemporalGraph g(kW, kH, p);
        const int L = 9;
        int a = -1, b = -1;
        for (int i = 0; i <= L; ++i) {
            std::vector<inference::Detection> d{det(100, 100, 100, 250), detB(i)};
            if (i < L) d.push_back(det(900, 400, 100, 250));      // L-1 까지만
            g.update(d, (i + 1) * kStep);
            a = d[0].track_id;
            b = d[1].track_id;
        }
        const auto ended = g.endObservation();
        const Event* ea = find(ended, EventType::Loitering, a);
        checkBAt(ea, b, L, "6c cut Ended");
        if (ea) CHECK(std::get<graph::LoiteringData>(ea->payload).observation_cut, "observation_cut flag");
    }

    // ================= 6d: 주체 미검출 후 재관측 → 소멸: 재관측 프레임으로 last_scene 갱신 =================
    // A 정지 → Started → 프레임 8·9 미검출(missed ≤ max_missed, 트랙 유지) → 10 재관측(= L) → 소멸.
    // F 는 7 까지만 보임. 재관측에서 갱신되지 않으면 F 와 7 프레임의 B 가 실린다.
    void testReobserved() {
        std::printf("[6d] subject missed 2 frames, re-observed, then lost -> scene at re-observation\n");
        auto p = baseParams();
        p.loiter_dwell_sec = 0.5f;
        graph::SpatioTemporalGraph g(kW, kH, p);
        std::vector<Event> all;
        const int L = 10;
        int a = -1, b = -1;
        for (int i = 0; i < 18; ++i) {
            const bool a_vis = i <= 7 || i == L;
            std::vector<inference::Detection> d;
            if (a_vis) d.push_back(det(100, 100, 100, 250));      // A
            d.push_back(detB(i));
            if (i <= 7) d.push_back(det(900, 400, 100, 250));     // F
            for (auto& e : g.update(d, (i + 1) * kStep)) all.push_back(std::move(e));
            if (a_vis) a = d[0].track_id;
            b = d[a_vis ? 1 : 0].track_id;
        }
        const Event* en = findLoiter(all, a, graph::LoiterPhase::Ended);
        checkBAt(en, b, L, "6d Ended");
        if (en) CHECK(frameIndex(en->timestamp_ns) == L, "6d Ended ts frame=%d want %d",
                      frameIndex(en->timestamp_ns), L);
    }

    // ================= 6e: 관측 중 판정 — leave hysteresis Ended, Transit Settled =================
    // A: x=100 정지(0..9, Started) → 20px/프레임으로 x=400 까지(10..24) → 정지(25..44).
    // 반경 밖 loiter_leave_sec 지속 → Loitering Ended(떠남), 새 위치 정착 → Transit Settled.
    // 둘 다 관측 중 판정 → 그 판정 프레임의 장면.
    // 시각을 10 s 띄워 시작한다: Settled 시각(출발 − 0.5 s)이 0 에서 잘리지 않아 정확히 비교할 수 있다.
    void testLeaveAndSettle() {
        std::printf("[6e] leave-hysteresis Ended and Transit Settled = decision-frame scene\n");
        constexpr std::uint64_t B = 100 * kStep;
        constexpr int kOff = 100;   // frameIndex 는 0 s 기준이라 B 만큼 프레임이 밀린다
        auto p = baseParams();
        p.loiter_dwell_sec = 0.5f;
        graph::SpatioTemporalGraph g(kW, kH, p);
        std::vector<Event> all;
        int a = -1, b = -1;
        for (int i = 0; i < 45; ++i) {
            const int ax = i < 10 ? 100 : std::min(400, 100 + 20 * (i - 9));
            std::vector<inference::Detection> d{det(ax, 100, 100, 250), detB(i)};
            for (auto& e : g.update(d, B + (i + 1) * kStep)) all.push_back(std::move(e));
            a = d[0].track_id;
            b = d[1].track_id;
        }
        const Event* leave = findLoiter(all, a, graph::LoiterPhase::Ended);
        CHECK(leave != nullptr, "6e: no leave Ended");
        if (leave) {
            CHECK(!std::get<graph::LoiteringData>(leave->payload).observation_cut, "6e: not a leave Ended");
            checkBAt(leave, b, frameIndex(leave->timestamp_ns) - kOff, "6e leave Ended");
        }
        const Event* settled = nullptr;
        for (const auto& e : all)
            if (e.type == EventType::Transit && e.track_id == a &&
                std::get<graph::TransitData>(e.payload).end == graph::TransitEnd::Settled) { settled = &e; break; }
        CHECK(settled != nullptr, "6e: no Transit Settled");
        if (settled) checkBAt(settled, b, frameIndex(settled->judgedNs()) - kOff, "6e Transit Settled");
        // 출발 = x 100 자리의 마지막 반경 내 관측 = 프레임 12(60 px, 프레임 13 은 80 px 로 밖). 시각 = 그 − 0.5 s
        if (settled) CHECK(settled->timestamp_ns == B + 13 * kStep - 500'000'000ULL && settled->timestamp_ns < settled->judgedNs(),
                           "6e Settled stamped at departure - 0.5 s (ts frame %+lld ms vs departure, judged %lld ms after ts)",
                           static_cast<long long>(settled->timestamp_ns / 1'000'000ULL) -
                               static_cast<long long>((B + 13 * kStep) / 1'000'000ULL),
                           static_cast<long long>((settled->judgedNs() - settled->timestamp_ns) / 1'000'000ULL));
    }

    // ================= 9: 클래스 흔들림 — 주체와 동반이 같은 정체성 규칙 =================
    // A: person(0..1) → unknown-N 해석 → dog(2..7) → person(8..12). Y: person 정지.
    // 프레임 5: A·Y 둘 다 Started. A 주체 = class 16, profile 빈 값. Y.present 안의 A 도 같은 값.
    // endObservation: A Ended = class 0, profile 다시 실림(Track 정체성은 지우지 않음). Y Ended.present 의 A 도 같음.
    // 기본 클래스 게이트(사람 / 동물 분리)에서는 사람 트랙이 dog 검출을 받지 않아 이 흔들림이 한 트랙 안에서 일어나지
    // 않는다 → 사람·동물을 한 그룹으로 묶은 설정(TRACKER_CLASS_GROUPS=0,15,16)에서 내보내기 규칙을 검증한다.
    void testClassFlip() {
        std::printf("[9] class flip: subject and companion follow one identity rule\n");
        auto p = baseParams();
        p.loiter_dwell_sec = 0.5f;
        p.tracker.class_groups = {{kPerson, 15, kDog}};
        FakeExtractor ex;
        FakeGallery gal;
        graph::SpatioTemporalGraph g(kW, kH, p, &ex, &gal);
        const cv::Mat frame(kH, kW, CV_8UC3, cv::Scalar(0, 0, 0));
        std::vector<Event> all;
        int a = -1, y = -1;
        for (int i = 0; i <= 12; ++i) {
            const int cls = (i >= 2 && i <= 7) ? kDog : kPerson;
            std::vector<inference::Detection> d{det(100, 100, 100, 250, cls), det(600, 100, 100, 250)};
            for (auto& e : g.update(d, (i + 1) * kStep, frame)) all.push_back(std::move(e));
            a = d[0].track_id;
            y = d[1].track_id;
        }
        const Event* ua = find(all, EventType::UnknownDetected, a);
        CHECK(ua != nullptr, "A was never resolved");
        const std::string a_pid = ua ? ua->profile_id : std::string("?");

        // 개로 흔들린 동안
        const Event* as = findLoiter(all, a, graph::LoiterPhase::Started);
        const Event* ys = findLoiter(all, y, graph::LoiterPhase::Started);
        CHECK(as && as->class_id == kDog && as->profile_id.empty() && !as->profile_known,
              "A Started (dog) class=%d profile=%s", as ? as->class_id : -1, as ? as->profile_id.c_str() : "-");
        CHECK(ys && ys->present.size() == 1, "Y Started present size=%zu", ys ? ys->present.size() : 99);
        if (ys && ys->present.size() == 1) {
            const auto& o = ys->present[0];
            CHECK(o.track_id == a && o.class_id == kDog && o.profile_id.empty() && !o.profile_known,
                  "Y sees A trk=%d class=%d profile=%s", o.track_id, o.class_id, o.profile_id.c_str());
            if (as) CHECK(o.profile_id == as->profile_id && o.class_id == as->class_id,
                          "subject vs companion identity differ for the same frame");
        }

        // 사람으로 돌아온 뒤
        const auto ended = g.endObservation();
        const Event* ae = find(ended, EventType::Loitering, a);
        const Event* ye = find(ended, EventType::Loitering, y);
        CHECK(ae && ae->class_id == kPerson && ae->profile_id == a_pid,
              "A Ended (person again) class=%d profile=%s want %s", ae ? ae->class_id : -1,
              ae ? ae->profile_id.c_str() : "-", a_pid.c_str());
        CHECK(ye && ye->present.size() == 1 && ye->present[0].track_id == a &&
              ye->present[0].class_id == kPerson && ye->present[0].profile_id == a_pid,
              "Y Ended sees A profile=%s want %s",
              (ye && !ye->present.empty()) ? ye->present[0].profile_id.c_str() : "-", a_pid.c_str());
    }

    // ================= 10: 측정 로그(TRACKER_LOG_CLASS_SWITCH)는 판정을 바꾸지 않는다 + 집계 =================
    std::string digest(const std::vector<Event>& evs) {
        std::string s;
        for (const auto& e : evs) {
            s += fmt::format("{}|{}|{}|{},{},{},{}|{}|{}|{}|{}|", static_cast<int>(e.type), e.track_id,
                             e.class_id, e.box.x, e.box.y, e.box.width, e.box.height, e.timestamp_ns,
                             e.profile_id, e.profile_known, graph::describe(e));
            for (const auto& o : e.present)
                s += fmt::format("{}:{}:{},{},{},{}:{}:{};", o.track_id, o.class_id, o.box.x, o.box.y,
                                 o.box.width, o.box.height, o.profile_id, o.profile_known);
            s += "\n";
        }
        return s;
    }

    void testSwitchLog() {
        std::printf("[10] class-switch measurement log: no effect on decisions, counts\n");
        // a) 같은 시나리오(Re-ID·ghost·클래스 필터 포함)를 로그 on/off 로 → 이벤트 전부 동일
        const FallScenario off = runFall(16, false);
        const FallScenario on = runFall(16, true);
        CHECK(!off.all.empty() && digest(off.all) == digest(on.all), "events differ with log on (%zu vs %zu)",
              off.all.size(), on.all.size());

        // b) 집계: person 트랙 A 에 개가 겹쳐 들어와 IoU 가 더 큰 개 검출을 A 가 가져감(전환 0->16),
        //    사람은 새 트랙. 다음 프레임엔 같은 물체에 person·dog 이중 검출(교차 클래스 겹침).
        graph::ObjectTracker::Params tp;
        tp.log_class_switch = true;
        tp.class_groups = {};   // 클래스 무관 매칭(게이트 끔)에서 전환이 집계되는지 — 게이트는 [11] 에서
        graph::ObjectTracker t(tp);
        std::uint64_t ts = kStep;
        auto step = [&](std::vector<inference::Detection> d) { t.update(d, ts); ts += kStep; return d; };
        for (int i = 0; i < 3; ++i) step({det(100, 100, 100, 250)});
        const auto f3 = step({det(105, 110, 100, 240, kDog), det(160, 100, 100, 250)});
        step({det(105, 110, 100, 240, kDog), det(110, 112, 100, 240)});
        const auto& cs = t.classSwitchStats();
        CHECK(f3[0].track_id == 0 && f3[1].track_id == 1, "f3 tracks dog->%d person->%d",
              f3[0].track_id, f3[1].track_id);
        CHECK(cs.frames == 5 && cs.switches == 1, "frames=%lld switches=%lld", cs.frames, cs.switches);
        const auto sw = cs.switch_by_class.find({kPerson, kDog});
        CHECK(sw != cs.switch_by_class.end() && sw->second == 1, "switch 0->16 count");
        const auto dp = cs.dup_by_class.find({kPerson, kDog});
        CHECK(cs.dup_frames == 1 && dp != cs.dup_by_class.end() && dp->second == 1,
              "dup frames=%lld pairs=%lld", cs.dup_frames, cs.dup_pairs);
        CHECK(t.createdTracks() == 2, "created tracks=%d", t.createdTracks());

        // c) 기본 꺼짐: 집계 안 쌓임
        graph::ObjectTracker t0;
        std::vector<inference::Detection> d0{det(100, 100, 100, 250)};
        t0.update(d0, kStep);
        CHECK(!t0.classSwitchLogEnabled() && t0.classSwitchStats().frames == 0, "default must be off");

        // d) 박스 로그(TRACKER_LOG_BOXES)도 판정을 바꾸지 않는다 — 같은 시나리오 on/off 이벤트 동일
        const FallScenario boxes_on = runFall(16, false, true);
        CHECK(digest(off.all) == digest(boxes_on.all), "events differ with box log on (%zu vs %zu)",
              off.all.size(), boxes_on.all.size());
        CHECK(!t0.boxLogEnabled() && t0.boxLogLines() == 0, "box log default must be off");

        // e) 줄 수: 새 트랙 1 + 매칭 2 → 3, 2 s 넘게 안 보이면 prune 1, clear 는 트랙이 있을 때만 1
        {
            graph::ObjectTracker::Params bp;
            bp.log_boxes = true;
            bp.gate_classes = {kPerson};   // 대상 클래스만 (graph 는 event_classes 를 넣는다)
            graph::ObjectTracker bt(bp);
            std::uint64_t bts = kStep;
            auto bstep = [&](std::vector<inference::Detection> d) { bt.update(d, bts); bts += kStep; };
            for (int i = 0; i < 3; ++i) bstep({det(100, 100, 100, 250), det(400, 300, 120, 80, 56)});   // + 의자(비대상)
            CHECK(bt.boxLogLines() == 3, "box lines after 3 frames=%lld (want 3: spawn + 2 matched, chair skipped)",
                  bt.boxLogLines());
            bts += 3'000'000'000ULL;   // max_missed_sec(2 s) 를 넘김
            bstep({det(400, 300, 120, 80, 56)});
            CHECK(bt.boxLogLines() == 4 && bt.tracks().size() == 1, "prune line: lines=%lld tracks=%zu",
                  bt.boxLogLines(), bt.tracks().size());
            bt.clear();   // 의자 트랙만 남아 있었음 → clear 줄 1 (사라지는 트랙 표시는 클래스 무관)
            bt.clear();   // 빈 상태 → 줄 없음
            CHECK(bt.boxLogLines() == 5, "clear lines=%lld (want 5)", bt.boxLogLines());
        }
        // f) 상한: 2 줄에서 멈춤 (경고 1회), 판정은 계속
        {
            graph::ObjectTracker::Params cp;
            cp.log_boxes = true;
            cp.log_boxes_max = 2;
            graph::ObjectTracker ct(cp);
            std::uint64_t cts = kStep;
            std::vector<inference::Detection> last;
            for (int i = 0; i < 5; ++i) {
                last = {det(100, 100, 100, 250)};
                ct.update(last, cts);
                cts += kStep;
            }
            CHECK(ct.boxLogLines() == 2 && last[0].track_id == 0 && ct.tracks().count(0) &&
                      ct.tracks().at(0).hits == 5,
                  "cap: lines=%lld track=%d hits=%d", ct.boxLogLines(), last[0].track_id,
                  ct.tracks().count(0) ? ct.tracks().at(0).hits : -1);
        }
    }

    // ================= 11: 클래스 게이트 + 그룹 NMS =================
    inference::Detection detc(int x, int y, int w, int h, int cls, float conf) {
        auto d = det(x, y, w, h, cls);
        d.confidence = conf;
        return d;
    }

    // 11a: 소파에 앉은 사람. 프레임 3 에서 YOLO 박스가 서로 자리를 바꾼 것처럼 나옴(사람 박스 ≈ 이전 소파 자리,
    //      소파 박스 ≈ 이전 사람 자리) → 클래스 무관 greedy 는 IoU 1.0 쌍으로 트랙을 맞바꾼다 [dog1 실측 패턴].
    //      게이트 ON: 사람 트랙은 사람 검출만 → 트랙·정체성 유지. 게이트 OFF: 맞바뀜(테스트가 차이를 잡는지 확인).
    struct CouchRun {
        int person_trk_before = -1, person_trk_after = -1, couch_trk_before = -1, couch_trk_after = -1;
        std::string profile_after;
        int class_after = -1;
        const Event* started = nullptr;
        std::vector<Event> all;
    };
    CouchRun runCouch(bool gate) {
        auto p = baseParams();
        p.loiter_dwell_sec = 0.5f;
        if (!gate) p.tracker.class_groups = {};
        FakeExtractor ex;
        FakeGallery gal;
        graph::SpatioTemporalGraph g(kW, kH, p, &ex, &gal);
        const cv::Mat frame(kH, kW, CV_8UC3, cv::Scalar(0, 0, 0));
        CouchRun r;
        const cv::Rect person(150, 260, 500, 320), couch(100, 300, 600, 300);
        const cv::Rect person_sw(110, 290, 590, 310), couch_sw(150, 260, 500, 320);
        for (int i = 0; i < 10; ++i) {
            const bool sw = (i == 3);
            const cv::Rect pb = sw ? person_sw : person, cb = sw ? couch_sw : couch;
            std::vector<inference::Detection> d{det(pb.x, pb.y, pb.width, pb.height, kPerson),
                                                det(cb.x, cb.y, cb.width, cb.height, kCouch)};
            for (auto& e : g.update(d, (i + 1) * kStep, frame)) r.all.push_back(std::move(e));
            if (i == 2) { r.person_trk_before = d[0].track_id; r.couch_trk_before = d[1].track_id; }
            if (i == 3) { r.person_trk_after = d[0].track_id; r.couch_trk_after = d[1].track_id; }
        }
        const auto& tracks = g.tracker().tracks();
        const auto it = tracks.find(r.person_trk_before);
        if (it != tracks.end()) {
            r.profile_after = it->second.profile_id;
            r.class_after = it->second.class_id;
        }
        return r;
    }

    void testClassGate() {
        std::printf("[11a] class gate: person sitting on a couch keeps its track and identity\n");
        CouchRun on = runCouch(true);
        CHECK(on.person_trk_after == on.person_trk_before && on.couch_trk_after == on.couch_trk_before,
              "gate ON: person %d->%d couch %d->%d", on.person_trk_before, on.person_trk_after,
              on.couch_trk_before, on.couch_trk_after);
        CHECK(on.class_after == kPerson && on.profile_after.rfind("unknown-", 0) == 0,
              "gate ON: person track class=%d profile=%s", on.class_after, on.profile_after.c_str());
        const Event* st = findLoiter(on.all, on.person_trk_before, graph::LoiterPhase::Started);
        CHECK(st && st->class_id == kPerson && st->profile_id == on.profile_after,
              "gate ON: person Started class=%d profile=%s", st ? st->class_id : -1,
              st ? st->profile_id.c_str() : "-");
        // 대조: 게이트 OFF 면 같은 입력에서 트랙이 맞바뀐다 (테스트 입력이 실측 패턴을 재현하는지)
        CouchRun off = runCouch(false);
        CHECK(off.person_trk_after == off.couch_trk_before && off.couch_trk_after == off.person_trk_before,
              "gate OFF control: expected swap, person %d->%d couch %d->%d", off.person_trk_before,
              off.person_trk_after, off.couch_trk_before, off.couch_trk_after);

        std::printf("[11b] person <-> dog blocked (decision), dog <-> cat allowed\n");
        {
            auto p = baseParams();
            graph::SpatioTemporalGraph g(kW, kH, p);
            const cv::Rect b(300, 200, 200, 300);
            auto one = [&](int i, int cls) {
                std::vector<inference::Detection> d{det(b.x, b.y, b.width, b.height, cls)};
                g.update(d, (i + 1) * kStep);
                return d[0].track_id;
            };
            const int a0 = one(0, kPerson), a1 = one(1, kPerson);
            const int adog = one(2, kDog);      // 같은 자리의 dog 1 프레임 → 사람 트랙에 붙지 않음
            const int a3 = one(3, kPerson);     // 사람으로 돌아오면 원래 트랙
            CHECK(a0 == a1 && a3 == a0 && adog != a0, "person/dog: %d %d dog=%d %d", a0, a1, adog, a3);
            const int c0 = one(10, kDog);       // 같은 자리의 동물 트랙 (사람 트랙과는 매칭 안 됨)
            for (int i = 11; i < 13; ++i) one(i, kDog);
            const int c1 = one(13, 15), c2 = one(14, kDog), c3 = one(15, 15);   // cat↔dog 깜빡임
            CHECK(c1 == c0 && c2 == c0 && c3 == c0, "cat<->dog flicker must keep the track: %d %d %d %d",
                  c0, c1, c2, c3);
        }
    }

    void testGroupNms() {
        std::printf("[11c] group NMS: one animal with cat+dog boxes -> one detection, one track\n");
        auto run = [](bool nms, int& created, long long& dropped, std::size_t& kept_last, int& cls_last) {
            auto p = baseParams();
            if (!nms) p.group_nms_classes = {};
            graph::SpatioTemporalGraph g(kW, kH, p);
            for (int i = 0; i < 8; ++i) {
                // 같은 동물: dog·cat 박스(IoU≈0.97). confidence 우위가 프레임마다 바뀐다
                const float cd = (i % 3 == 2) ? 0.5f : 0.8f, cc = (i % 3 == 2) ? 0.7f : 0.6f;
                std::vector<inference::Detection> d{detc(500, 300, 200, 150, kDog, cd),
                                                    detc(502, 301, 198, 150, 15, cc),
                                                    detc(900, 300, 200, 150, 15, 0.9f),      // 다른 동물 (안 겹침)
                                                    detc(495, 250, 220, 300, kPerson, 0.9f)}; // 동물을 안은 사람
                g.update(d, (i + 1) * kStep);
                kept_last = d.size();
                cls_last = -1;
                for (const auto& x : d) if (x.box.x == 500 || x.box.x == 502) cls_last = x.class_id;
            }
            created = g.tracker().createdTracks();
            dropped = g.groupNmsDropped();
        };
        int created_on = 0, created_off = 0, cls_on = -1, cls_off = -1;
        long long dropped_on = 0, dropped_off = 0;
        std::size_t kept_on = 0, kept_off = 0;
        run(true, created_on, dropped_on, kept_on, cls_on);
        run(false, created_off, dropped_off, kept_off, cls_off);
        // ON: 동물 1(이중 박스 → 1) + 다른 동물 1 + 사람 1 = 트랙 3, 프레임마다 1개 제거
        CHECK(created_on == 3 && dropped_on == 8 && kept_on == 3, "ON: created=%d dropped=%lld kept=%zu",
              created_on, dropped_on, kept_on);
        // 마지막 프레임(i=7, 7%3=1): dog 0.8 > cat 0.6 → dog 박스·클래스가 남음
        CHECK(cls_on == kDog, "ON: kept class=%d want dog (higher confidence)", cls_on);
        // OFF: 이중 박스가 트랙 2개를 만든다 (실측 dog1 트랙 1·9 와 같은 상황)
        CHECK(created_off == 4 && dropped_off == 0 && kept_off == 4, "OFF: created=%d dropped=%lld kept=%zu",
              created_off, dropped_off, kept_off);
    }

#ifdef USE_GRPC
    // ================= 8b: ProfileChangesResponse → SyncBatch (wire 왕복 포함) =================
    void testProfileChangeMapper() {
        std::printf("[8b] ProfileChangesResponse -> SyncBatch (sub_embeddings, rebuild pair order, unknown change kind)\n");
        namespace pb = edge::event::v1;
        pb::ProfileChangesResponse resp;
        resp.set_version(42);
        resp.set_reset(true);
        resp.set_has_more(true);
        auto* rem = resp.add_changes();
        rem->set_version(41);
        rem->mutable_remove()->set_profile_id("p-dad");
        rem->mutable_remove()->set_rebuild_version(40);
        auto* up = resp.add_changes();
        up->set_version(41);
        auto* u = up->mutable_upsert();
        u->set_profile_id("p-dad");
        u->set_display_name("아빠");
        u->set_rebuild_version(40);
        u->add_merged_from("unknown-a");
        u->add_merged_from("unknown-b");
        for (const float f : {0.6f, 0.8f}) u->add_embedding(f);
        const std::vector<std::vector<float>> subs = {{1.0f, 0.0f, 0.5f}, {}, {0.25f, -0.75f}};   // 길이가 달라도·비어도 그대로
        for (const auto& s : subs) {
            auto* v = u->add_sub_embeddings();
            for (const float f : s) v->add_values(f);
        }
        resp.add_changes()->set_version(42);   // oneof 없음(모르는 변경 종류) → 건너뜀
        auto* plain = resp.add_changes();
        plain->set_version(42);
        plain->mutable_upsert()->set_profile_id("p-old");   // 옛 서버: 필드 5 없음
        std::string wire;
        pb::ProfileChangesResponse back;
        CHECK(resp.SerializeToString(&wire) && back.ParseFromString(wire), "8b: wire round-trip");
        identity::SyncBatch b;
        b.camera_id = "keep";
        b.has_more = false;
        b.changes.resize(3);   // 재사용된 batch 의 옛 내용은 지워진다
        const bool more = transmit::toSyncBatch(back, b);
        CHECK(more && b.version == 42 && b.reset && b.camera_id == "keep" && !b.has_more && b.changes.size() == 3,
              "8b: version/reset copied, has_more returned, camera_id left to the agent, unknown change skipped (%zu)",
              b.changes.size());
        if (b.changes.size() == 3) {
            const auto& r0 = b.changes[0];
            const auto& r1 = b.changes[1].upsert;
            CHECK(r0.remove && r0.version == 41 && r0.upsert.profile_id == "p-dad" && !b.changes[1].remove &&
                      b.changes[1].version == 41 && r1.profile_id == "p-dad",
                  "8b: the rebuild pair keeps its order (Remove, then Upsert) and versions");
            const std::vector<std::string> want_merged = {"unknown-a", "unknown-b"};
            const std::vector<float> want_emb = {0.6f, 0.8f};
            CHECK(r1.display_name == "아빠" && r1.merged_from == want_merged && r1.embedding == want_emb,
                  "8b: name, merged_from and embedding copied");
            CHECK(r1.sub_embeddings == subs, "8b: sub_embeddings copied element by element, empty element kept (%zu)",
                  r1.sub_embeddings.size());
            CHECK(b.changes[2].upsert.profile_id == "p-old" && b.changes[2].upsert.sub_embeddings.empty() &&
                      b.changes[2].upsert.embedding.empty() && b.changes[2].upsert.rebuild_version == 0,
                  "8b: an Upsert without fields 5/6 gives no sub_embeddings and rebuild_version 0");
            CHECK(r0.upsert.rebuild_version == 40 && r1.rebuild_version == 40,
                  "8b: rebuild_version copied from the pair's Remove and from the Upsert");
        }
    }

    // ================= 8: toDto / encode round-trip =================
    // 녹화 조각 헤더(ClipHeader 14–18) — ClipMeta → wire round-trip. 계약(proto 주석)을 고정한다.
    void testClipHeaderMapper() {
        std::printf("[8c] ClipMeta -> ClipHeader round-trip (event clip / recording segment)\n");
        namespace pb = edge::event::v1;
        clip::ClipMeta ev;
        ev.event_id = "cam-1-1700000000000-7";
        ev.camera_id = "cam-1";
        ev.start_wall_ms = 1700000001000LL;
        ev.end_wall_ms = 1700000011000LL;
        ev.event_wall_ms = 1700000009000LL;
        ev.content_type = "video/mp4";
        ev.width = 640; ev.height = 360; ev.fps = 30;
        ev.keyframe_jpeg = "JPEG";
        ev.extra_event_ids = {"cam-1-1700000000000-8", "", "cam-1-1700000000000-7", "cam-1-1700000000000-8"};
        pb::ClipHeader h;
        CHECK(h.ParseFromString(transmit::encodeClipHeader(ev)), "event clip header parse failed");
        CHECK(h.event_id() == ev.event_id && h.event_wall_ms() == ev.event_wall_ms && h.keyframe_jpeg() == "JPEG" &&
                  h.extra_event_ids_size() == 1 && h.extra_event_ids(0) == "cam-1-1700000000000-8",
              "event clip: id/event time/keyframe kept, extra ids deduplicated (%d)", h.extra_event_ids_size());
        CHECK(h.recording_run_id().empty() && h.segment_index() == 0 && h.segment_end() == pb::SEGMENT_END_UNSPECIFIED &&
                  h.episode_ids_size() == 0 && h.segment_init_size() == 0,
              "event clip carries no segment fields");
        // 이벤트 클립에 조각 값이 남아 있어도(run id 없음) 싣지 않는다
        clip::ClipMeta stray = ev;
        stray.segment_index = 4;
        stray.segment_end = clip::SegmentEnd::Continues;
        stray.episode_ids = {"cam-1-1700000000000-ep3"};
        stray.segment_init_size = 700;
        CHECK(transmit::encodeClipHeader(stray) == transmit::encodeClipHeader(ev),
              "segment values without a run id are not sent (bytes equal to the plain event clip)");

        clip::ClipMeta sg;
        sg.recording_run_id = "cam-1-1700000000000-r2";
        sg.segment_index = 3;
        sg.event_id = sg.recording_run_id + "-s3";
        sg.camera_id = "cam-1";
        sg.start_wall_ms = 1700000030000LL;
        sg.end_wall_ms = 1700000040033LL;
        sg.event_wall_ms = 123;                 // 계약: start_wall_ms 로 나간다
        sg.content_type = "video/mp2t";
        sg.width = 640; sg.height = 360; sg.fps = 30;
        sg.truncated = true;
        sg.keyframe_jpeg = "JPEG";              // 계약: 비운다
        sg.extra_event_ids = {"cam-1-1700000000000-9"};
        sg.segment_end = clip::SegmentEnd::Continues;
        sg.episode_ids = {"cam-1-1700000000000-ep3", "", "cam-1-1700000000000-ep5", "cam-1-1700000000000-ep3"};
        sg.segment_init_size = 0;
        pb::ClipHeader g;
        CHECK(g.ParseFromString(transmit::encodeClipHeader(sg)), "segment header parse failed");
        CHECK(g.recording_run_id() == "cam-1-1700000000000-r2" && g.segment_index() == 3 &&
                  g.event_id() == "cam-1-1700000000000-r2-s3" && g.segment_end() == pb::SEGMENT_END_CONTINUES,
              "segment: run id, index, event_id = <run>-s<index>, end = CONTINUES (%d)", static_cast<int>(g.segment_end()));
        CHECK(g.episode_ids_size() == 2 && g.episode_ids(0) == "cam-1-1700000000000-ep3" &&
                  g.episode_ids(1) == "cam-1-1700000000000-ep5",
              "segment: episode ids without empty values and duplicates, order kept (%d)", g.episode_ids_size());
        CHECK(g.event_wall_ms() == sg.start_wall_ms && g.keyframe_jpeg().empty() && g.extra_event_ids_size() == 0,
              "segment: event_wall_ms = start_wall_ms, no keyframe, no extra event ids");
        CHECK(g.content_type() == "video/mp2t" && g.segment_init_size() == 0 && g.truncated() &&
                  g.start_wall_ms() == sg.start_wall_ms && g.end_wall_ms() == sg.end_wall_ms && g.total_bytes() == 0,
              "segment: content type, init size 0 (TS), truncated, times kept, total_bytes left to the sender");
        for (const auto& [e, want] : {std::pair{clip::SegmentEnd::RunEnd, pb::SEGMENT_END_RUN_END},
                                      std::pair{clip::SegmentEnd::Interrupted, pb::SEGMENT_END_INTERRUPTED}}) {
            sg.segment_end = e;
            pb::ClipHeader k;
            CHECK(k.ParseFromString(transmit::encodeClipHeader(sg)) && k.segment_end() == want,
                  "segment end %d maps to wire %d", static_cast<int>(e), static_cast<int>(want));
        }
        sg.content_type = "video/mp4";
        sg.segment_init_size = 742;
        pb::ClipHeader f;
        CHECK(f.ParseFromString(transmit::encodeClipHeader(sg)) && f.segment_init_size() == 742 &&
                  f.content_type() == "video/mp4",
              "fmp4 segment carries its init size (%u)", f.segment_init_size());
        CHECK(transmit::encodeClipHeader(sg) == transmit::encodeClipHeader(sg), "segment header encoding is deterministic");
    }

    void testMapper() {
        std::printf("[8] toDto/encode round-trip\n");
        const FallScenario s = runFall(16);
        const Event* fall = find(s.all, EventType::Fall, s.tid.at('A'));
        CHECK(fall != nullptr, "no Fall event");
        if (!fall) return;
        Event ev = *fall;
        ev.frame_width = kW;
        ev.frame_height = kH;

        transmit::EventStamp st{"cam-1-1700000000000-7", 1700000000123LL, "cam-1-1700000000000"};
        const std::string bytes = transmit::encode(ev, "cam-1", st);
        edge::event::v1::EventDTO dto;
        CHECK(dto.ParseFromString(bytes), "parse failed");
        CHECK(dto.present_size() == static_cast<int>(ev.present.size()), "present_size=%d want=%zu",
              dto.present_size(), ev.present.size());
        for (int i = 0; i < dto.present_size() && i < static_cast<int>(ev.present.size()); ++i) {
            const auto& w = dto.present(i);
            const auto& o = ev.present[i];
            CHECK(w.track_id() == o.track_id && w.class_id() == o.class_id &&
                  w.box().x() == o.box.x && w.box().y() == o.box.y &&
                  w.box().width() == o.box.width && w.box().height() == o.box.height &&
                  w.profile_id() == o.profile_id && w.profile_known() == o.profile_known,
                  "present[%d] mismatch (trk %d vs %d)", i, w.track_id(), o.track_id);
        }
        // 주체 필드·태그는 기존과 같음
        CHECK(dto.track_id() == ev.track_id && dto.profile_id() == ev.profile_id, "subject fields");
        CHECK(dto.semantic_tag() == graph::describe(ev), "semantic_tag");
        // 재인코딩이 바이트 단위로 같다 (재전송 동일성)
        CHECK(transmit::encode(ev, "cam-1", st) == bytes, "encode not deterministic");

        // 빈 present → 필드 없음 (구 엣지와 같은 wire 크기)
        Event bare = ev;
        bare.present.clear();
        const std::string bare_bytes = transmit::encode(bare, "cam-1", st);
        edge::event::v1::EventDTO dto2;
        CHECK(dto2.ParseFromString(bare_bytes) && dto2.present_size() == 0, "empty present");
        std::printf("  EventDTO bytes: with present(%zu)=%zu, without=%zu -> +%zu B\n",
                    ev.present.size(), bytes.size(), bare_bytes.size(), bytes.size() - bare_bytes.size());

        // STARTED 의 시각은 체류 시작보다 lead 만큼 앞이다(판정 − dwell − lead) → episode_start_wall_ms 는 wall 보다 뒤여야
        // 한다(예전 매퍼는 0 으로 잘라 시작을 wall 로 당겼다)
        graph::LoiteringData ld;
        ld.phase = graph::LoiterPhase::Started;
        ld.episode_seq = 3;
        ld.episode_start_ns = 10'500'000'000ULL;
        const Event started = Event::loitering(7, 0, cv::Rect(1, 2, 3, 4), 10'000'000'000ULL, ld);
        edge::event::v1::EventDTO dto3;
        CHECK(dto3.ParseFromString(transmit::encode(started, "cam-1", st)) &&
                  dto3.loitering().episode_start_wall_ms() == st.wall_time_unix_ms + 500,
              "8: STARTED episode_start_wall_ms = wall + 500 ms (got wall %+lld ms)",
              static_cast<long long>(dto3.loitering().episode_start_wall_ms() - st.wall_time_unix_ms));

        // judged_wall_ms (proto 20): stamper 가 발생·판정을 같은 now 로 환산 → 차이 = steady 간격, DTO 에 실림
        {
            transmit::EventStamper sp("cam-j");
            const std::uint64_t now = 100'000'000'000ULL;
            const std::int64_t sys = 1'700'000'100'000LL;
            Event f2 = ev;   // Fall: 발생 = 판정 − 2 s
            f2.timestamp_ns = 90'000'000'000ULL;
            f2.judged_ns = 92'000'000'000ULL;
            const auto sj = sp.stamp(f2.timestamp_ns, f2.judgedNs(), now, sys);
            edge::event::v1::EventDTO dj;
            CHECK(dj.ParseFromString(transmit::encode(f2, "cam-j", sj)) && dj.wall_time_unix_ms() == sys - 10'000 &&
                      dj.judged_wall_ms() == sys - 8'000,
                  "8j: Fall judged_wall_ms = wall + 2000 ms (wall %+lld, judged %+lld)",
                  static_cast<long long>(dj.wall_time_unix_ms() - sys), static_cast<long long>(dj.judged_wall_ms() - sys));
            Event same = ev;   // judged_ns 0 → 판정 = 발생
            same.timestamp_ns = 95'000'000'000ULL;
            same.judged_ns = 0;
            const auto ss2 = sp.stamp(same.timestamp_ns, same.judgedNs(), now, sys);
            CHECK(ss2.judged_wall_ms == ss2.wall_time_unix_ms, "8j: judged_ns 0 -> judged = wall");
            edge::event::v1::EventDTO dl;   // 직접 만든 스탬프(judged 0) → DTO 는 wall 로 채움(0 을 보내지 않음)
            CHECK(dl.ParseFromString(transmit::encode(ev, "cam-1", st)) && dl.judged_wall_ms() == st.wall_time_unix_ms,
                  "8j: a stamp without judged time sends wall time, never 0");
            // 지연 전송(10 s 뒤 환산)에도 같은 값 — now 와 이벤트 시각이 함께 움직임
            const auto late = sp.stamp(f2.timestamp_ns, f2.judgedNs(), now + 10'000'000'000ULL, sys + 10'000);
            CHECK(late.wall_time_unix_ms == sj.wall_time_unix_ms && late.judged_wall_ms == sj.judged_wall_ms,
                  "8j: stamping later gives the same wall and judged times");
        }
    }
#endif

    // ================= 12: 머무름·이동 파편화 (F1 2D 이동 필수 / F2 episode 이어 붙이기) =================
    inference::Detection detP(int x, int y, int w, int h, float X, float Y, float Z) {
        inference::Detection d = det(x, y, w, h);
        d.depth = 1.0f / Z;
        d.position = spatial::Point3D{X, Y, Z};
        d.has_position = true;
        return d;
    }

    struct FragCount {
        int started = 0, ended = 0, ended_cut = 0, transits = 0;
        std::vector<const Event*> ended_evs, started_evs;
    };
    FragCount countFrag(const std::vector<Event>& evs) {
        FragCount c;
        for (const auto& e : evs) {
            if (e.type == EventType::Transit) ++c.transits;
            if (e.type != EventType::Loitering) continue;
            const auto& l = std::get<graph::LoiteringData>(e.payload);
            if (l.phase == graph::LoiterPhase::Started) {
                ++c.started;
                c.started_evs.push_back(&e);
            } else {
                ++c.ended;
                if (l.observation_cut) ++c.ended_cut;
                c.ended_evs.push_back(&e);
            }
        }
        return c;
    }

    // 정지한 사람 + 평활 Z 가 몇 초 주기로 ±0.15 흐름 (실측 long.mp4 정지 구간 Z 범위 p50 0.15 를 흉내).
    // 박스(2D)는 고정. 60 s, 10 fps.
    std::vector<Event> runZDrift(bool f1, float merge_sec, graph::SpatioTemporalGraph::SettleStats* st = nullptr,
                                 float radius_box_k = 0.0f, bool radius_box_f1_only = false) {
        auto p = baseParams();
        p.loiter_dwell_sec = 3.0f;
        p.settle_sec = 1.0f;
        p.move_require_2d = f1;
        p.loiter_merge_sec = merge_sec;
        p.radius_box_k = radius_box_k;
        p.radius_box_f1_only = radius_box_f1_only;
        graph::SpatioTemporalGraph g(kW, kH, p);
        std::vector<Event> all;
        for (int i = 0; i < 600; ++i) {
            const double t = i * 0.1;
            // 16 s 주기: 7 s 는 0.40, 1 s 전이, 7 s 는 0.70, 1 s 전이 (차 0.30 = ±0.15). 고원이 dwell(3 s)+
            // leave(1 s)+settle(1 s) 보다 길어야 대조군(F1·F2 끔)에서 실제로 "떠남 → 재정착 → Started" 가 난다.
            const double ph = std::fmod(t, 16.0);
            const double z = ph < 7.0 ? 0.40 : ph < 8.0 ? 0.40 + 0.30 * (ph - 7.0) : ph < 15.0 ? 0.70
                                                                                     : 0.70 - 0.30 * (ph - 15.0);
            std::vector<inference::Detection> d{detP(500, 200, 120, 300, 0.02f, -0.05f, static_cast<float>(z))};
            for (auto& e : g.update(d, (i + 1) * kStep)) all.push_back(std::move(e));
        }
        for (auto& e : g.endObservation()) all.push_back(std::move(e));
        if (st) *st = g.settleStats();
        return all;
    }

    // 25: 3D 위치는 고정, 박스만 움직임. walk = true 면 1.5 s 뒤부터 오른쪽으로 100 px/s, false 면 0/+100 px 를 번갈아(흔들림).
    FragCount runFar2D(float k, bool walk, graph::SpatioTemporalGraph::SettleStats* st) {
        auto p = baseParams();
        p.loiter_dwell_sec = 3.0f;
        p.settle_sec = 1.0f;
        p.move_2d_far_k = k;
        graph::SpatioTemporalGraph g(kW, kH, p);
        static std::vector<Event> all;
        all.clear();
        for (int i = 0; i < 80; ++i) {   // 8 s
            const double t = i * 0.1;
            int x = 300;
            if (walk) x += t > 1.5 ? static_cast<int>((t - 1.5) * 100.0) : 0;
            else x += (i % 2) ? 100 : 0;
            // 넓은 박스: 100 px 흔들림에도 IoU 로 같은 트랙
            std::vector<inference::Detection> d{detP(x, 200, 300, 400, 0.02f, -0.05f, 0.40f)};
            for (auto& e : g.update(d, (i + 1) * kStep)) all.push_back(std::move(e));
        }
        if (st) *st = g.settleStats();
        return countFrag(all);
    }

    void testFar2DMove() {
        std::printf("[25] F1 reverse: far 2D move counts as movement even if 3D stays (move_2d_far_k)\n");
        graph::SpatioTemporalGraph::SettleStats st{}, st0{};
        const auto on = runFar2D(2.0f, true, &st);
        const auto off = runFar2D(0.0f, true, &st0);
        CHECK(on.started == 0 && st.far_2d_moves > 0,
              "25a walking out (3D fixed, 2D 100 px/s): started=%d far_2d_moves=%lld (want 0 / >0)", on.started,
              st.far_2d_moves);
        CHECK(off.started == 1 && st0.far_2d_moves == 0, "25a control (k 0): started=%d far_2d_moves=%lld (want 1 / 0)",
              off.started, st0.far_2d_moves);
        graph::SpatioTemporalGraph::SettleStats stj{};
        const auto jit = runFar2D(2.0f, false, &stj);
        CHECK(jit.started == 1 && stj.far_2d_moves == 0,
              "25b still person, box jitter 100 px (< 2R 128): started=%d far_2d_moves=%lld (want 1 / 0)", jit.started,
              stj.far_2d_moves);
        CHECK(graph::SpatioTemporalGraph::Params{}.move_2d_far_k == 2.0f, "25c default move_2d_far_k = 2");
        // d: 1.5 s 정지(정착) → 100/200/200/100 px 나갔다 돌아옴(0.4 s) → 정지. 첫 STARTED 의 판정 시각과 즉시 떠남 수.
        auto excursion = [](float k, double* first_started, long long* leaves) {
            auto p = baseParams();
            p.loiter_dwell_sec = 3.0f;
            p.settle_sec = 1.0f;
            p.move_2d_far_k = k;
            graph::SpatioTemporalGraph g(kW, kH, p);
            *first_started = -1.0;
            static const int off[] = {100, 200, 200, 100};
            for (int i = 0; i < 100; ++i) {
                const int x = 300 + ((i >= 15 && i < 19) ? off[i - 15] : 0);
                std::vector<inference::Detection> d{detP(x, 200, 300, 400, 0.02f, -0.05f, 0.40f)};
                for (auto& e : g.update(d, (i + 1) * kStep)) {
                    if (*first_started < 0 && e.type == EventType::Loitering &&
                        std::get<graph::LoiteringData>(e.payload).phase == graph::LoiterPhase::Started)
                        *first_started = e.judged_ns / 1e9;
                }
            }
            *leaves = g.settleStats().far_2d_leaves;
        };
        double fs_on = 0, fs_off = 0;
        long long lv_on = 0, lv_off = 0;
        excursion(2.0f, &fs_on, &lv_on);
        excursion(0.0f, &fs_off, &lv_off);
        CHECK(lv_on >= 1 && fs_on > 4.5, "25d short far excursion after settling ends the segment: leaves=%lld, first STARTED judged %.1f s (want >= 1, > 4.5)",
              lv_on, fs_on);
        CHECK(lv_off == 0 && fs_off > 0 && fs_off < 3.5, "25d control (k 0): leave-wait absorbs it: leaves=%lld, STARTED judged %.1f s (want 0, < 3.5)",
              lv_off, fs_off);
    }

    // 25e–h: 먼 2D 이동의 빠진 경우들(N8). 박스는 넓게(300 px). 한 프레임에 200 px 를 뛰면 IoU 0.2 로 새 트랙이 되므로 한 프레임 튐은 150 px.
    void testFar2DMore() {
        std::printf("[25+] far 2D move: F2 continuation, 2D fallback, during the leave-wait, k range\n");
        // e: 3D 고정. 4 s 정지(STARTED) → n 프레임 150 px 튐 → 다시 제자리.
        //    한 프레임: 구간이 끝나지 않는다(N1). 두 프레임: far2d 로 끝나고 F2 가 잇는다.
        auto jump = [](int n, graph::SpatioTemporalGraph::SettleStats* st) {
            auto p = baseParams();
            p.loiter_dwell_sec = 3.0f;
            p.settle_sec = 1.0f;
            p.move_2d_far_k = 2.0f;
            graph::SpatioTemporalGraph g(kW, kH, p);
            static std::vector<Event> all;
            all.clear();
            for (int i = 0; i < 100; ++i) {
                const int x = 300 + ((i >= 40 && i < 40 + n) ? 150 : 0);   // 150 px: 2R 128 초과, IoU 0.33 으로 같은 트랙
                std::vector<inference::Detection> d{detP(x, 200, 300, 400, 0.02f, -0.05f, 0.40f)};
                for (auto& e : g.update(d, (i + 1) * kStep)) all.push_back(std::move(e));
            }
            *st = g.settleStats();
            return countFrag(all);
        };
        {
            graph::SpatioTemporalGraph::SettleStats st1{}, st2{};
            const auto c1 = jump(1, &st1);
            const auto c2 = jump(2, &st2);
            CHECK(st1.far_2d_leaves == 0 && st1.far_2d_single == 1 && st1.merged == 0 && c1.started == 1 && c1.ended == 0,
                  "25e one-frame 150 px jump on a settled person does not end the segment: leaves=%lld single=%lld merged=%lld "
                  "started=%d ended=%d (want 0/1/0/1/0)", st1.far_2d_leaves, st1.far_2d_single, st1.merged, c1.started, c1.ended);
            CHECK(st2.far_2d_leaves == 1 && st2.merged == 1 && c2.started == 1 && c2.ended == 0,
                  "25e two consecutive far frames end it: leaves=%lld merged=%lld started=%d ended=%d (want 1/1/1/0, F2 joins)",
                  st2.far_2d_leaves, st2.merged, c2.started, c2.ended);
        }
        // f: 2D 폴백(3D 없음). 1.5 s 정지 → off px 를 n 프레임 → 제자리. 첫 STARTED 판정 시각과 즉시 떠남 수.
        auto fallback = [](int off, int n, double* first_started, long long* leaves, long long* far_moves) {
            auto p = baseParams();
            p.loiter_dwell_sec = 3.0f;
            p.settle_sec = 1.0f;
            p.move_2d_far_k = 2.0f;
            graph::SpatioTemporalGraph g(kW, kH, p);
            *first_started = -1.0;
            for (int i = 0; i < 100; ++i) {
                const int x = 300 + ((i >= 15 && i < 15 + n) ? off : 0);
                std::vector<inference::Detection> d{det(x, 200, 300, 400)};
                for (auto& e : g.update(d, (i + 1) * kStep)) {
                    if (*first_started < 0 && e.type == EventType::Loitering &&
                        std::get<graph::LoiteringData>(e.payload).phase == graph::LoiterPhase::Started)
                        *first_started = e.judged_ns / 1e9;
                }
            }
            *leaves = g.settleStats().far_2d_leaves;
            *far_moves = g.settleStats().far_2d_moves;
        };
        {
            double fs_near = 0, fs_far = 0, fs_one = 0;
            long long lv_near = 0, lv_far = 0, lv_one = 0, fm_near = 0, fm_far = 0, fm_one = 0;
            fallback(100, 4, &fs_near, &lv_near, &fm_near);   // R 64 < 100 < 2R 128, 0.4 s < 떠남 대기 1 s
            fallback(150, 1, &fs_one, &lv_one, &fm_one);      // 먼 한 프레임: 2D 판정으로는 밖 → 떠남 대기가 흡수
            fallback(150, 2, &fs_far, &lv_far, &fm_far);      // 먼 두 프레임: 바로 끝
            CHECK(lv_one == 0 && fs_one > 0 && fs_one < 3.5,
                  "25f 2D fallback, one frame at 150 px: leave-wait absorbs it: leaves=%lld, STARTED judged %.1f s (want 0, < 3.5)",
                  lv_one, fs_one);
            CHECK(lv_near == 0 && fs_near > 0 && fs_near < 3.5,
                  "25f 2D fallback, 100 px for 0.4 s: leave-wait absorbs it: leaves=%lld, STARTED judged %.1f s (want 0, < 3.5)",
                  lv_near, fs_near);
            // far_2d_moves 는 "3D 로는 안인데 2D 로 멀리"만 센다 → 2D 폴백에서는 0 (이미 이동으로 판정됨)
            CHECK(lv_far == 1 && fs_far > 4.5 && fm_far == 0,
                  "25f 2D fallback, two frames at 150 px: leaves=%lld, STARTED judged %.1f s, far_2d_moves=%lld (want 1, > 4.5, 0)",
                  lv_far, fs_far, fm_far);
        }
        // g: 2D 폴백, F2 끔(Ended 가 판정 프레임에 바로 나옴). 4 s 정지(STARTED) → 4.0 s 부터 100 px 밖(떠남 대기 시작)
        //    → 4.3 s 부터 200 px. 켬: 200 px 두 번째 프레임에 Ended(먼 조건 연속 2 프레임). 끔: 밖 1 s 뒤(5.0 s).
        auto during = [](float k, double* ended_at, long long* leaves) {
            auto p = baseParams();
            p.loiter_dwell_sec = 3.0f;
            p.settle_sec = 1.0f;
            p.loiter_merge_sec = 0.0f;
            p.move_2d_far_k = k;
            graph::SpatioTemporalGraph g(kW, kH, p);
            *ended_at = -1.0;
            for (int i = 0; i < 80; ++i) {
                const int x = 300 + (i >= 43 ? 200 : i >= 40 ? 100 : 0);
                std::vector<inference::Detection> d{det(x, 200, 300, 400)};
                for (auto& e : g.update(d, (i + 1) * kStep)) {
                    if (*ended_at < 0 && e.type == EventType::Loitering &&
                        std::get<graph::LoiteringData>(e.payload).phase == graph::LoiterPhase::Ended)
                        *ended_at = (i + 1) * 0.1;
                }
            }
            *leaves = g.settleStats().far_2d_leaves;
        };
        {
            double on = 0, off = 0;
            long long lv_on = 0, lv_off = 0;
            during(2.0f, &on, &lv_on);
            during(0.0f, &off, &lv_off);
            CHECK(lv_on == 1 && on > 4.45 && on < 4.55,
                  "25g far 2D during the leave-wait ends on the second far frame: leaves=%lld, Ended emitted at %.1f s (want 1, 4.5)",
                  lv_on, on);
            CHECK(lv_off == 0 && off > 5.05 && off < 5.15,
                  "25g control (k 0): Ended after 1 s outside: leaves=%lld, emitted at %.1f s (want 0, 5.1)", lv_off, off);
        }
        // h: k 범위 — 0 과 1 사이는 1 로 쓴다(0 = 끔). 3D 고정, 정착 뒤 두 프레임 100 px(R 64 < 100 < 2R 128) 튐:
        //    k 0.5 → 1 로 올라가 64 px 기준 → 떠남 1. k 0 → 꺼짐. k 0.5 가 그대로 쓰였다면(32 px) 40 px 튐에도 떠나야 한다.
        auto kjump = [](float k, int off) {
            auto p = baseParams();
            p.loiter_dwell_sec = 3.0f;
            p.settle_sec = 1.0f;
            p.move_2d_far_k = k;
            graph::SpatioTemporalGraph g(kW, kH, p);
            for (int i = 0; i < 40; ++i) {
                const int x = 300 + ((i == 20 || i == 21) ? off : 0);
                std::vector<inference::Detection> d{detP(x, 200, 300, 400, 0.02f, -0.05f, 0.40f)};
                g.update(d, (i + 1) * kStep);
            }
            return g.settleStats().far_2d_leaves;
        };
        const auto prev = spdlog::get_level();
        spdlog::set_level(spdlog::level::err);   // k 0.5 의 warn(의도된 것)을 시험 출력에서 가린다
        const long long h_half_100 = kjump(0.5f, 100), h_half_40 = kjump(0.5f, 40);
        spdlog::set_level(prev);
        CHECK(h_half_100 == 1 && h_half_40 == 0 && kjump(1.0f, 100) == 1 && kjump(0.0f, 100) == 0,
              "25h k 0.5 is used as 1: 100 px jump leaves=%lld (want 1), 40 px jump leaves=%lld (want 0); k 0 = off",
              h_half_100, h_half_40);
        // i: 정착 전 구간(3D 고정, 0.5 s 정지 뒤 한 프레임 150 px)은 먼 한 프레임에 바로 리셋 → 첫 STARTED 가 늦어진다
        //    (리셋 0.5 s + 돌아온 프레임에서 한 번 더 리셋). 정착 구간과 달리 2 프레임을 기다리지 않는다.
        {
            auto p = baseParams();
            p.loiter_dwell_sec = 3.0f;
            p.settle_sec = 1.0f;
            p.move_2d_far_k = 2.0f;
            graph::SpatioTemporalGraph g(kW, kH, p);
            double first = -1.0;
            for (int i = 0; i < 60; ++i) {
                const int x = 300 + (i == 5 ? 150 : 0);
                std::vector<inference::Detection> d{detP(x, 200, 300, 400, 0.02f, -0.05f, 0.40f)};
                for (auto& e : g.update(d, (i + 1) * kStep))
                    if (first < 0 && e.type == EventType::Loitering) first = e.judged_ns / 1e9;
            }
            const auto st = g.settleStats();
            CHECK(st.far_2d_moves >= 1 && st.far_2d_single == 0 && st.far_2d_leaves == 0 && first > 3.55,
                  "25i before settling one far frame resets at once: far_2d_moves=%lld single=%lld, STARTED judged %.1f s "
                  "(want >= 1 / 0, > 3.55 = restarted)", st.far_2d_moves, st.far_2d_single, first);
        }
    }

    void testFragmentation() {
        std::printf("[12] fragmentation: F1 (2D movement required) / F2 (episode merge)\n");
        // 12a: 정지 + z ±0.15 → episode 1 (관측 단절 Ended 1), Transit 0. 대조군(F1·F2 끔)은 쪼개진다.
        {
            graph::SpatioTemporalGraph::SettleStats st;
            const auto on = countFrag(runZDrift(true, 10.0f, &st));
            CHECK(on.started == 1 && on.ended == 1 && on.ended_cut == 1 && on.transits == 0,
                  "12a F1+F2: started=%d ended=%d cut=%d transits=%d (want 1/1/1/0)", on.started, on.ended,
                  on.ended_cut, on.transits);
            CHECK(st.z_only_moves > 0, "12a: z-only moves counted (%lld)", st.z_only_moves);
            const auto off = countFrag(runZDrift(false, 0.0f));
            CHECK(off.started > 1 && off.transits > 0,
                  "12a control (F1/F2 off) fragments: started=%d transits=%d", off.started, off.transits);
            const auto f1only = countFrag(runZDrift(true, 0.0f));
            CHECK(f1only.started == 1 && f1only.transits == 0, "12a F1 alone: started=%d transits=%d",
                  f1only.started, f1only.transits);
            std::printf("  z drift 60 s: F1+F2 started=%d transits=%d | F1 only started=%d | off started=%d "
                        "transits=%d\n", on.started, on.transits, f1only.started, off.started, off.transits);
        }
        // 박스는 20 px/프레임씩만 움직인다 — 한 번에 뛰면 tracker(IoU) 가 새 트랙을 만든다(그건 트랙 교체 시나리오).
        // 박스 폭 100, 2D 반경 64 px: x=100 기준이면 x=160 까지 반경 안, 180 부터 밖.
        auto walk = [](int i, int start, int from, int to) {
            if (i < start) return from;
            const int step = to > from ? 20 : -20;
            const int x = from + step * (i - start + 1);
            return step > 0 ? std::min(x, to) : std::max(x, to);
        };
        auto p2d = [] {
            auto p = baseParams();
            p.loiter_dwell_sec = 1.0f;   // 10 프레임
            p.settle_sec = 0.2f;
            return p;                    // leave 1 s, merge 10 s (기본), 2D 반경 64 px
        };
        // 12b: 잠깐 옆으로(100 px: 반경 64 밖, ×2 = 128 안) 갔다가 돌아옴 → 같은 episode, Started 1, Ended 1(총 체류)
        {
            graph::SpatioTemporalGraph g(kW, kH, p2d());
            std::vector<Event> all;
            int a = -1;
            for (int i = 0; i < 120; ++i) {
                // 3 s 부터 옆자리(x=200, 반경 밖·×2 안)로 → 6 s 부터 원래 자리로
                const int x = i < 60 ? walk(i, 30, 100, 200) : walk(i, 60, 200, 100);
                std::vector<inference::Detection> d{det(x, 100, 100, 250)};
                for (auto& e : g.update(d, (i + 1) * kStep)) all.push_back(std::move(e));
                a = d[0].track_id;
            }
            for (auto& e : g.endObservation()) all.push_back(std::move(e));
            const auto c = countFrag(all);
            CHECK(c.started == 1 && c.ended == 1 && c.transits == 0, "12b: started=%d ended=%d transits=%d",
                  c.started, c.ended, c.transits);
            if (c.started == 1 && c.ended == 1) {
                const auto& s = std::get<graph::LoiteringData>(c.started_evs[0]->payload);
                const auto& e = std::get<graph::LoiteringData>(c.ended_evs[0]->payload);
                CHECK(s.episode_seq == e.episode_seq && e.episode_start_ns == s.episode_start_ns,
                      "12b: same episode (seq %llu/%llu)", static_cast<unsigned long long>(s.episode_seq),
                      static_cast<unsigned long long>(e.episode_seq));
                CHECK(e.dwell_sec > 11.0f, "12b: Ended dwell covers the whole stay (%.1f s)", e.dwell_sec);
                CHECK(c.ended_evs[0]->track_id == a, "12b: same track");
            }
            CHECK(g.settleStats().merged == 2, "12b: merged twice (out and back), got %lld", g.settleStats().merged);
        }
        // 12c: 다른 자리(500 px)에 정착 → 보류 Ended 를 그때 내고(마지막 반경 내 프레임 시각), Transit, 새 episode
        {
            graph::SpatioTemporalGraph g(kW, kH, p2d());
            std::vector<std::pair<int, Event>> all;   // (나온 프레임, 이벤트)
            for (int i = 0; i < 80; ++i) {
                const int x = walk(i, 30, 100, 600);   // 프레임 32(x=160) 가 마지막 반경 내 관측
                std::vector<inference::Detection> d{det(x, 100, 100, 250)};
                for (auto& e : g.update(d, (i + 1) * kStep)) all.emplace_back(i, std::move(e));
            }
            int ended_at = -1, transit_at = -1, started2_at = -1, n_started = 0;
            const Event* ended = nullptr;
            for (const auto& [i, e] : all) {
                if (e.type == EventType::Transit && transit_at < 0) transit_at = i;
                if (e.type != EventType::Loitering) continue;
                const auto& l = std::get<graph::LoiteringData>(e.payload);
                if (l.phase == graph::LoiterPhase::Ended && !ended) { ended = &e; ended_at = i; }
                if (l.phase == graph::LoiterPhase::Started && ++n_started == 2) started2_at = i;
            }
            CHECK(ended && frameIndex(ended->timestamp_ns) == 32, "12c: Ended stamped at the last in-radius frame (%d)",
                  ended ? frameIndex(ended->timestamp_ns) : -1);
            CHECK(ended && ended->box.x == 160, "12c: Ended box = last in-radius box (x=%d)", ended ? ended->box.x : -1);
            CHECK(ended_at >= 0 && transit_at >= 0 && ended_at <= transit_at && started2_at > transit_at,
                  "12c: order Ended(%d) <= Transit(%d) < new Started(%d)", ended_at, transit_at, started2_at);
            // 떠남 확정(반경 밖 첫 프레임 33 + 1 s = 43) 뒤 다른 자리 정착(0.2 s)에서 나옴 — 보류 10 s 를 기다리지 않는다
            CHECK(ended_at >= 43 && ended_at < 55, "12c: Ended emitted at the re-settle elsewhere (frame %d)", ended_at);
            CHECK(g.settleStats().ended_elsewhere == 1, "12c: counted as ended elsewhere");
        }
        // 12d: 떠나서 계속 움직임(정착 못 함) → 떠남 확정 + 10 s 에 Ended (시각 = 마지막 반경 내 프레임)
        {
            auto p = p2d();
            p.settle_sec = 0.5f;   // 20 px/프레임 이동 중엔 정착하지 못하게 (5 프레임 = 100 px > 반경)
            graph::SpatioTemporalGraph g(kW, kH, p);
            int ended_at = -1;
            const Event* ended = nullptr;
            std::vector<Event> keep;
            for (int i = 0; i < 200; ++i) {
                // 원(중심 640,300 / 반지름 200)의 θ=0 에 서 있다가 3 s 부터 원을 따라 20 px/프레임(0.1 rad)으로 계속 돈다.
                // 왕복은 끝점에서 멈칫해 "다른 자리 정착"이 되므로 쓰지 않는다. 반경 밖 첫 프레임 = 33 (현 0.4 rad ≈ 80 px).
                const double th = i < 30 ? 0.0 : 0.1 * (i - 29);
                const int x = static_cast<int>(std::lround(640 + 200 * std::cos(th))) - 50;
                const int y = static_cast<int>(std::lround(300 + 200 * std::sin(th))) - 75;
                std::vector<inference::Detection> d{det(x, y, 100, 150)};
                for (auto& e : g.update(d, (i + 1) * kStep)) {
                    keep.push_back(std::move(e));
                    const Event& ev = keep.back();
                    if (ev.type == EventType::Loitering && ended_at < 0 &&
                        std::get<graph::LoiteringData>(ev.payload).phase == graph::LoiterPhase::Ended) {
                        ended_at = i;
                    }
                }
            }
            for (const auto& e : keep)
                if (e.type == EventType::Loitering &&
                    std::get<graph::LoiteringData>(e.payload).phase == graph::LoiterPhase::Ended) { ended = &e; break; }
            CHECK(ended && frameIndex(ended->timestamp_ns) == 32, "12d: Ended stamped at the last in-radius frame (%d)",
                  ended ? frameIndex(ended->timestamp_ns) : -1);
            // 떠남 확정 = 프레임 43 (반경 밖 첫 프레임 33 + 1 s), 보류 10 s → 프레임 143
            CHECK(ended_at >= 142 && ended_at <= 144, "12d: Ended after the 10 s merge window (frame %d, want 143)",
                  ended_at);
            CHECK(g.settleStats().ended_expired == 1, "12d: counted as expired (%lld)", g.settleStats().ended_expired);
        }
        // 12e: 보류 중 트랙 소멸 → 그때 Ended (기다리지 않음), endObservation 보류도 같음
        {
            graph::SpatioTemporalGraph g(kW, kH, p2d());
            std::vector<std::pair<int, Event>> all;
            for (int i = 0; i < 70; ++i) {
                std::vector<inference::Detection> d;
                if (i < 30) d.push_back(det(100, 100, 100, 250));
                else if (i < 45) d.push_back(det(walk(i, 30, 100, 1000), 100, 100, 250));   // 떠나 이동 (경계 전)
                // 45 부터 안 보임 → max_missed 3 뒤 소멸
                for (auto& e : g.update(d, (i + 1) * kStep)) all.emplace_back(i, std::move(e));
            }
            int ended_at = -1, n_ended = 0;
            for (const auto& [i, e] : all)
                if (e.type == EventType::Loitering &&
                    std::get<graph::LoiteringData>(e.payload).phase == graph::LoiterPhase::Ended) {
                    ++n_ended;
                    if (ended_at < 0) ended_at = i;
                    CHECK(frameIndex(e.timestamp_ns) == 32, "12e: Ended at last in-radius frame (%d)",
                          frameIndex(e.timestamp_ns));
                }
            CHECK(n_ended == 1 && ended_at >= 45 && ended_at <= 50, "12e: one Ended at track loss (n=%d frame %d)",
                  n_ended, ended_at);
            CHECK(g.settleStats().ended_lost == 1, "12e: counted as lost");

            graph::SpatioTemporalGraph g2(kW, kH, p2d());
            for (int i = 0; i < 45; ++i) {
                std::vector<inference::Detection> d{det(walk(i, 30, 100, 1000), 100, 100, 250)};
                g2.update(d, (i + 1) * kStep);
            }
            const auto cut = g2.endObservation();
            const auto c = countFrag(cut);
            CHECK(c.ended == 1 && c.ended_cut == 0 && frameIndex(cut[0].timestamp_ns) == 32,
                  "12e: endObservation flushes the pending Ended as a leave (ended=%d cut=%d)", c.ended, c.ended_cut);
        }
        // 12f: F1 Transit — 3D 거리는 넘지만(0.4 ≥ 0.25) 2D 는 80 px(0.06W < 0.15W) → Transit 아님. 대조군(F1 끔)은 Transit.
        {
            auto run = [&](bool f1) {
                auto p = p2d();
                p.loiter_merge_sec = 0.0f;   // F2 끔: 이어 붙이기가 아니라 Transit 판정만 본다
                p.move_require_2d = f1;
                graph::SpatioTemporalGraph g(kW, kH, p);
                std::vector<Event> all;
                for (int i = 0; i < 80; ++i) {
                    const bool second = i >= 30;
                    std::vector<inference::Detection> d{
                        detP(walk(i, 30, 100, 180), 100, 100, 250, 0.0f, 0.0f, second ? 0.8f : 0.4f)};
                    for (auto& e : g.update(d, (i + 1) * kStep)) all.push_back(std::move(e));
                }
                return std::make_pair(countFrag(all), g.settleStats());
            };
            const auto [on, st_on] = run(true);
            const auto [off, st_off] = run(false);
            CHECK(on.transits == 0 && st_on.transit_2d_rejected >= 1,
                  "12f F1: z+small 2D move -> no Transit (transits=%d rejected=%lld)", on.transits,
                  st_on.transit_2d_rejected);
            CHECK(off.transits == 1, "12f control: Transit without F1 (transits=%d)", off.transits);
        }
    }

    // ================= 13: F1·F2 reviewer 후속 (보류 ENDED 의 값·경로, S2 최초 anchor, S3 ExitedFrame) =================
    int walkX(int i, int start, int from, int to) {   // 20 px/프레임 (tracker IoU 유지)
        if (i < start) return from;
        const int step = to > from ? 20 : -20;
        const int x = from + step * (i - start + 1);
        return step > 0 ? std::min(x, to) : std::max(x, to);
    }
    // 원(중심 640,300 / 반지름 200)을 20 px/프레임으로 계속 도는 박스 — 정착하지 못한다 (12d 와 같음)
    cv::Rect circleBox(int i, int start) {
        const double th = i < start ? 0.0 : 0.1 * (i - start + 1);
        return cv::Rect(static_cast<int>(std::lround(640 + 200 * std::cos(th))) - 50,
                        static_cast<int>(std::lround(300 + 200 * std::sin(th))) - 75, 100, 150);
    }
    const Event* firstLoiter(const std::vector<std::pair<int, Event>>& all, graph::LoiterPhase ph, int* at = nullptr,
                             int nth = 1) {
        for (const auto& [i, e] : all)
            if (e.type == EventType::Loitering && std::get<graph::LoiteringData>(e.payload).phase == ph && --nth == 0) {
                if (at) *at = i;
                return &e;
            }
        return nullptr;
    }

    void testFragmentationReview() {
        std::printf("[13] F1/F2 review follow-ups (held ENDED values and paths, first anchor, ExitedFrame)\n");
        auto p2d = [] {
            auto p = baseParams();
            p.loiter_dwell_sec = 1.0f;
            p.settle_sec = 0.2f;
            return p;
        };
        const cv::Mat frame(kH, kW, CV_8UC3, cv::Scalar(0, 0, 0));
        // 13a: 보류 ENDED 의 정체성·장면 = 마지막 반경 내 관측. 그 뒤(보류 중) Re-ID 가 해석돼도 ENDED 는 빈 값,
        //      마지막 반경 내 프레임에만 있던 동반자 C 가 present 에 실린다.
        {
            auto p = p2d();
            p.settle_sec = 0.5f;          // 원을 도는 동안 정착 못 함 → 시간 초과로 닫힘
            p.reid.min_hits = 40;         // A 는 프레임 39(보류 직전·마지막 반경 내 32 뒤)에 해석된다
            FakeExtractor ex;
            FakeGallery gal;
            graph::SpatioTemporalGraph g(kW, kH, p, &ex, &gal);
            std::vector<std::pair<int, Event>> all;
            int a = -1, c = -1;
            for (int i = 0; i < 160; ++i) {
                std::vector<inference::Detection> d;
                const cv::Rect r = circleBox(i, 30);
                d.push_back(det(r.x, r.y, r.width, r.height));
                if (i <= 32) d.push_back(det(50, 550, 100, 150));   // C: 마지막 반경 내 프레임(32)까지만
                for (auto& e : g.update(d, (i + 1) * kStep, frame)) all.emplace_back(i, std::move(e));
                a = d[0].track_id;
                if (i <= 32) c = d[1].track_id;
            }
            int at = -1;
            const Event* en = nullptr;   // A 의 ENDED (C 도 서 있어서 자기 episode 가 있다 — C 소멸 때 그 ENDED)
            for (const auto& [i, e] : all)
                if (e.type == EventType::Loitering && e.track_id == a && !en &&
                    std::get<graph::LoiteringData>(e.payload).phase == graph::LoiterPhase::Ended) {
                    en = &e;
                    at = i;
                }
            bool a_resolved = false;
            for (const auto& [i, e] : all)
                if (e.type == EventType::UnknownDetected && e.track_id == a && i > 32) a_resolved = true;
            CHECK(en && at >= 142 && at <= 144 && frameIndex(en->timestamp_ns) == 32, "13a: expired ENDED (frame %d)", at);
            CHECK(a_resolved, "13a: A resolved by Re-ID during the hold");
            if (en) {
                CHECK(en->profile_id.empty(), "13a: ENDED keeps the last in-radius identity (empty), got '%s'",
                      en->profile_id.c_str());
                CHECK(ids(en->present) == std::vector<int>{c}, "13a: present = last in-radius scene %s (want [%d])",
                      str(ids(en->present)).c_str(), c);
            }
        }
        // 13b: 보류 중 가려짐(검출 없음, 트랙은 missed 로 유지) → 관측이 없어도 시간 초과에 ENDED
        {
            auto p = p2d();
            p.settle_sec = 0.5f;
            p.tracker.max_missed_sec = 50.0f;
            graph::SpatioTemporalGraph g(kW, kH, p);
            std::vector<std::pair<int, Event>> all;
            for (int i = 0; i < 160; ++i) {
                std::vector<inference::Detection> d;
                if (i <= 44) {
                    const cv::Rect r = circleBox(i, 30);
                    d.push_back(det(r.x, r.y, r.width, r.height));
                }
                for (auto& e : g.update(d, (i + 1) * kStep)) all.emplace_back(i, std::move(e));
            }
            int at = -1;
            const Event* en = firstLoiter(all, graph::LoiterPhase::Ended, &at);
            CHECK(en && at >= 142 && at <= 144 && g.settleStats().ended_expired == 1 && g.settleStats().ended_lost == 0,
                  "13b: occluded track's held ENDED expires on time (frame %d, expired=%lld lost=%lld)", at,
                  g.settleStats().ended_expired, g.settleStats().ended_lost);
        }
        // 13c: 같은 프레임에 Fall 과 보류 ENDED(다른 자리 정착) → 둘 다 나가고 ENDED 가 먼저 (Transit 은 Fall 에 밀림)
        {
            auto run = [&](int fall_at, std::vector<std::pair<int, Event>>& all) {
                auto p = p2d();
                p.loiter_radius_ratio = 0.10f;   // 128 px: 넘어지는 박스 중심 이동(65 px)이 반경 안
                p.settle_sec = 1.0f;             // 이동 중(7 프레임 구간)엔 정착 못 함
                p.loiter_dwell_sec = 2.0f;
                graph::SpatioTemporalGraph g(kW, kH, p);
                for (int i = 0; i < 110; ++i) {
                    std::vector<inference::Detection> d;
                    if (fall_at >= 0 && i >= fall_at) d.push_back(det(550, 230, 200, 120));   // 넘어짐 (IoU 0.32)
                    // 넘어지기 한 프레임 전은 숙임(140x200, h/w 1.43, 중심은 그대로 → 정착 판정에 영향 없음, 넘어진 박스와 IoU
                    // 0.34): 직립(프레임 f−2) → 넘어짐이 0.2 s 가 되어 전이 최소 시간(기본 0.15 s, [34])을 넘긴다. 한 프레임
                    // (0.1 s)에 뒤집히면 Fall 이 아니다.
                    else if (fall_at >= 0 && i == fall_at - 1) d.push_back(det(walkX(i, 40, 100, 600) - 20, 125, 140, 200));
                    else d.push_back(det(walkX(i, 40, 100, 600), 100, 100, 250));
                    for (auto& e : g.update(d, (i + 1) * kStep)) all.emplace_back(i, std::move(e));
                }
            };
            std::vector<std::pair<int, Event>> dry;
            run(-1, dry);
            int f = -1;
            firstLoiter(dry, graph::LoiterPhase::Ended, &f);
            std::vector<std::pair<int, Event>> all;
            if (f >= 64) run(f, all);
            int fall_at = -1, end_at = -1, fall_pos = -1, end_pos = -1, tr_at_f = 0;
            for (std::size_t k = 0; k < all.size(); ++k) {
                const auto& [i, e] = all[k];
                if (e.type == EventType::Fall && fall_at < 0) { fall_at = i; fall_pos = static_cast<int>(k); }
                if (e.type == EventType::Loitering && end_at < 0 &&
                    std::get<graph::LoiteringData>(e.payload).phase == graph::LoiterPhase::Ended) {
                    end_at = i;
                    end_pos = static_cast<int>(k);
                }
                if (e.type == EventType::Transit && i == f) ++tr_at_f;
            }
            CHECK(f >= 64 && fall_at == f && end_at == f && end_pos < fall_pos && tr_at_f == 0,
                  "13c: same frame %d: ENDED(%d, #%d) before Fall(%d, #%d), Transit suppressed (%d)", f, end_at, end_pos,
                  fall_at, fall_pos, tr_at_f);
        }
        // 13d: settle_sec ≥ loiter_dwell_sec — Started 시점이 정착보다 먼저 와도 보류부터 정리해 이어 붙인다
        {
            auto p = p2d();
            p.settle_sec = 1.5f;
            p.loiter_dwell_sec = 1.0f;
            spdlog::set_level(spdlog::level::err);   // 의도된 설정 경고 숨김
            graph::SpatioTemporalGraph g(kW, kH, p);
            spdlog::set_level(spdlog::level::warn);
            std::vector<Event> all;
            for (int i = 0; i < 120; ++i) {
                const int x = i < 60 ? walkX(i, 30, 100, 200) : walkX(i, 60, 200, 100);
                std::vector<inference::Detection> d{det(x, 100, 100, 250)};
                for (auto& e : g.update(d, (i + 1) * kStep)) all.push_back(std::move(e));
            }
            const auto c = countFrag(all);
            CHECK(c.started == 1 && g.settleStats().merged == 2,
                  "13d: settle >= dwell still merges (started=%d merged=%lld)", c.started, g.settleStats().merged);
        }
        // 13e: 떠나는 동안 YOLO 가 dog → cat 으로 흔들림 → 보류 ENDED 의 클래스는 체류 중 클래스(dog)
        {
            graph::SpatioTemporalGraph g(kW, kH, p2d());
            std::vector<std::pair<int, Event>> all;
            for (int i = 0; i < 60; ++i) {
                std::vector<inference::Detection> d;
                if (i < 45) d.push_back(det(walkX(i, 30, 100, 1000), 100, 100, 250, i >= 33 ? 15 : kDog));
                for (auto& e : g.update(d, (i + 1) * kStep)) all.emplace_back(i, std::move(e));
            }
            const Event* en = firstLoiter(all, graph::LoiterPhase::Ended);
            CHECK(en && en->class_id == kDog, "13e: held ENDED class = class while staying (%d, want %d)",
                  en ? en->class_id : -1, kDog);
        }
        // 13f: 보류가 시간 초과로 닫힌 뒤 같은 자리에 다시 정착 → 새 episode (이어 붙이지 않음)
        {
            auto p = p2d();
            p.settle_sec = 0.5f;
            graph::SpatioTemporalGraph g(kW, kH, p);
            std::vector<std::pair<int, Event>> all;
            for (int i = 0; i < 200; ++i) {
                // 원을 두 바퀴(θ≈4π, 프레임 155) 돈 뒤 출발점(θ=0)에 멈춘다
                const cv::Rect r = i < 156 ? circleBox(i, 30) : circleBox(0, 30);
                std::vector<inference::Detection> d{det(r.x, r.y, r.width, r.height)};
                for (auto& e : g.update(d, (i + 1) * kStep)) all.emplace_back(i, std::move(e));
            }
            const Event* s1 = firstLoiter(all, graph::LoiterPhase::Started, nullptr, 1);
            const Event* s2 = firstLoiter(all, graph::LoiterPhase::Started, nullptr, 2);
            CHECK(s1 && s2 && std::get<graph::LoiteringData>(s1->payload).episode_seq !=
                                  std::get<graph::LoiteringData>(s2->payload).episode_seq &&
                      g.settleStats().ended_expired == 1 && g.settleStats().merged == 0,
                  "13f: after expiry the same spot starts a new episode (expired=%lld merged=%lld)",
                  g.settleStats().ended_expired, g.settleStats().merged);
        }
        // 13g (S2): 조금씩 옮겨 가는 연쇄 — 1차(최초 자리에서 100 px)는 이어 붙이고, 2차(최초 자리에서 200 px,
        //            직전 자리에서는 100 px)는 다른 자리 → ENDED + 새 Started. 직전 자리 기준이면 또 이어 붙었다.
        {
            graph::SpatioTemporalGraph g(kW, kH, p2d());
            std::vector<Event> all;
            for (int i = 0; i < 140; ++i) {
                const int x = i < 80 ? walkX(i, 30, 100, 200) : walkX(i, 80, 200, 300);
                std::vector<inference::Detection> d{det(x, 100, 100, 250)};
                for (auto& e : g.update(d, (i + 1) * kStep)) all.push_back(std::move(e));
            }
            const auto c = countFrag(all);
            const auto& st = g.settleStats();
            CHECK(st.merged == 1 && st.ended_elsewhere == 1 && c.started == 2,
                  "13g: chain stops at 2x radius from the first anchor (merged=%lld elsewhere=%lld started=%d)",
                  st.merged, st.ended_elsewhere, c.started);
        }
        // 13h (S3): 3D 모드에서 정착 자리 가까운 경계로 나감 — 2D 거리 0.117W < 0.15W 여도 ExitedFrame Transit
        {
            graph::SpatioTemporalGraph g(kW, kH, p2d());   // F1 켬(기본)
            int exited = 0;
            for (int i = 0; i < 50; ++i) {
                std::vector<inference::Detection> d;
                if (i <= 37) {
                    const int x = walkX(i, 30, 150, 0);
                    d.push_back(detP(x, 100, 100, 250, -0.3f * (150 - x) / 150.0f, 0.0f, 0.4f));
                }
                for (auto& e : g.update(d, (i + 1) * kStep))
                    if (e.type == EventType::Transit &&
                        std::get<graph::TransitData>(e.payload).end == graph::TransitEnd::ExitedFrame) ++exited;
            }
            CHECK(exited == 1, "13h: ExitedFrame exempt from the 2D distance rule (exited=%d)", exited);
        }
    }

    // ================= 14: 가구 기준 위치 (EventDTO.places) =================
    // 가짜 깊이 질의: 주체 inverse depth 는 1, 가구는 박스 x 에 따라 정한 값 → 깊이비 zr = z주체/z가구 = 가구값.
    struct FakeDepth : graph::IDepthQuery {
        std::function<float(const cv::Rect&)> furn = [](const cv::Rect&) { return 1.2f; };
        std::optional<float> boxInvDepth(const cv::Rect&) const override { return 1.0f; }
        std::optional<float> regionInvDepth(const cv::Rect& inc, const cv::Rect&) const override { return furn(inc); }
    };
    constexpr int kChair = 56, kBed = 59, kTv = 62;

    std::string placesStr(const std::vector<graph::PlaceObject>& v) {
        std::string s;
        for (const auto& p : v)
            s += (s.empty() ? "" : ",") + std::to_string(p.class_id) +
                 (p.relation == graph::PlaceRelation::On ? ":ON" : ":FRONT");
        return s.empty() ? "-" : s;
    }
    const Event* firstOf(const std::vector<Event>& evs, EventType t, int phase = -1) {
        for (const auto& e : evs) {
            if (e.type != t) continue;
            if (phase >= 0 && static_cast<int>(std::get<graph::LoiteringData>(e.payload).phase) != phase) continue;
            return &e;
        }
        return nullptr;
    }

    void testPlaces() {
        std::printf("[14] furniture-relative place (EventDTO.places)\n");
        auto pp = [] {
            auto p = baseParams();
            p.loiter_dwell_sec = 1.0f;
            p.settle_sec = 0.2f;
            return p;
        };
        const cv::Rect couch(100, 300, 600, 300);   // 아래끝 y=600
        // 사람이 couch 옆에서 등장(프레임 20, couch 지속 1.5 s 뒤) → 그 자리에 머묾 → endObservation
        auto runStay = [&](const cv::Rect& person, FakeDepth* depth, bool with_bed = false, int couch_every = 1) {
            graph::SpatioTemporalGraph g(kW, kH, pp());
            std::vector<Event> all;
            for (int i = 0; i < 70; ++i) {
                std::vector<inference::Detection> d;
                if (i % couch_every == 0) d.push_back(det(couch.x, couch.y, couch.width, couch.height, kCouch));
                if (with_bed) d.push_back(det(couch.x + 5, couch.y + 5, couch.width - 10, couch.height - 10, kBed));
                if (i >= 20) d.push_back(det(person.x, person.y, person.width, person.height));
                for (auto& e : g.update(d, (i + 1) * kStep, cv::Mat(), depth)) all.push_back(std::move(e));
            }
            for (auto& e : g.endObservation()) all.push_back(std::move(e));
            return all;
        };
        // 14a: 소파에 앉음 (발끝이 소파 안쪽, 겹침 0.57, 깊이비 1.2) → STARTED·ENDED 모두 couch ON
        {
            FakeDepth dq;
            const auto all = runStay(cv::Rect(300, 150, 150, 350), &dq);
            const Event* st = firstOf(all, EventType::Loitering, 0);
            const Event* en = firstOf(all, EventType::Loitering, 1);
            CHECK(st && placesStr(st->places) == "57:ON", "14a: STARTED places=%s", st ? placesStr(st->places).c_str() : "?");
            CHECK(en && placesStr(en->places) == "57:ON", "14a: ENDED (stay majority) places=%s",
                  en ? placesStr(en->places).c_str() : "?");
            CHECK(st && graph::describe(*st).find(" on couch") != std::string::npos, "14a: describe has ' on couch'");
        }
        // 14b: 소파 앞에 섬 (발끝이 소파 아래끝보다 아래, 주체가 확실히 가까움 zr 0.5) → couch FRONT. 깊이 없으면 보류(없음)
        {
            FakeDepth dq;
            dq.furn = [](const cv::Rect&) { return 0.5f; };
            const auto all = runStay(cv::Rect(300, 250, 150, 400), &dq);
            const Event* st = firstOf(all, EventType::Loitering, 0);
            CHECK(st && placesStr(st->places) == "57:FRONT", "14b: standing in front -> %s",
                  st ? placesStr(st->places).c_str() : "?");
            const auto nodepth = runStay(cv::Rect(300, 250, 150, 400), nullptr);
            const Event* st2 = firstOf(nodepth, EventType::Loitering, 0);
            CHECK(st2 && st2->places.empty(), "14b: no depth -> IN_FRONT withheld (%s)",
                  st2 ? placesStr(st2->places).c_str() : "?");
        }
        // 14c: 소파 뒤 (주체가 훨씬 멂, zr 3.0) → 관계 없음 (ON 처럼 보이는 2D 배치여도)
        {
            FakeDepth dq;
            dq.furn = [](const cv::Rect&) { return 3.0f; };
            const auto all = runStay(cv::Rect(300, 150, 150, 350), &dq);
            const Event* st = firstOf(all, EventType::Loitering, 0);
            CHECK(st && st->places.empty(), "14c: behind -> none (%s)", st ? placesStr(st->places).c_str() : "?");
        }
        // 14d: 가구 깜빡임(2 프레임에 1번 = 관측률 0.5 < 0.6) → 캐시가 인정 안 함 → 관계 없음
        {
            FakeDepth dq;
            const auto all = runStay(cv::Rect(300, 150, 150, 350), &dq, false, 2);
            const Event* st = firstOf(all, EventType::Loitering, 0);
            CHECK(st && st->places.empty(), "14d: flickering furniture ignored (%s)", st ? placesStr(st->places).c_str() : "?");
        }
        // 14e: 같은 소파가 couch·bed 로 같이 검출 → 한 항목(이벤트 places 1개)
        {
            FakeDepth dq;
            const auto all = runStay(cv::Rect(300, 150, 150, 350), &dq, true);
            const Event* st = firstOf(all, EventType::Loitering, 0);
            CHECK(st && st->places.size() == 1 && st->places[0].relation == graph::PlaceRelation::On &&
                      (st->places[0].class_id == kCouch || st->places[0].class_id == kBed),
                  "14e: couch+bed double label -> one place (%s)", st ? placesStr(st->places).c_str() : "?");
        }
        // 14f: TV — 화면 속 사람(tv 안에 다 들어감, 작음) → 없음 / TV 에는 ON 금지
        {
            FakeDepth dq;
            dq.furn = [](const cv::Rect&) { return 1.0f; };
            graph::SpatioTemporalGraph g(kW, kH, pp());
            std::vector<Event> all;
            for (int i = 0; i < 60; ++i) {
                std::vector<inference::Detection> d{det(500, 100, 400, 250, kTv)};
                if (i >= 20) d.push_back(det(600, 150, 80, 150));   // 화면 속 사람
                for (auto& e : g.update(d, (i + 1) * kStep, cv::Mat(), &dq)) all.push_back(std::move(e));
            }
            const Event* st = firstOf(all, EventType::Loitering, 0);
            CHECK(st && st->places.empty(), "14f: person on the TV screen -> none (%s)",
                  st ? placesStr(st->places).c_str() : "?");
            // TV 와 크게 겹치고 발끝이 TV 안쪽이어도(앉은 사람이 TV 를 가림) ON 은 없음, 깊이가 비슷하면 FRONT 도 아님
            graph::SpatioTemporalGraph g2(kW, kH, pp());
            std::vector<Event> all2;
            for (int i = 0; i < 60; ++i) {
                std::vector<inference::Detection> d{det(500, 100, 400, 250, kTv)};
                if (i >= 20) d.push_back(det(550, 120, 300, 200));
                for (auto& e : g2.update(d, (i + 1) * kStep, cv::Mat(), &dq)) all2.push_back(std::move(e));
            }
            const Event* st2 = firstOf(all2, EventType::Loitering, 0);
            CHECK(st2 && st2->places.empty(), "14f: never ON a TV (%s)", st2 ? placesStr(st2->places).c_str() : "?");
        }
        // 14g: Fall — 넘어지기 직전 1 s 의 위치 (소파 위에 서 있다가 → 넘어짐): Fall.places = couch ON
        {
            FakeDepth dq;
            const cv::Rect tall_couch(100, 200, 600, 400);   // 아래끝 y=600
            graph::SpatioTemporalGraph g(kW, kH, pp());
            std::vector<Event> all;
            for (int i = 0; i < 40; ++i) {
                std::vector<inference::Detection> d{det(tall_couch.x, tall_couch.y, tall_couch.width, tall_couch.height, kCouch)};
                if (i >= 18 && i < 30) d.push_back(det(300, 150, 100, 250));        // 서 있음 (발끝 y=400 → 소파 안쪽)
                else if (i == 30) d.push_back(det(280, 250, 150, 180));             // 기우는 중
                else if (i > 30) d.push_back(det(250, 330, 250, 100));              // 넘어짐
                for (auto& e : g.update(d, (i + 1) * kStep, cv::Mat(), &dq)) all.push_back(std::move(e));
            }
            const Event* fall = firstOf(all, EventType::Fall);
            CHECK(fall && placesStr(fall->places) == "57:ON", "14g: Fall carries the place just before falling (%s)",
                  fall ? placesStr(fall->places).c_str() : "no fall");
        }
        // 14h: Transit Settled — 왼쪽에서 걸어와 TV 앞에 멈춤 → 도착 정착점 = tv FRONT. ExitedFrame 은 비움
        {
            FakeDepth dq;
            dq.furn = [](const cv::Rect&) { return 0.5f; };
            auto p = pp();
            p.settle_sec = 0.5f;   // 20 px/프레임 걷는 중엔 정착 못 함 → 첫 Transit = TV 앞 도착
            graph::SpatioTemporalGraph g(kW, kH, p);
            std::vector<Event> all;
            for (int i = 0; i < 80; ++i) {
                std::vector<inference::Detection> d{det(850, 100, 300, 250, kTv)};
                int x = i < 25 ? 200 : std::min(900, 200 + 20 * (i - 24));
                if (i >= 20) d.push_back(det(x, 250, 100, 300));   // 발끝 y=550 > TV 아래끝 350
                for (auto& e : g.update(d, (i + 1) * kStep, cv::Mat(), &dq)) all.push_back(std::move(e));
            }
            const Event* tr = firstOf(all, EventType::Transit);
            CHECK(tr && std::get<graph::TransitData>(tr->payload).end == graph::TransitEnd::Settled &&
                      placesStr(tr->places) == "62:FRONT",
                  "14h: Transit Settled at the TV -> %s", tr ? placesStr(tr->places).c_str() : "no transit");
        }
        // 14i: 끄면(enabled=false) 아무것도 안 실림
        {
            FakeDepth dq;
            auto p = pp();
            p.place.enabled = false;
            graph::SpatioTemporalGraph g(kW, kH, p);
            std::vector<Event> all;
            for (int i = 0; i < 70; ++i) {
                std::vector<inference::Detection> d{det(couch.x, couch.y, couch.width, couch.height, kCouch)};
                if (i >= 20) d.push_back(det(300, 150, 150, 350));
                for (auto& e : g.update(d, (i + 1) * kStep, cv::Mat(), &dq)) all.push_back(std::move(e));
            }
            const Event* st = firstOf(all, EventType::Loitering, 0);
            CHECK(st && st->places.empty(), "14i: disabled -> no places");
        }
#ifdef USE_GRPC
        // 14j: EventDTO.places round-trip
        {
            Event ev = Event::loitering(7, 0, cv::Rect(1, 2, 3, 4), 5 * kStep, graph::LoiteringData{});
            ev.places = {graph::PlaceObject{kCouch, cv::Rect(10, 20, 30, 40), graph::PlaceRelation::On},
                         graph::PlaceObject{kTv, cv::Rect(50, 60, 70, 80), graph::PlaceRelation::InFront}};
            transmit::EventStamp st{"cam-1-1-1", 1700000000000LL};
            edge::event::v1::EventDTO dto;
            CHECK(dto.ParseFromString(transmit::encode(ev, "cam-1", st)) && dto.places_size() == 2 &&
                      dto.places(0).class_id() == kCouch && dto.places(0).relation() == edge::event::v1::PLACE_RELATION_ON &&
                      dto.places(0).box().width() == 30 && dto.places(1).class_id() == kTv &&
                      dto.places(1).relation() == edge::event::v1::PLACE_RELATION_IN_FRONT,
                  "14j: places round-trip");
        }
#endif
        (void)kChair;
    }

    // ================= 15: 가구 기준 위치 reviewer 후속 =================
    void testPlacesReview() {
        std::printf("[15] place review follow-ups (occlusion, re-detection, fall window, under, depth gaps, F2)\n");
        auto pp = [] {
            auto p = baseParams();
            p.loiter_dwell_sec = 1.0f;
            p.settle_sec = 0.2f;
            return p;
        };
        const cv::Rect couch(100, 300, 600, 300);
        const cv::Rect sit(300, 150, 150, 350);   // 소파 위 (14a 와 같은 배치)
        // 15a (S1): 앉은 뒤 소파 검출이 끊김(사람이 가림) — 50 s 동안 안 보여도 STARTED·ENDED 모두 ON
        {
            FakeDepth dq;
            graph::SpatioTemporalGraph g(kW, kH, pp());
            std::vector<Event> all;
            for (int i = 0; i < 520; ++i) {
                std::vector<inference::Detection> d;
                if (i < 25) d.push_back(det(couch.x, couch.y, couch.width, couch.height, kCouch));   // 2.5 s 뒤 가려짐
                if (i >= 20) d.push_back(det(sit.x, sit.y, sit.width, sit.height));
                for (auto& e : g.update(d, (i + 1) * kStep, cv::Mat(), &dq)) all.push_back(std::move(e));
            }
            for (auto& e : g.endObservation()) all.push_back(std::move(e));
            const Event* st = firstOf(all, EventType::Loitering, 0);
            const Event* en = firstOf(all, EventType::Loitering, 1);
            CHECK(st && en && placesStr(st->places) == "57:ON" && placesStr(en->places) == "57:ON",
                  "15a: occluded couch kept (STARTED %s, ENDED %s)", st ? placesStr(st->places).c_str() : "?",
                  en ? placesStr(en->places).c_str() : "?");
        }
        // 15b (S1): 소파가 끊겼다(트랙 소멸) 다시 검출(새 트랙) → 같은 key 로 이어 places 1개, 서 있는 동안도 유지
        {
            FakeDepth dq;
            graph::SpatioTemporalGraph g(kW, kH, pp());
            std::vector<Event> all;
            for (int i = 0; i < 120; ++i) {
                std::vector<inference::Detection> d;
                if (i < 25 || i >= 60) d.push_back(det(couch.x + (i >= 60 ? 6 : 0), couch.y, couch.width, couch.height, kCouch));
                if (i >= 20) d.push_back(det(sit.x, sit.y, sit.width, sit.height));
                for (auto& e : g.update(d, (i + 1) * kStep, cv::Mat(), &dq)) all.push_back(std::move(e));
            }
            for (auto& e : g.endObservation()) all.push_back(std::move(e));
            const Event* en = firstOf(all, EventType::Loitering, 1);
            CHECK(en && placesStr(en->places) == "57:ON", "15b: re-detected couch reuses its key (ENDED %s)",
                  en ? placesStr(en->places).c_str() : "?");
        }
        // 15c (S3): 0.6 s 에 걸쳐 넘어짐 — 넘어지는 동안은 소파와 관계 없음(뒤로 판정되게 깊이를 바꿈).
        //           창 끝이 판정 시각이면 ON 이 절반(0.5 < 0.6)이라 비지만, 마지막 직립 표본 기준이면 ON.
        {
            int frame = 0;
            FakeDepth dq;
            dq.furn = [&frame](const cv::Rect&) { return frame >= 30 ? 3.0f : 1.2f; };
            const cv::Rect tall_couch(100, 200, 600, 400);
            graph::SpatioTemporalGraph g(kW, kH, pp());
            std::vector<Event> all;
            for (int i = 0; i < 45; ++i) {
                frame = i;
                std::vector<inference::Detection> d{det(tall_couch.x, tall_couch.y, tall_couch.width, tall_couch.height, kCouch)};
                if (i >= 18 && i < 30) d.push_back(det(300, 150, 100, 250));        // 서 있음 (소파 위)
                else if (i >= 30 && i < 35) d.push_back(det(280, 250, 150, 150));   // 웅크림 (h/w 1.0)
                else if (i >= 35) d.push_back(det(260, 320, 230, 100));             // 넘어짐 (0.6 s 뒤)
                for (auto& e : g.update(d, (i + 1) * kStep, cv::Mat(), &dq)) all.push_back(std::move(e));
            }
            const Event* fall = firstOf(all, EventType::Fall);
            const float tr = fall ? std::get<graph::FallData>(fall->payload).transition_sec : -1.0f;
            CHECK(fall && tr > 0.5f && placesStr(fall->places) == "57:ON",
                  "15c: slow fall (%.1f s) keeps the place before the fall started (%s)", tr,
                  fall ? placesStr(fall->places).c_str() : "no fall");
        }
        // 15d (S4): 식탁 밑의 반려동물 → ON 아님 / 식탁 위 반려동물(몸이 식탁 박스 위로 나옴, 면적 겹침 0.44) → ON
        {
            FakeDepth dq;
            dq.furn = [](const cv::Rect&) { return 1.0f; };
            auto run = [&](const cv::Rect& pet) {
                graph::SpatioTemporalGraph g(kW, kH, pp());
                std::vector<Event> all;
                for (int i = 0; i < 60; ++i) {
                    std::vector<inference::Detection> d{det(300, 200, 400, 300, 60)};   // dining table, 아래끝 500
                    if (i >= 20) d.push_back(det(pet.x, pet.y, pet.width, pet.height, kDog));
                    for (auto& e : g.update(d, (i + 1) * kStep, cv::Mat(), &dq)) all.push_back(std::move(e));
                }
                const Event* st = firstOf(all, EventType::Loitering, 0);
                return st ? placesStr(st->places) : std::string("no event");
            };
            const std::string under = run(cv::Rect(400, 420, 120, 70));   // 아래끝 490 (식탁 아래쪽 절반)
            const std::string top = run(cv::Rect(420, 150, 100, 90));     // 아래끝 240 (식탁 위쪽)
            CHECK(under == "-", "15d: pet under the table is not ON (%s)", under.c_str());
            CHECK(top == "60:ON", "15d: pet on the table is ON (%s)", top.c_str());
        }
        // 15e: 깊이가 한 프레임 걸러 없음 → IN_FRONT 는 깊이 있던 프레임만으로 다수결(기권) → 유지
        {
            FakeDepth dq;
            dq.furn = [](const cv::Rect&) { return 0.5f; };
            graph::SpatioTemporalGraph g(kW, kH, pp());
            std::vector<Event> all;
            for (int i = 0; i < 70; ++i) {
                std::vector<inference::Detection> d{det(couch.x, couch.y, couch.width, couch.height, kCouch)};
                if (i >= 20) d.push_back(det(300, 250, 150, 400));   // 소파 앞에 섬
                for (auto& e : g.update(d, (i + 1) * kStep, cv::Mat(), i % 2 ? &dq : nullptr)) all.push_back(std::move(e));
            }
            const Event* st = firstOf(all, EventType::Loitering, 0);
            CHECK(st && placesStr(st->places) == "57:FRONT", "15e: depth on every other frame -> still IN_FRONT (%s)",
                  st ? placesStr(st->places).c_str() : "?");
        }
        // 15f: 후보 3개 — couch ON·chair FRONT 는 매 프레임, tv FRONT 는 3 프레임 중 2 번(67 %, 다수결은 통과).
        //      상한 2 → 많이 나온 couch·chair 가 남고 tv 는 key 가 더 작아도 밀린다(같은 횟수면 key 순).
        {
            int frame = 0;
            FakeDepth dq;
            dq.furn = [&frame](const cv::Rect& r) {
                if (r.y == 300) return 1.2f;                     // couch → ON
                if (r.y == 100) return frame % 3 ? 0.5f : 1.2f;   // tv → FRONT 2/3
                return 0.5f;                                      // chair → FRONT
            };
            graph::SpatioTemporalGraph g(kW, kH, pp());
            std::vector<Event> all;
            for (int i = 0; i < 70; ++i) {
                frame = i;
                std::vector<inference::Detection> d{det(couch.x, couch.y, couch.width, couch.height, kCouch),
                                                    det(250, 100, 200, 150, kTv), det(320, 290, 200, 150, kChair)};
                if (i >= 20) d.push_back(det(sit.x, sit.y, sit.width, sit.height));
                for (auto& e : g.update(d, (i + 1) * kStep, cv::Mat(), &dq)) all.push_back(std::move(e));
            }
            const Event* st = firstOf(all, EventType::Loitering, 0);
            CHECK(st && placesStr(st->places) == "57:ON,56:FRONT",
                  "15f: 3 candidates -> capped at 2, most frequent first (%s, want 57:ON,56:FRONT)",
                  st ? placesStr(st->places).c_str() : "?");
        }
        // 15g: F2 이어 붙인 episode 의 ENDED, 시간 초과 보류 ENDED 도 체류 구간 다수결 places
        {
            FakeDepth dq;
            auto run = [&](bool comeback) {
                auto p = pp();
                p.settle_sec = 0.5f;
                graph::SpatioTemporalGraph g(kW, kH, p);
                std::vector<Event> all;
                for (int i = 0; i < 220; ++i) {
                    std::vector<inference::Detection> d{det(couch.x, couch.y, couch.width, couch.height, kCouch)};
                    int x = 300;
                    if (i >= 40) {
                        if (comeback) x = i < 70 ? std::min(400, 300 + 20 * (i - 39)) : std::max(300, 400 - 20 * (i - 69));
                        else x = std::min(1100, 300 + 20 * (i - 39));   // 오른쪽 끝으로 떠나 계속 서 있음(정착 = 다른 자리)
                    }
                    if (i >= 20) d.push_back(det(x, sit.y, sit.width, sit.height));
                    for (auto& e : g.update(d, (i + 1) * kStep, cv::Mat(), &dq)) all.push_back(std::move(e));
                }
                for (auto& e : g.endObservation()) all.push_back(std::move(e));
                return all;
            };
            const auto merged = run(true);
            const Event* en = firstOf(merged, EventType::Loitering, 1);
            CHECK(en && placesStr(en->places) == "57:ON", "15g: merged episode ENDED places (%s)",
                  en ? placesStr(en->places).c_str() : "?");
            const auto left = run(false);
            const Event* en2 = firstOf(left, EventType::Loitering, 1);
            CHECK(en2 && placesStr(en2->places) == "57:ON", "15g: held ENDED (left the couch) keeps the stay's place (%s)",
                  en2 ? placesStr(en2->places).c_str() : "?");
        }
        // 15i (S-c·S-d): 사람이 의자에 발을 바닥에 대고 앉음 — 아래끝이 의자 아래끝과 같음(gap 0) → 착석 완충으로 ON.
        //      깊이가 없으면 완충은 기권하지만, 의자를 다 덮으므로(cover 1.0) 덮음 규칙으로 ON (4차: 예전 "-" 기대는
        //      기권이 덮음 ON 과 겹쳐 분모가 0 이 되던 결함에 기대고 있었다)
        {
            auto run = [&](bool with_depth) {
                FakeDepth dq;
                graph::SpatioTemporalGraph g(kW, kH, pp());
                std::vector<Event> all;
                for (int i = 0; i < 60; ++i) {
                    std::vector<inference::Detection> d{det(400, 300, 150, 200, kChair)};   // 아래끝 500
                    if (i >= 20) d.push_back(det(390, 200, 170, 300));                   // 아래끝 500, 겹침 0.59
                    for (auto& e : g.update(d, (i + 1) * kStep, cv::Mat(), with_depth ? &dq : nullptr)) all.push_back(std::move(e));
                }
                const Event* st = firstOf(all, EventType::Loitering, 0);
                return st ? placesStr(st->places) : std::string("no event");
            };
            const std::string seated = run(true), nodepth = run(false);
            CHECK(seated == "56:ON", "15i: person seated on a chair (feet on floor) -> ON (%s)", seated.c_str());
            CHECK(nodepth == "56:ON", "15i: no depth -> buffer abstains, chair cover rule ON (%s)", nodepth.c_str());
        }
        // 15j (S-a): 의자를 치움 — 안 보이고 아무도 안 가린 채 10 s 넘으면 인정 해제 → 옛 자리에 선 사람은 관계 없음
        {
            FakeDepth dq;
            dq.furn = [](const cv::Rect&) { return 0.5f; };   // 남아 있었다면 FRONT
            graph::SpatioTemporalGraph g(kW, kH, pp());
            std::vector<Event> all;
            for (int i = 0; i < 200; ++i) {
                std::vector<inference::Detection> d;
                if (i < 30) d.push_back(det(400, 300, 150, 200, kChair));   // 3 s 뒤 치움
                if (i >= 150) d.push_back(det(400, 250, 150, 400));          // 12 s 뒤 그 자리에 섬
                for (auto& e : g.update(d, (i + 1) * kStep, cv::Mat(), &dq)) all.push_back(std::move(e));
            }
            const Event* st = firstOf(all, EventType::Loitering, 0);
            CHECK(st && st->places.empty(), "15j: removed chair released -> no ghost place (%s)",
                  st ? placesStr(st->places).c_str() : "?");
        }
        // 15k (S-b): 앉은 뒤 소파가 끊겼다가 일부(왼쪽 40 %)만 다시 검출 → IoU 0.42 라도 포함률로 같은 항목 → places 1개
        {
            FakeDepth dq;
            graph::SpatioTemporalGraph g(kW, kH, pp());
            std::vector<Event> all;
            for (int i = 0; i < 90; ++i) {
                std::vector<inference::Detection> d;
                if (i < 25) d.push_back(det(couch.x, couch.y, couch.width, couch.height, kCouch));
                else if (i >= 35) d.push_back(det(couch.x, couch.y, 250, couch.height, kCouch));   // 끊김 뒤 일부만
                if (i >= 20) d.push_back(det(sit.x, sit.y, sit.width, sit.height));
                for (auto& e : g.update(d, (i + 1) * kStep, cv::Mat(), &dq)) all.push_back(std::move(e));
            }
            for (auto& e : g.endObservation()) all.push_back(std::move(e));
            const Event* en = firstOf(all, EventType::Loitering, 1);
            CHECK(en && placesStr(en->places) == "57:ON", "15k: partial re-detection joins the same couch (%s)",
                  en ? placesStr(en->places).c_str() : "?");
        }
        // 15h: DepthMapQuery (합성 518 맵, 1280x720 → 518x291 letterbox, 위아래 113 px 띠는 0)
        {
            cv::Mat m(518, 518, CV_32FC1, cv::Scalar(0.0f));
            const float s = 518.0f / 1280.0f;
            const int py = (518 - static_cast<int>(std::lround(720 * s))) / 2;
            m(cv::Rect(0, py, 518, 518 - 2 * py)).setTo(1.0f);                       // 배경 inverse depth 1
            const cv::Rect subj(600, 300, 100, 200);                                  // 원본 좌표
            const cv::Rect sm(static_cast<int>(subj.x * s), static_cast<int>(subj.y * s + py),
                              static_cast<int>(subj.width * s) + 1, static_cast<int>(subj.height * s) + 1);
            m(sm).setTo(3.0f);                                                        // 주체가 더 가까움
            spatial::DepthMapQuery q(m, s, 0, py);
            const auto si = q.boxInvDepth(subj);
            CHECK(si && std::fabs(*si - 3.0f) < 1e-3f, "15h: subject inv depth %.3f", si ? *si : -1.0f);
            const auto fr = q.regionInvDepth(cv::Rect(400, 200, 500, 400), subj);   // 주체를 뺀 가구 영역 = 배경 1
            CHECK(fr && std::fabs(*fr - 1.0f) < 1e-3f, "15h: furniture minus subject = %.3f", fr ? *fr : -1.0f);
            const auto band = q.regionInvDepth(cv::Rect(0, -280, 1280, 300), cv::Rect());   // 위로 넘쳐 띠를 덮는 박스
            CHECK(band && std::fabs(*band - 1.0f) < 1e-3f, "15h: padding band excluded (median %.3f, want 1)",
                  band ? *band : -1.0f);
            const auto covered = q.regionInvDepth(subj, cv::Rect(subj.x - 10, subj.y - 10, subj.width + 20, subj.height + 20));
            CHECK(!covered, "15h: exclude covering include -> nullopt");
            const auto outside = q.regionInvDepth(cv::Rect(2000, 2000, 50, 50), cv::Rect());
            CHECK(!outside && !q.boxInvDepth(cv::Rect(2000, 2000, 50, 50)), "15h: box outside the frame -> nullopt");
        }
    }

    // ================= 16: 트랙 유지 시간 (TRACKER_MAX_MISSED_SEC) — 처리율과 무관 =================
    // 사람이 서 있다가 일정 시간 미검출 → 다시 같은 자리. 2.0 s 기준: 1.5 s 끊김은 같은 트랙, 2.5 s 는 새 트랙.
    // 10 fps(100 ms) 와 30 fps(33 ms) 에서 결과가 같아야 한다(예전 프레임 수 기준은 30 fps 에서 1 s 였다).
    // ================= 17: 가구 기준 위치 reviewer 3차 (구간 분리, 반려동물 좌석·윗면, key 재사용, 기권) =================
    void testPlacesReview3() {
        std::printf("[17] place review 3 (seat/front split, pet seat & top, key reuse, abstain)\n");
        auto pp = [] {
            auto p = baseParams();
            p.loiter_dwell_sec = 1.0f;
            p.settle_sec = 0.2f;
            return p;
        };
        auto stayPlaces = [&](const std::vector<inference::Detection>& furniture, const inference::Detection& subj,
                              FakeDepth* dq, bool depth_every_other = false) {
            graph::SpatioTemporalGraph g(kW, kH, pp());
            std::vector<Event> all;
            for (int i = 0; i < 60; ++i) {
                std::vector<inference::Detection> d = furniture;
                if (i >= 20) d.push_back(subj);
                const graph::IDepthQuery* q = depth_every_other && (i % 2) ? nullptr : dq;
                for (auto& e : g.update(d, (i + 1) * kStep, cv::Mat(), q)) all.push_back(std::move(e));
            }
            const Event* st = firstOf(all, EventType::Loitering, 0);
            return st ? placesStr(st->places) : std::string("no event");
        };
        const auto couch = det(100, 300, 600, 300, kCouch);   // 아래끝 600
        // 17a (S1): 소파 정면에 바짝 붙어 섬 — 발끝이 소파 아래끝보다 조금 아래(gap −0.1), 깊이비 0.8(가까움)
        //           → 착석 완충(zr ≥ 0.9)이 아니라 "앞". 같은 배치에서 깊이비 1.1(소파와 같은 깊이) = 앉음 → ON
        {
            FakeDepth near_dq, same_dq;
            near_dq.furn = [](const cv::Rect&) { return 0.8f; };
            same_dq.furn = [](const cv::Rect&) { return 1.1f; };
            const auto person = det(300, 180, 150, 450);   // 아래끝 630, 겹침 0.67
            const std::string near = stayPlaces({couch}, person, &near_dq), same = stayPlaces({couch}, person, &same_dq);
            CHECK(near == "57:FRONT", "17a: standing right against the sofa (gap -0.1, zr 0.8) -> FRONT (%s)", near.c_str());
            CHECK(same == "57:ON", "17a: same layout at sofa depth (zr 1.1) -> seated ON (%s)", same.c_str());
            FakeDepth edge_dq;
            edge_dq.furn = [](const cv::Rect&) { return 0.9f; };   // 정확히 경계 (seat_zr_min 포함, 앞 절은 미만)
            const std::string edge = stayPlaces({couch}, person, &edge_dq);
            CHECK(edge == "57:ON", "17a: zr exactly 0.9 (seat_zr_min, inclusive) -> ON (%s)", edge.c_str());
        }
        // 17b (S2): 고양이가 의자 좌석 위 — 아래끝이 의자 높이 60 % 지점(0.5 를 넘지만 의자 한계 0.75 안) → ON
        {
            FakeDepth dq;
            dq.furn = [](const cv::Rect&) { return 1.0f; };
            const std::string r = stayPlaces({det(400, 300, 150, 200, kChair)}, det(420, 350, 100, 70, 15), &dq);
            CHECK(r == "56:ON", "17b: cat on a chair seat -> ON (%s)", r.c_str());
        }
        // 17c (S3): 고양이 몸이 거의 다 식탁 위로 나옴(면적 겹침 0.06 < 0.2) → ON /
        //           식탁 뒤에서 아랫몸이 가려진 고양이(같은 2D 배치, 깊이비 2.0 = 식탁보다 멂) → 관계 없음
        {
            FakeDepth on_dq, behind_dq;
            on_dq.furn = [](const cv::Rect&) { return 1.0f; };
            behind_dq.furn = [](const cv::Rect&) { return 2.0f; };
            const auto table = det(300, 200, 400, 300, 60);
            const auto cat = det(420, 120, 100, 85, 15);   // 아래끝 205 (윗변 200 바로 아래)
            const std::string top = stayPlaces({table}, cat, &on_dq), behind = stayPlaces({table}, cat, &behind_dq);
            CHECK(top == "60:ON", "17c: cat almost entirely above the table -> ON (%s)", top.c_str());
            CHECK(behind == "-", "17c: cat behind the table (farther) -> none (%s)", behind.c_str());
        }
        // 17d (S7): 소파에 발을 바닥에 대고 앉음(gap −0.1 = 착석 완충), 깊이가 한 프레임 걸러 없음 → 깊이 없는 프레임은
        //           착석 ON 에서 기권 → ON 유지 (소파는 덮음 규칙 대상이 아니라 기권만으로 검증된다).
        //      + 의자에 앉음, 깊이 전혀 없음, 겹침 0.59 ≥ 0.5(착석 완충 기하) + 의자를 다 덮음 → 덮음 규칙 ON
        //        (완충 기권이 덮음 ON 과 같은 프레임에 겹쳐 ON 이 사라지던 역전의 회귀 시험)
        {
            FakeDepth dq;   // 깊이비 1.2
            const std::string r = stayPlaces({couch}, det(300, 180, 150, 450), &dq, true);
            CHECK(r == "57:ON", "17d: seated on the sofa with depth on every other frame -> ON (%s)", r.c_str());
            const std::string nd = stayPlaces({det(400, 300, 150, 200, kChair)}, det(390, 200, 170, 300), nullptr);
            CHECK(nd == "56:ON", "17d: seated on a chair, no depth at all, overlap 0.59 -> ON (%s)", nd.c_str());
        }
        // 17e (S5): PlaceCache 직접 — 앉은 사람이 가린 뒤 소파가 끊겼다가(트랙 소멸) 일부만 새 트랙으로 → 같은 key, 항목 1개
        {
            graph::PlaceCache cache;
            std::unordered_map<int, graph::Track> tracks;
            auto mk = [](int id, int cls, cv::Rect r) {
                graph::Track t;
                t.track_id = id;
                t.class_id = cls;
                t.box = r;
                t.confidence = 0.9f;
                return t;
            };
            int key0 = -1;
            for (int i = 0; i < 60; ++i) {
                tracks.clear();
                if (i < 25) tracks.emplace(1, mk(1, kCouch, cv::Rect(100, 300, 600, 300)));
                else if (i >= 35) tracks.emplace(2, mk(2, kCouch, cv::Rect(100, 300, 250, 300)));   // 일부만, 새 트랙
                if (i >= 20) tracks.emplace(9, mk(9, kPerson, cv::Rect(150, 150, 150, 350)));        // 왼쪽에 앉아 가림
                cache.update(tracks, (i + 1) * kStep);
                if (i == 24 && cache.stable().size() == 1) key0 = cache.stable()[0]->key;
            }
            const auto st = cache.stable();
            CHECK(key0 > 0 && st.size() == 1 && st[0]->key == key0 && st[0]->rect().width == 600,
                  "17e: partial re-detection keeps one entry, same key, full box (n=%zu key %d->%d width %d)", st.size(),
                  key0, st.empty() ? -1 : st[0]->key, st.empty() ? -1 : st[0]->rect().width);
        }
        // 17g: 의자에 앉은 사람이 의자보다 훨씬 큼(주체 기준 겹침 0.21) — 의자 넓이를 다 덮고 아래끝이 의자 아래끝과 같음
        //      → 덮음 기준 착석 ON (깊이 없이도). 주체가 확실히 가까우면(zr 0.4) 거부 → FRONT
        {
            const auto chair = det(420, 330, 110, 170, kChair);   // 아래끝 500
            const auto person = det(360, 120, 230, 380);  // 아래끝 500, 의자를 다 덮음
            const std::string nodepth = stayPlaces({chair}, person, nullptr);
            FakeDepth near_dq;
            near_dq.furn = [](const cv::Rect&) { return 0.4f; };
            const std::string near = stayPlaces({chair}, person, &near_dq);
            CHECK(nodepth == "56:ON", "17g: seated, covering the chair, no depth -> ON (%s)", nodepth.c_str());
            CHECK(near == "56:FRONT", "17g: covering but clearly nearer (zr 0.4) -> FRONT (%s)", near.c_str());
            // 카메라 바로 앞에 앉아 주체가 아주 큼: 주체 기준 겹침 0.09 (< overlap_front 0.2) 여도 덮음 후보
            const std::string big = stayPlaces({chair}, det(300, 0, 400, 500), nullptr);
            CHECK(big == "56:ON", "17g: subject overlap 0.09 but covering the chair -> ON (%s)", big.c_str());
        }
        // 17h (S2-4차): 풀린 뒤 같은 트랙 id 로 다시 잡힘 (unseen_release_sec 1 s < 트랙 유지 시간 — 트랙은 살아 있음)
        //      → 다시 인정, 같은 key (예전에는 key 매핑이 남아 풀림 상태로 영구히 남았다)
        {
            graph::PlaceParams pp4;
            pp4.unseen_release_sec = 1.0f;
            graph::PlaceCache cache(pp4);
            std::unordered_map<int, graph::Track> tracks;
            int key0 = -1;
            bool released = false;
            for (int i = 0; i < 100; ++i) {
                graph::Track t;
                t.track_id = 1;
                t.class_id = kChair;
                t.box = cv::Rect(400, 300, 150, 200);
                t.confidence = 0.9f;
                t.missed_frames = (i >= 30 && i < 50) ? 1 : 0;   // 2 s 놓침 (트랙은 유지)
                tracks.clear();
                tracks.emplace(1, t);
                cache.update(tracks, (i + 1) * kStep);
                if (i == 29 && cache.stable().size() == 1) key0 = cache.stable()[0]->key;
                if (i == 49) released = cache.stable().empty();
            }
            const auto st = cache.stable();
            CHECK(key0 > 0 && released && st.size() == 1 && st[0]->key == key0,
                  "17h: released, same track seen again -> re-confirmed, same key (released=%d n=%zu)", released,
                  st.size());
        }
        // 17i: 사람 ON 은 앉거나 눕는 가구만 — 식탁 뒤에 서서 아랫몸이 가려진 사람(겹침 0.5, 발끝이 식탁 아래끝보다 위,
        //      깊이비 1.2)은 일반 ON 규칙에 걸리지만 식탁은 사람 ON 금지 → 관계 없음. 변기에 앉음 → ON. 개는 식탁 위 그대로 ON
        {
            FakeDepth dq;   // 깊이비 1.2
            const auto table = det(300, 200, 400, 300, 60);   // 아래끝 500
            const std::string behind = stayPlaces({table}, det(420, 50, 150, 300), &dq);   // 아래끝 350
            CHECK(behind == "-", "17i: person behind the table (lower body hidden) -> not ON (%s)", behind.c_str());
            const std::string toilet = stayPlaces({det(400, 300, 150, 200, 61)}, det(400, 200, 150, 280), &dq);
            CHECK(toilet == "61:ON", "17i: person seated on the toilet -> ON (%s)", toilet.c_str());
            FakeDepth one;
            one.furn = [](const cv::Rect&) { return 1.0f; };
            const std::string dog = stayPlaces({table}, det(420, 150, 100, 90, kDog), &one);
            CHECK(dog == "60:ON", "17i: dog on the table is still ON (%s)", dog.c_str());
        }
        // 17f (nit 1): 의자를 치워 인정 해제 → 같은 자리에 다시 놓음(새 트랙) → 옛 key 를 잇고 1.5 s 뒤 다시 인정
        {
            graph::PlaceCache cache;
            std::unordered_map<int, graph::Track> tracks;
            int key0 = -1;
            bool released = false;
            for (int i = 0; i < 200; ++i) {
                tracks.clear();
                const bool vis = i < 30 || i >= 160;
                if (vis) {
                    graph::Track t;
                    t.track_id = i < 30 ? 1 : 2;
                    t.class_id = kChair;
                    t.box = cv::Rect(400, 300, 150, 200);
                    t.confidence = 0.9f;
                    tracks.emplace(t.track_id, t);
                }
                cache.update(tracks, (i + 1) * kStep);
                if (i == 29 && cache.stable().size() == 1) key0 = cache.stable()[0]->key;
                if (i == 150) released = cache.stable().empty();
            }
            const auto st = cache.stable();
            CHECK(key0 > 0 && released && st.size() == 1 && st[0]->key == key0,
                  "17f: released chair re-detected in place -> same key re-confirmed (released=%d n=%zu)", released,
                  st.size());
        }
    }

    void testTrackTimeout() {
        std::printf("[16] track timeout in seconds, independent of frame rate\n");
        auto run = [](std::uint64_t step_ns, double gap_sec) {
            auto p = baseParams();
            p.tracker.max_missed_sec = 2.0f;
            graph::SpatioTemporalGraph g(kW, kH, p);
            const int before = static_cast<int>(2.0e9 / step_ns);               // 2 s 보임
            const int gap = static_cast<int>(gap_sec * 1e9 / step_ns);          // 끊김
            int first = -1, after = -1;
            for (int i = 0; i < before + gap + 5; ++i) {
                std::vector<inference::Detection> d;
                const bool vis = i < before || i >= before + gap;
                if (vis) d.push_back(det(400, 200, 120, 300));
                g.update(d, (i + 1) * step_ns);
                if (vis && i < before) first = d[0].track_id;
                if (vis && i >= before + gap && after < 0) after = d[0].track_id;
            }
            return std::make_pair(first, after);
        };
        for (const auto step : {100'000'000ULL, 33'333'333ULL}) {
            const auto short_gap = run(step, 1.5);
            const auto long_gap = run(step, 2.5);
            CHECK(short_gap.first == short_gap.second, "16: %llu ms step, 1.5 s gap keeps the track (%d -> %d)",
                  static_cast<unsigned long long>(step / 1000000ULL), short_gap.first, short_gap.second);
            CHECK(long_gap.first != long_gap.second, "16: %llu ms step, 2.5 s gap starts a new track (%d -> %d)",
                  static_cast<unsigned long long>(step / 1000000ULL), long_gap.first, long_gap.second);
        }
    }

    // ================= 18: ② 박스 크기 비례 2D 반경 =================
    // 사람(박스 높이 h)이 5 s 머문 뒤 옆으로 dx px 를 20 px/프레임으로 옮겨 7 s 머문다. 옮기는 동안 평활 전 Z 를 0.40 → z1 로
    // 바꿔 3D 로는 반경(0.10) 밖 — 떠남 여부는 F1 의 2D 문턱(R)이 정한다. 3D 위치는 Z 만 바뀜(X·Y 고정).
    struct ShiftOut {
        std::vector<Event> evs;
        graph::SpatioTemporalGraph::SettleStats st;
    };
    ShiftOut runShift(float k, int h, int dx, float z1, float merge_sec, float max_ratio = 0.15f,
                      bool f1_only = false) {
        auto p = baseParams();
        p.loiter_dwell_sec = 3.0f;
        p.settle_sec = 1.0f;
        p.loiter_merge_sec = merge_sec;
        p.radius_box_k = k;
        p.radius_max_ratio = max_ratio;
        p.radius_box_f1_only = f1_only;
        graph::SpatioTemporalGraph g(kW, kH, p);
        ShiftOut out;
        const int w = std::max(100, h / 3);    // 20 px 이동마다 IoU ≥ 0.67 → 같은 트랙
        const int x0 = 300, y = (kH - h) / 2;  // 경계에서 떨어진 자리
        for (int i = 0; i < 120; ++i) {
            const int moved = i < 50 ? 0 : std::min(dx, 20 * (i - 49));
            const float f = dx > 0 ? static_cast<float>(moved) / static_cast<float>(dx) : 1.0f;
            const float z = 0.40f + (z1 - 0.40f) * f;
            std::vector<inference::Detection> d{detP(x0 + moved, y, w, h, 0.02f, -0.05f, z)};
            for (auto& e : g.update(d, (i + 1) * kStep)) out.evs.push_back(std::move(e));
        }
        for (auto& e : g.endObservation()) out.evs.push_back(std::move(e));
        out.st = g.settleStats();
        return out;
    }

    bool sameEvents(const std::vector<Event>& a, const std::vector<Event>& b) {
        if (a.size() != b.size()) return false;
        for (std::size_t i = 0; i < a.size(); ++i)
            if (a[i].type != b[i].type || a[i].timestamp_ns != b[i].timestamp_ns || a[i].track_id != b[i].track_id ||
                a[i].box != b[i].box)
                return false;
        return true;
    }

    void testBoxRadius() {
        std::printf("[18] box-relative 2D radius (k*h clamped, F1 / F2 2R / Transit 2D >= 2R)\n");
        // 18a F1: 큰 박스(h 600)의 100 px 흔들림 — k 0 은 떠남(64 px 밖), k 0.20 은 R 120 안 → 같은 episode.
        //     F2 끔(merge 0)으로 F1 만 본다.
        {
            const auto off = runShift(0.0f, 600, 100, 0.60f, 0.0f);
            const auto on = runShift(0.20f, 600, 100, 0.60f, 0.0f);
            const auto c0 = countFrag(off.evs), c1 = countFrag(on.evs);
            CHECK(c0.started == 2 && c0.ended == 2 && c0.transits == 0,
                  "18a k=0, h600 shift 100px: leaves (started=%d ended=%d transits=%d, want 2/2/0)", c0.started,
                  c0.ended, c0.transits);
            CHECK(c1.started == 1 && c1.ended == 1 && c1.transits == 0,
                  "18a k=0.20, h600 shift 100px: same episode (started=%d ended=%d transits=%d, want 1/1/0)",
                  c1.started, c1.ended, c1.transits);
            CHECK(on.st.z_only_moves > 0, "18a k=0.20: counted as z-only moves (%lld)", on.st.z_only_moves);
            // 작은 박스(h 150): k·h = 30 < 하한 64 → 지금과 같음 (떠남) + 이벤트가 k 0 과 완전히 같다
            const auto s0 = runShift(0.0f, 150, 100, 0.60f, 0.0f);
            const auto s1 = runShift(0.20f, 150, 100, 0.60f, 0.0f);
            const auto cs = countFrag(s1.evs);
            CHECK(cs.started == 2, "18a k=0.20, h150 shift 100px: leaves like k=0 (started=%d)", cs.started);
            CHECK(sameEvents(s0.evs, s1.evs), "18a h150: k=0.20 events identical to k=0 (%zu vs %zu)", s0.evs.size(),
                  s1.evs.size());
            // [12a] Z drift(박스 h 300 → 60 < 64) 도 k 0.20 에서 이벤트 동일
            CHECK(sameEvents(runZDrift(true, 10.0f), runZDrift(true, 10.0f, nullptr, 0.20f)),
                  "18a 12a z-drift (h300): k=0.20 events identical to k=0");
            // F2 켬(10 s): k 0 은 떠남 → 같은 자리 재병합(왕복), k 0.20 은 처음부터 떠나지 않음 (R0 의 제자리 흔들림)
            const auto m0 = runShift(0.0f, 600, 100, 0.60f, 10.0f);
            const auto m1 = runShift(0.20f, 600, 100, 0.60f, 10.0f);
            CHECK(m0.st.merged == 1 && countFrag(m0.evs).started == 1,
                  "18a merge on, k=0: left and re-merged (merged=%lld started=%d)", m0.st.merged,
                  countFrag(m0.evs).started);
            CHECK(m1.st.merged == 0 && countFrag(m1.evs).started == 1,
                  "18a merge on, k=0.20: never left (merged=%lld started=%d)", m1.st.merged, countFrag(m1.evs).started);
        }
        // 18b 상한: k 0.5 × h 600 = 300 → 상한 0.15W = 192 px. 230 px 이동은 떠남. 상한 0.30W(384) 면 R 300 안이라 안 떠남.
        {
            const auto capped = countFrag(runShift(0.5f, 600, 230, 0.60f, 0.0f, 0.15f).evs);
            const auto wide = countFrag(runShift(0.5f, 600, 230, 0.60f, 0.0f, 0.30f).evs);
            CHECK(capped.started == 2, "18b R capped at 0.15W=192px: 230px shift leaves (started=%d)", capped.started);
            CHECK(wide.started == 1, "18b cap 0.30W: R=k*h=300px, 230px shift stays (started=%d)", wide.started);
        }
        // 18c Transit 2D 문턱 = max(0.15W=192, 2R). h 600, k 0.20 → 2R = 240. 3D 는 0.40 (≥ 0.25).
        {
            const auto t0 = runShift(0.0f, 600, 220, 0.80f, 0.0f);
            const auto t1 = runShift(0.20f, 600, 220, 0.80f, 0.0f);
            const auto t2 = runShift(0.20f, 600, 300, 0.80f, 0.0f);
            const auto c0 = countFrag(t0.evs), c1 = countFrag(t1.evs), c2 = countFrag(t2.evs);
            CHECK(c0.transits == 1 && c0.started == 2, "18c k=0: 220px >= 192px -> Transit (transits=%d started=%d)",
                  c0.transits, c0.started);
            CHECK(c1.transits == 0 && c1.started == 2,
                  "18c k=0.20: 220px < 2R=240px -> leave but no Transit (transits=%d started=%d)", c1.transits,
                  c1.started);
            CHECK(t1.st.transit_2d_rejected >= 1, "18c k=0.20: Transit rejected by 2D (%lld)",
                  t1.st.transit_2d_rejected);
            CHECK(c2.transits == 1, "18c k=0.20: 300px >= 2R -> Transit (transits=%d)", c2.transits);
        }
        // 18d F2 같은 자리 = 2R(max h): h 600 이 200 px 옮겨 정착 — k 0.20 은 2R 240 안 → 이어 붙임,
        //     k 0 은 2R 128 밖 → 다른 자리(보류 Ended 배출 + 새 Started)
        {
            const auto f1 = runShift(0.20f, 600, 200, 0.60f, 10.0f);
            const auto f0 = runShift(0.0f, 600, 200, 0.60f, 10.0f);
            const auto c1 = countFrag(f1.evs), c0 = countFrag(f0.evs);
            CHECK(f1.st.merged == 1 && c1.started == 1 && c1.transits == 0,
                  "18d k=0.20: 200px re-settle within 2R=240 merges (merged=%lld started=%d transits=%d)",
                  f1.st.merged, c1.started, c1.transits);
            CHECK(f0.st.ended_elsewhere == 1 && c0.started == 2,
                  "18d k=0: 200px > 2R=128 -> ended elsewhere (elsewhere=%lld started=%d)", f0.st.ended_elsewhere,
                  c0.started);
        }
    }

    // ================= 19: ② 적용 범위 f1 (정지 판정에만 R(h)) =================
    // runShift 의 떠남은 loiter_leave(1 s) 를 기다리므로 새 구간 anchor = 다 옮긴 자리(dx ≤ 340 px) → F2·Transit 거리 = dx.
    void testBoxRadiusF1Scope() {
        std::printf("[19] box-relative 2D radius scope=f1 (F1 / 2D fallback only; F2 2R and Transit 2D fixed)\n");
        // 19a F1 이득 유지: h 600 의 100 px 흔들림 — f1 범위에서도 R 120 안 → 같은 episode, F2 켬이어도 왕복 없음
        {
            const auto on = runShift(0.20f, 600, 100, 0.60f, 0.0f, 0.15f, true);
            const auto c = countFrag(on.evs);
            CHECK(c.started == 1 && c.ended == 1 && c.transits == 0,
                  "19a f1, h600 shift 100px: same episode (started=%d ended=%d transits=%d, want 1/1/0)", c.started,
                  c.ended, c.transits);
            CHECK(on.st.z_only_moves > 0, "19a f1: counted as z-only moves (%lld)", on.st.z_only_moves);
            const auto m = runShift(0.20f, 600, 100, 0.60f, 10.0f, 0.15f, true);
            CHECK(m.st.merged == 0 && countFrag(m.evs).started == 1,
                  "19a f1 merge on: never left (merged=%lld started=%d)", m.st.merged, countFrag(m.evs).started);
        }
        // 19b F2 같은 자리: h 600 이 180 px 옮겨 정착(R1 에서 이어 붙던 실제 이동 138~238 px 범위).
        //     all = 2R(h) 240 안 → 이어 붙음(R1 의 문제), f1 = 고정 2R 128 밖 → 다른 자리(보류 Ended 배출 + 새 Started)
        {
            const auto a = runShift(0.20f, 600, 180, 0.60f, 10.0f, 0.15f, false);
            const auto f = runShift(0.20f, 600, 180, 0.60f, 10.0f, 0.15f, true);
            const auto ca = countFrag(a.evs), cf = countFrag(f.evs);
            CHECK(a.st.merged == 1 && ca.started == 1,
                  "19b all: 180px re-settle within 2R(h)=240 merges (merged=%lld started=%d)", a.st.merged, ca.started);
            CHECK(f.st.merged == 0 && f.st.ended_elsewhere == 1 && cf.started == 2 && cf.ended == 2,
                  "19b f1: 180px > fixed 2R=128 -> ended elsewhere (merged=%lld elsewhere=%lld started=%d ended=%d)",
                  f.st.merged, f.st.ended_elsewhere, cf.started, cf.ended);
        }
        // 19c Transit 2D: h 600, 220 px, 3D 0.40 (≥ 0.25). all = max(192, 2R 240) → 기각, f1 = 고정 192 → Transit (k 0 과 같음)
        {
            const auto a = runShift(0.20f, 600, 220, 0.80f, 0.0f, 0.15f, false);
            const auto f = runShift(0.20f, 600, 220, 0.80f, 0.0f, 0.15f, true);
            const auto ca = countFrag(a.evs), cf = countFrag(f.evs);
            CHECK(ca.transits == 0 && a.st.transit_2d_rejected >= 1,
                  "19c all: 220px < 2R=240 -> Transit rejected (transits=%d rejected=%lld)", ca.transits,
                  a.st.transit_2d_rejected);
            CHECK(cf.transits == 1 && f.st.transit_2d_rejected == 0,
                  "19c f1: 220px >= fixed 192px -> Transit (transits=%d rejected=%lld)", cf.transits,
                  f.st.transit_2d_rejected);
        }
        // 19d 범위가 영향을 주지 않아야 하는 경우: k 0(끔), 작은 박스(k·h < 하한), 12a Z 흐름(h 300 → 60 < 64)
        {
            CHECK(sameEvents(runShift(0.0f, 600, 220, 0.80f, 10.0f, 0.15f, true).evs,
                             runShift(0.0f, 600, 220, 0.80f, 10.0f, 0.15f, false).evs),
                  "19d k=0: scope f1 events identical to scope all");
            CHECK(sameEvents(runShift(0.20f, 150, 100, 0.60f, 10.0f, 0.15f, true).evs,
                             runShift(0.0f, 150, 100, 0.60f, 10.0f).evs),
                  "19d h150: f1 k=0.20 events identical to k=0");
            CHECK(sameEvents(runZDrift(true, 10.0f, nullptr, 0.20f, true), runZDrift(true, 10.0f)),
                  "19d 12a z-drift (h300): f1 k=0.20 events identical to k=0");
        }
    }

    // ================= 20: Re-ID 겹침 게이트 · observe margin =================
    // 겹친 두 몸의 crop 이 표본이 되지 않게(게이트), 경계 매칭이 대표 벡터를 옮기지 않게(margin).
    struct ScoreGallery : graph::IProfileGallery {
        float score = 0.0f;
        int observes = 0, adds = 0, touches = 0;
        std::vector<graph::ProfileMatch> rank(const std::vector<float>&, std::size_t) const override {
            return {graph::ProfileMatch{"profile-x", score, true}};
        }
        bool touch(const std::string&, std::uint64_t) override {
            ++touches;
            return true;
        }
        std::string addUnknown(const std::vector<float>&, std::uint64_t) override {
            ++adds;
            return "unknown-" + std::to_string(adds);
        }
        bool observe(const std::string&, const std::vector<float>&, std::uint64_t) override {
            ++observes;
            return true;
        }
        std::size_t size() const override { return 1; }
    };

    void testReIdOverlapGate() {
        std::printf("[20] Re-ID overlap gate (co-visible only) and observe margin\n");
        const cv::Mat frame(kH, kW, CV_8UC3, cv::Scalar(0, 0, 0));
        CHECK(graph::SpatioTemporalGraph::ReIdPolicy{}.overlap_ioa == 0.0f, "20: overlap gate is off by default");

        // A·B 가 1.0 s 동안 겹쳐 서 있다(서로 IoA 0.5) → B 만 사라진다(얼린 박스, 0.35 s 뒤 prune).
        // 게이트 0.3: 겹친 동안 둘 다 표본 없음, B 가 얼어 있는 동안도 A 는 막힘(함께 보였던 트랙), prune 뒤 A 해석.
        // min_hits 3: 상대 트랙이 hits 3(scene_min_hits) 미만인 프레임 0·1 은 깜빡임으로 보고 막지 않으므로([21b]),
        // 후보가 되는 시점(프레임 2, hits 3)을 상대가 세어지기 시작하는 시점과 맞춘다(운영 기본 min_hits 5 ≥ 3 과 같은 관계).
        auto runPair = [&](float ioa, int& a_unknown_at, graph::SpatioTemporalGraph::ReIdStats& st) {
            auto p = baseParams();
            p.reid.min_hits = 3;
            p.reid.overlap_ioa = ioa;
            FakeExtractor ex;
            FakeGallery gal;
            graph::SpatioTemporalGraph g(kW, kH, p, &ex, &gal);
            int a = -1;
            a_unknown_at = -1;
            for (int i = 0; i < 20; ++i) {
                std::vector<inference::Detection> d;
                d.push_back(det(100, 100, 100, 250));                     // A
                if (i < 10) d.push_back(det(150, 100, 100, 250));         // B (A 와 폭 50 px 겹침)
                for (auto& e : g.update(d, (i + 1) * kStep, frame))
                    if (e.type == EventType::UnknownDetected && e.track_id == d[0].track_id && a_unknown_at < 0)
                        a_unknown_at = i;
                a = d[0].track_id;
            }
            (void)a;
            st = g.reidStats();
        };
        {
            int at = -1;
            graph::SpatioTemporalGraph::ReIdStats st;
            runPair(0.3f, at, st);
            // B 마지막 관측 = 프레임 9 (1.0 s), prune = 0.35 s 초과인 프레임 13 → A 는 프레임 13 에 해석
            CHECK(at == 13, "20a: A resolves only after the co-visible B is pruned (frame %d, want 13)", at);
            // 후보는 프레임 2(hits 3)부터: 프레임 2..9 는 A·B 둘 다(8 × 2), 프레임 10..12 는 얼린 B 때문에 A 만(3)
            CHECK(st.overlap_skipped == 2 * 8 + 3, "20a: skipped samples A+B x8 + A x3 while B frozen (%lld, want 19)",
                  st.overlap_skipped);
        }
        {
            int at = -1;
            graph::SpatioTemporalGraph::ReIdStats st;
            runPair(0.6f, at, st);   // IoA 0.5 ≤ 0.6 → 막지 않음. 프레임 2 = min_hits 3 도달
            CHECK(at == 2 && st.overlap_skipped == 0, "20b: IoA 0.5 under threshold 0.6 is not gated (frame %d, skipped %lld)",
                  at, st.overlap_skipped);
            runPair(0.0f, at, st);   // 끔
            CHECK(at == 2 && st.overlap_skipped == 0, "20b: gate off = previous behaviour (frame %d, skipped %lld)", at,
                  st.overlap_skipped);
        }
        // 20c 직전 조각은 막지 않음: 같은 사람 트랙이 끊겨(IoU 0.21 < 0.3) 옆에 새 트랙이 생기면 새 트랙은 자기 옛 박스와
        //     IoA 0.35 로 겹치지만, 옛 트랙은 새 트랙이 생기기 전에 사라졌으므로(수명 안 겹침) 세지 않는다.
        {
            auto p = baseParams();
            p.reid.overlap_ioa = 0.3f;
            FakeExtractor ex;
            FakeGallery gal;
            graph::SpatioTemporalGraph g(kW, kH, p, &ex, &gal);
            int a1 = -1, a2 = -1;
            for (int i = 0; i < 8; ++i) {
                std::vector<inference::Detection> d;
                d.push_back(i < 5 ? det(100, 100, 100, 250) : det(165, 100, 100, 250));
                g.update(d, (i + 1) * kStep, frame);
                (i < 5 ? a1 : a2) = d[0].track_id;
            }
            const auto& st = g.reidStats();
            CHECK(a1 != a2, "20c: the box jump makes a new track (a1=%d a2=%d)", a1, a2);
            CHECK(st.completed == 2 && st.overlap_skipped == 0,
                  "20c: predecessor fragment does not gate the new track (completed %lld, skipped %lld)", st.completed,
                  st.overlap_skipped);
        }
        // 20d 사람·동물 겹침도 막는다(누운 사람이 같은 자리에서 개로도 검출되는 경우) — 동물은 Re-ID 대상이 아니므로 해석 없음
        {
            auto p = baseParams();
            p.reid.min_hits = 3;   // 개 트랙이 hits 3 이 되는 프레임 2 부터 후보 (프레임 0·1 의 개는 깜빡임 취급 — [21b])
            p.reid.overlap_ioa = 0.3f;
            FakeExtractor ex;
            FakeGallery gal;
            graph::SpatioTemporalGraph g(kW, kH, p, &ex, &gal);
            for (int i = 0; i < 5; ++i) {
                std::vector<inference::Detection> d{det(100, 300, 250, 120), det(110, 305, 240, 115, kDog)};
                g.update(d, (i + 1) * kStep, frame);
            }
            // 프레임 2·3·4 (사람 hits 3..5, 개 hits ≥ 3) 에서 한 번씩 건너뜀
            CHECK(g.reidStats().completed == 0 && g.reidStats().overlap_skipped == 3,
                  "20d: person overlapped by a dog box is not sampled (completed %lld, skipped %lld)",
                  g.reidStats().completed, g.reidStats().overlap_skipped);
        }
        // 20e observe margin: 매칭은 match_thresh(0.80) 그대로, 대표 벡터 갱신은 0.85 이상만
        {
            auto once = [&](float score, float margin, ScoreGallery& gal) {
                auto p = baseParams();
                p.reid.match_thresh = 0.80f;   // 기본값이 바뀌어도 이 시험의 경계(0.80 / 0.85)는 그대로
                p.reid.observe_margin = margin;
                FakeExtractor ex;
                graph::SpatioTemporalGraph g(kW, kH, p, &ex, &gal);
                gal.score = score;
                std::vector<inference::Detection> d{det(100, 100, 100, 250)};
                g.update(d, kStep, frame);
                return g.reidStats();
            };
            CHECK(graph::SpatioTemporalGraph::ReIdPolicy{}.observe_margin == 0.05f, "20e: default margin 0.05");
            ScoreGallery g1, g2, g3, g4;
            const auto s1 = once(0.82f, 0.05f, g1);
            // 경계 매칭(0.80 ≤ 0.82 < 0.85): observe 대신 touch 1번 — last_seen 만 갱신(Top-N 축출 순서)
            CHECK(s1.matched_known == 1 && g1.observes == 0 && g1.touches == 1 && s1.observe_skipped == 1,
                  "20e: 0.82 matches, keeps the prototype, touches last_seen (matched %lld, observes %d, touches %d, "
                  "skipped %lld)", s1.matched_known, g1.observes, g1.touches, s1.observe_skipped);
            const auto s2 = once(0.86f, 0.05f, g2);
            CHECK(s2.matched_known == 1 && g2.observes == 1 && g2.touches == 0 && s2.observe_skipped == 0,
                  "20e: 0.86 matches and updates (observes %d, touches %d)", g2.observes, g2.touches);
            const auto s3 = once(0.82f, 0.0f, g3);
            CHECK(s3.matched_known == 1 && g3.observes == 1 && g3.touches == 0,
                  "20e: margin 0 = previous behaviour (observes %d, touches %d)", g3.observes, g3.touches);
            const auto s4 = once(0.79f, 0.05f, g4);
            CHECK(s4.matched_known == 0 && s4.new_unknown == 1 && g4.observes == 0 && g4.touches == 0 && g4.adds == 1,
                  "20e: 0.79 < match_thresh 0.80 -> new unknown (new %lld, adds %d, touches %d)", s4.new_unknown, g4.adds,
                  g4.touches);
        }
    }

    // ================= 21: Re-ID 리뷰 후속 (겹침 게이트 경계 · 깜빡임 · Fall 불변 · 시간 기준 warm-up · 기본값) =================
    void testReIdReviewFollowups() {
        std::printf("[21] Re-ID review follow-ups (co-visible boundary, flicker, fall while gated, warm-up in seconds, defaults)\n");
        const cv::Mat frame(kH, kW, CV_8UC3, cv::Scalar(0, 0, 0));
        // 겹친 한 쌍: x 160 / 210, 폭 100 → 50 px 겹침 = IoA 0.5, IoU 0.33(각자 자기 검출과 IoU 1.0 이라 트랙은 안 섞임). bucket 1 / 2
        auto detL = [] { return det(160, 100, 100, 250); };
        auto detR = [] { return det(210, 100, 100, 250); };

        // 21a 얼린 박스의 함께 보인 시간 경계(0.5 s). B 는 프레임 0 부터(혼자라 프레임 0 에 해석 완료), A 는 프레임 5 에 등장,
        //     B 는 b_last 까지 보인다. 함께 보인 시간 = (b_last − 5) × 0.1 s. B 가 보이는 동안은 시간과 무관하게 A 가 막힌다.
        auto runLate = [&](int b_last, int& a_at, long long& skipped) {
            auto p = baseParams();   // min_hits 1, samples 1, interval 0 → 막히지 않은 첫 프레임에 해석
            p.reid.overlap_ioa = 0.3f;
            FakeExtractor ex;
            FakeGallery gal;
            graph::SpatioTemporalGraph g(kW, kH, p, &ex, &gal);
            a_at = -1;
            for (int i = 0; i < 20; ++i) {
                std::vector<inference::Detection> d;
                if (i >= 5) d.push_back(detL());        // A (있으면 d[0])
                if (i <= b_last) d.push_back(detR());   // B
                for (auto& e : g.update(d, (i + 1) * kStep, frame))
                    if (i >= 5 && a_at < 0 && e.type == EventType::UnknownDetected && e.track_id == d[0].track_id)
                        a_at = i;
            }
            skipped = g.reidStats().overlap_skipped;
        };
        {
            int at = -1;
            long long sk = -1;
            runLate(9, at, sk);
            // 프레임 5..9 는 보이는 B 가 막음(5). 프레임 10: B 얼림, 함께 보인 0.4 s < 0.5 s → 세지 않음 → A 해석
            CHECK(at == 10 && sk == 5, "21a: frozen track co-visible 0.4 s does not gate (frame %d want 10, skipped %lld want 5)",
                  at, sk);
            runLate(10, at, sk);
            // 프레임 5..10 은 보이는 B(6). 함께 보인 0.5 s ≥ 0.5 s → 얼린 프레임 11·12·13 도 막음(3). 프레임 14(0.4 s > 0.35 s) prune
            CHECK(at == 14 && sk == 9, "21a: frozen track co-visible 0.5 s gates until pruned (frame %d want 14, skipped %lld want 9)",
                  at, sk);
        }

        // 21b 깜빡임 트랙(hits < scene_min_hits 3)은 막지 않는다. A 는 min_hits 5 → 프레임 4 부터 후보.
        //     F 는 f_first..4 프레임에만 검출(A 와 IoA 0.5). F 자신은 hits < 5 라 후보가 아니다.
        auto runFlicker = [&](int f_first, int& a_at, long long& skipped) {
            auto p = baseParams();
            p.reid.min_hits = 5;
            p.reid.overlap_ioa = 0.3f;
            FakeExtractor ex;
            FakeGallery gal;
            graph::SpatioTemporalGraph g(kW, kH, p, &ex, &gal);
            a_at = -1;
            for (int i = 0; i < 10; ++i) {
                std::vector<inference::Detection> d;
                d.push_back(detL());                                // A
                if (i >= f_first && i <= 4) d.push_back(detR());    // F
                for (auto& e : g.update(d, (i + 1) * kStep, frame))
                    if (a_at < 0 && e.type == EventType::UnknownDetected && e.track_id == d[0].track_id) a_at = i;
            }
            skipped = g.reidStats().overlap_skipped;
        };
        {
            int at = -1;
            long long sk = -1;
            runFlicker(3, at, sk);
            // 프레임 4: A hits 5(후보), F hits 2 < 3 → 세지 않음 → A 는 프레임 4 에 해석
            CHECK(at == 4 && sk == 0, "21b: a 2-frame flicker track does not gate (frame %d want 4, skipped %lld want 0)", at, sk);
            runFlicker(2, at, sk);
            // 대조: 프레임 4 에 F hits 3 → 막음(1). 프레임 5: F 얼림, 함께 보인 0.2 s < 0.5 s → A 해석
            CHECK(at == 5 && sk == 1, "21b control: a 3-hit track gates (frame %d want 5, skipped %lld want 1)", at, sk);
        }

        // 21c 불변: 겹침 게이트가 표본을 막는 동안에도 Fall 은 그 프레임에 바로 나가고 profile 은 빈 값(미해석).
        //     A: 서 있음(프레임 0..5, h/w 2.5) → 무너짐(6, 1.2) → 넘어짐(7, 0.5, 중심 하강 90 px = 0.125 H).
        //     O: A 의 세 박스를 모두 품는 큰 사람 박스(고정) → A 의 IoA 1.0. IoU 는 0.25–0.28 < 0.3 이라 트랙이 섞이지 않는다.
        //     O 쪽 IoA 는 0.25–0.28 ≤ 0.3 → O 는 막히지 않는다.
        struct FallGated {
            std::optional<Event> fall;
            int fall_at = -1;
            long long skipped = 0;
            int a_samples = -1;
            std::uint64_t a_last_try = 0;
        };
        auto runFallGated = [&](float ioa) {
            auto p = baseParams();
            p.reid.min_hits = 3;   // 프레임 2 부터 후보 = O 가 hits 3 으로 세어지기 시작하는 프레임
            p.reid.overlap_ioa = ioa;
            FakeExtractor ex;
            FakeGallery gal;
            graph::SpatioTemporalGraph g(kW, kH, p, &ex, &gal);
            FallGated r;
            int a = -1;
            for (int i = 0; i < 8; ++i) {
                const cv::Rect ab = i < 6 ? cv::Rect(100, 100, 100, 250)
                                          : (i == 6 ? cv::Rect(75, 180, 150, 180) : cv::Rect(40, 260, 220, 110));
                std::vector<inference::Detection> d{det(ab.x, ab.y, ab.width, ab.height), det(20, 80, 300, 320)};
                auto evs = g.update(d, (i + 1) * kStep, frame);
                a = d[0].track_id;
                for (auto& e : evs)
                    if (e.type == EventType::Fall && e.track_id == a && !r.fall) {
                        r.fall = std::move(e);
                        r.fall_at = i;
                    }
            }
            r.skipped = g.reidStats().overlap_skipped;
            const auto it = g.tracker().tracks().find(a);
            if (it != g.tracker().tracks().end()) {
                r.a_samples = it->second.reid_samples;
                r.a_last_try = it->second.reid_last_try_ns;
            }
            return r;
        };
        {
            const FallGated r = runFallGated(0.3f);
            // 프레임 7: h/w 0.5 ≤ 0.8, 0.2 s 전(프레임 5) 직립 표본 대비 하강 0.125 ≥ 0.05 → 그 프레임에 Fall.
            // 판정 프레임(judged_ns) = 7. 발생 시각(판정 − 1.5 s)은 [22c].
            CHECK(r.fall && r.fall_at == 7 && frameIndex(r.fall->judgedNs()) == 7,
                  "21c: Fall judged on the fall frame while gated (judged %d want 7)",
                  r.fall ? frameIndex(r.fall->judgedNs()) : -1);
            CHECK(r.fall && r.fall->profile_id.empty() && !r.fall->profile_known,
                  "21c: Fall of a gated (unresolved) track carries an empty profile ('%s')",
                  r.fall ? r.fall->profile_id.c_str() : "-");
            // A 는 프레임 2..7 매 프레임 막힘(6) — 넘어진 프레임 7(ts 8·kStep)에도 게이트가 걸려 있었다
            CHECK(r.a_samples == 0 && r.skipped == 6 && r.a_last_try == 8 * kStep,
                  "21c: the gate held through the fall frame (samples %d, skipped %lld want 6, last try frame %d want 7)",
                  r.a_samples, r.skipped, frameIndex(r.a_last_try));
            const FallGated c = runFallGated(0.0f);
            // 대조(게이트 끔): A 는 프레임 2 에 해석 → 같은 프레임 7 의 Fall 에 unknown 프로필이 실린다
            CHECK(c.fall && c.fall_at == 7 && c.fall->profile_id.rfind("unknown-", 0) == 0 && c.skipped == 0,
                  "21c control: gate off -> same Fall frame, profile filled (frame %d, profile '%s')", c.fall_at,
                  c.fall ? c.fall->profile_id.c_str() : "-");
        }

        // 21e 시간 기준 warm-up: 관측 누적 시간(Track::seen_ns) ≥ min_track_sec 인 첫 프레임에 표본(samples 1 → 바로 해석).
        //     여기서는 끊김 없이 보이므로 관측 누적 = 나이(ts − first_seen) — 아래 기대값은 나이 기준일 때와 같다([21g] 가 차이).
        //     프레임 간격이 달라도 같은 시각에 해석된다 — 프레임 수(min_hits)가 아니라 시간.
        auto runWarm = [&](float min_track_sec, std::uint64_t step_ns, int& at, std::uint64_t& age_ns, long long& calls) {
            auto p = baseParams();   // min_hits 1
            p.reid.min_track_sec = min_track_sec;
            FakeExtractor ex;
            FakeGallery gal;
            graph::SpatioTemporalGraph g(kW, kH, p, &ex, &gal);
            const std::uint64_t t0 = 1'000'000'000ULL;
            const int frames = static_cast<int>(3'000'000'000ULL / step_ns);   // 3 s
            at = -1;
            age_ns = 0;
            for (int i = 0; i < frames; ++i) {
                std::vector<inference::Detection> d{det(100, 100, 100, 250)};
                for (auto& e : g.update(d, t0 + i * step_ns, frame))
                    if (at < 0 && e.type == EventType::UnknownDetected) {
                        at = i;
                        age_ns = e.timestamp_ns - t0;
                    }
            }
            calls = g.reidStats().calls;
        };
        {
            int at = -1;
            std::uint64_t age = 0;
            long long calls = -1;
            runWarm(1.5f, 100'000'000ULL, at, age, calls);
            // 10 fps: 프레임 14 는 나이 1.4 s < 1.5 s, 프레임 15 가 1.5 s → 해석. 그 전에는 extract 호출 없음(calls 1)
            CHECK(at == 15 && age == 1'500'000'000ULL && calls == 1,
                  "21e: 10 fps resolves at age 1.5 s (frame %d want 15, age %llu ms, calls %lld)", at,
                  static_cast<unsigned long long>(age / 1'000'000ULL), calls);
            runWarm(1.5f, 50'000'000ULL, at, age, calls);
            // 20 fps: 프레임 30 이 나이 1.5 s — 프레임 수는 2배, 시각은 같다
            CHECK(at == 30 && age == 1'500'000'000ULL && calls == 1,
                  "21e: 20 fps resolves at the same age 1.5 s (frame %d want 30, age %llu ms, calls %lld)", at,
                  static_cast<unsigned long long>(age / 1'000'000ULL), calls);
            runWarm(1.5f, 200'000'000ULL, at, age, calls);
            // 5 fps: 프레임 7 은 1.4 s, 프레임 8 이 1.6 s = 1.5 s 를 넘긴 첫 프레임 (min_hits 45 였다면 9 s)
            CHECK(at == 8 && age == 1'600'000'000ULL && calls == 1,
                  "21e: 5 fps resolves on the first frame past 1.5 s (frame %d want 8, age %llu ms, calls %lld)", at,
                  static_cast<unsigned long long>(age / 1'000'000ULL), calls);
            int at0 = -1, atn = -1;
            runWarm(0.0f, 100'000'000ULL, at0, age, calls);
            runWarm(-1.0f, 100'000'000ULL, atn, age, calls);
            // 0 = 끔, 음수는 0 으로 막음 → 첫 프레임(min_hits 1)에 해석
            CHECK(at0 == 0 && atn == 0, "21e: min_track_sec 0 / negative = no warm-up (frame %d / %d, want 0 / 0)", at0, atn);
        }
        // 21e 끊김 없이 보인 트랙: 관측 누적 = 나이. 프레임 0 생성(seen 0), 프레임 1..15 매칭마다 + 0.1 s → 프레임 15 에 1.5 s
        {
            auto p = baseParams();
            FakeExtractor ex;
            FakeGallery gal;
            graph::SpatioTemporalGraph g(kW, kH, p, &ex, &gal);
            const std::uint64_t t0 = 1'000'000'000ULL;
            int id = -1;
            for (int i = 0; i <= 15; ++i) {
                std::vector<inference::Detection> d{det(100, 100, 100, 250)};
                g.update(d, t0 + i * kStep, frame);
                id = d[0].track_id;
            }
            const auto it = g.tracker().tracks().find(id);
            const bool found = it != g.tracker().tracks().end();
            const std::uint64_t seen = found ? it->second.seen_ns : 0;
            const std::uint64_t age = found ? it->second.last_seen_ns - it->second.first_seen_ns : 1;
            CHECK(found && seen == age && seen == 1'500'000'000ULL,
                  "21e: continuous track at frame 15 has seen == age == 1.5 s (seen %llu ms, age %llu ms)",
                  static_cast<unsigned long long>(seen / 1'000'000ULL), static_cast<unsigned long long>(age / 1'000'000ULL));
        }

        // 21f 기본값 고정 (8162859 · b15aa5d · 리뷰 후속 C). 바꾸려면 근거(측정)와 함께 이 시험도 고친다.
        //     클립 fps / bitrate(PipelineConfig) 는 identity_check [13] 에서 고정한다(이 타깃은 config 를 링크하지 않음).
        {
            const graph::SpatioTemporalGraph::ReIdPolicy rp{};
            CHECK(rp.min_hits == 5 && rp.min_track_sec == 1.5f && !rp.skip_border && rp.match_thresh == 0.80f &&
                      rp.observe_margin == 0.05f && rp.overlap_ioa == 0.0f && rp.overlap_covisible_sec == 0.5f,
                  "21f: ReIdPolicy defaults (min_hits %d, min_track %.2f, skip_border %d, match %.2f, margin %.2f, ioa %.2f, "
                  "covisible %.2f)", rp.min_hits, rp.min_track_sec, rp.skip_border, rp.match_thresh, rp.observe_margin,
                  rp.overlap_ioa, rp.overlap_covisible_sec);
            const graph::SpatioTemporalGraph::Params gp{};
            CHECK(gp.fall_aspect_fallen == 0.8f && gp.fall_window_sec == 1.0f,
                  "21f: fall defaults (fallen %.2f want 0.80, window %.2f want 1.00)", gp.fall_aspect_fallen,
                  gp.fall_window_sec);
        }

        // 21g warm-up 은 나이가 아니라 관측 누적 시간. 깜빡이는 정적 오검출(문간 옷)은 미관측인 채로 트랙이 살아 있어
        //     (max_missed_sec 2 s) 나이만 쌓인다. 프레임 0..5 검출 → 6..16 미검출(마지막 관측 뒤 1.2 s) → 17 부터 같은 자리.
        //     미검출 프레임도 빈 검출로 update 를 부른다(운영과 같음) → 직전 프레임 시각이 따라가 다시 잡힌 프레임 17 의
        //     간격은 공백 1.2 s 가 아니라 프레임 간격 0.1 s.
        {
            auto p = baseParams();
            p.reid.min_hits = 5;
            p.reid.min_track_sec = 1.5f;
            p.tracker.max_missed_sec = 2.0f;   // 1.2 s 공백에도 트랙 유지 (운영 기본)
            FakeExtractor ex;
            FakeGallery gal;
            graph::SpatioTemporalGraph g(kW, kH, p, &ex, &gal);
            int id0 = -1, id_back = -1, at = -1, at_track = -1;
            std::uint64_t age_back = 0, seen_back = 0, age_at = 0, seen_at = 0;
            long long calls_back = -1;
            for (int i = 0; i < 30; ++i) {
                std::vector<inference::Detection> d;
                if (i <= 5 || i >= 17) d.push_back(det(100, 100, 100, 250));
                const std::uint64_t ts = (i + 1) * kStep;
                const auto evs = g.update(d, ts, frame);
                if (i == 0) id0 = d[0].track_id;
                if (i == 17) id_back = d[0].track_id;
                for (const auto& e : evs)
                    if (at < 0 && e.type == EventType::UnknownDetected) {
                        at = i;
                        at_track = e.track_id;
                    }
                if (i == 17 || (i == at && seen_at == 0)) {
                    const auto it = g.tracker().tracks().find(id0);
                    if (it != g.tracker().tracks().end()) {
                        const std::uint64_t age = ts - it->second.first_seen_ns;
                        if (i == 17) {
                            age_back = age;
                            seen_back = it->second.seen_ns;
                            calls_back = g.reidStats().calls;
                        }
                        if (i == at) {
                            age_at = age;
                            seen_at = it->second.seen_ns;
                        }
                    }
                }
            }
            // 프레임 17: 얼린 박스와 IoU 1.0, 마지막 관측 뒤 1.2 s ≤ 2.0 s → 같은 트랙에 매칭
            CHECK(id0 >= 0 && id_back == id0, "21g: the track keeps its id across a 1.2 s gap (id %d -> %d)", id0, id_back);
            // 프레임 17: 나이 = (18 − 1) × 0.1 = 1.7 s ≥ 1.5 s (나이 기준이면 여기서 해석), 관측 = 프레임 1..5 의 0.5 s + 프레임 17 의 0.1 s
            CHECK(age_back == 1'700'000'000ULL && seen_back == 600'000'000ULL && calls_back == 0 && at != 17,
                  "21g: on re-acquisition age 1.7 s but observed 0.6 s -> no sample (age %llu ms, seen %llu ms, calls %lld, "
                  "resolved at %d)", static_cast<unsigned long long>(age_back / 1'000'000ULL),
                  static_cast<unsigned long long>(seen_back / 1'000'000ULL), calls_back, at);
            // 프레임 f ≥ 17 의 관측 = 0.6 + (f − 17) × 0.1 s → 1.5 s 가 되는 f = 26 에 첫 표본(samples 1 → 바로 해석). 그때 나이 2.6 s
            CHECK(at == 26 && at_track == id0 && seen_at == 1'500'000'000ULL && age_at == 2'600'000'000ULL &&
                      g.reidStats().calls == 1,
                  "21g: resolved when observed time reaches 1.5 s (frame %d want 26, seen %llu ms, age %llu ms, calls %lld)",
                  at, static_cast<unsigned long long>(seen_at / 1'000'000ULL),
                  static_cast<unsigned long long>(age_at / 1'000'000ULL), g.reidStats().calls);
        }
    }

    // ================= 22: 발생 시각(onset) =================
    void testOnsetTimes() {
        std::printf("[22] event time (STARTED = judged - dwell - lead, Fall = judged - window - lead, ENDED after loss)\n");
        // 시각이 판정보다 수 초 앞이라 0 에서 잘리지 않게 10 s 에서 시작한다
        constexpr std::uint64_t B = 100 * kStep;
        {   // 22a: 앉아 있음, dwell 0.5 s(+ lead 기본 0.5) → 판정 프레임 5, 시각 = 판정 − 1.0 s, episode_start = 구간 시작(프레임 0)
            auto p = baseParams();
            p.loiter_dwell_sec = 0.5f;
            CHECK(p.lead_loiter_sec == 0.5f && p.lead_fall_sec == 1.0f && p.lead_transit_depart_sec == 0.5f,
                  "22: lead defaults loiter %.2f fall %.2f transit_depart %.2f (want 0.5 / 1.0 / 0.5)", p.lead_loiter_sec,
                  p.lead_fall_sec, p.lead_transit_depart_sec);
            graph::SpatioTemporalGraph g(kW, kH, p);
            std::vector<Event> all;
            int a = -1;
            for (int i = 0; i < 10; ++i) {
                std::vector<inference::Detection> d{det(100, 100, 100, 250)};
                for (auto& e : g.update(d, B + (i + 1) * kStep)) all.push_back(std::move(e));
                a = d[0].track_id;
            }
            const Event* st = findLoiter(all, a, graph::LoiterPhase::Started);
            CHECK(st && st->judgedNs() == B + 6 * kStep && st->timestamp_ns == B + 6 * kStep - 1'000'000'000ULL,
                  "22a: STARTED judged on frame 5, stamped judged - (dwell + lead) (judged %lld ms, ts %lld ms)",
                  st ? static_cast<long long>(st->judgedNs() / 1'000'000ULL) : -1LL,
                  st ? static_cast<long long>(st->timestamp_ns / 1'000'000ULL) : -1LL);
            CHECK(st && std::get<graph::LoiteringData>(st->payload).episode_start_ns == B + kStep,
                  "22a: episode_start stays the real segment start (frame 0)");
        }
        for (const float lead : {0.0f, 2.0f}) {   // 22a': lead 를 바꾸면 시각만 그만큼 움직이고 판정 프레임은 그대로
            auto p = baseParams();
            p.loiter_dwell_sec = 0.5f;
            p.lead_loiter_sec = lead;
            graph::SpatioTemporalGraph g(kW, kH, p);
            std::vector<Event> all;
            int a = -1;
            for (int i = 0; i < 10; ++i) {
                std::vector<inference::Detection> d{det(100, 100, 100, 250)};
                for (auto& e : g.update(d, B + (i + 1) * kStep)) all.push_back(std::move(e));
                a = d[0].track_id;
            }
            const Event* st = findLoiter(all, a, graph::LoiterPhase::Started);
            const std::uint64_t want = B + 6 * kStep - static_cast<std::uint64_t>((0.5 + lead) * 1e9 + 0.5);
            CHECK(st && st->judgedNs() == B + 6 * kStep && st->timestamp_ns == want,
                  "22a': lead_loiter %.1f -> STARTED judged frame 5, stamped judged - %.1f s (ts %lld ms, want %lld ms)",
                  lead, 0.5 + lead, st ? static_cast<long long>(st->timestamp_ns / 1'000'000ULL) : -1LL,
                  static_cast<long long>(want / 1'000'000ULL));
        }
        {   // 22c: 직립(h/w 2.5) 6 프레임 → 프레임 6 숙임 → 프레임 7 넘어짐(0.5) = 판정. 시각 = 판정 − (window 1.0 + lead 1.0),
            //      transition(0.2 s)과 무관하게 고정
            auto p = baseParams();
            graph::SpatioTemporalGraph g(kW, kH, p);
            std::optional<Event> fall;
            for (int i = 0; i < 8; ++i) {
                const cv::Rect ab = i < 6 ? cv::Rect(100, 100, 100, 250)
                                          : (i == 6 ? cv::Rect(75, 180, 150, 180) : cv::Rect(40, 260, 220, 110));
                std::vector<inference::Detection> d{det(ab.x, ab.y, ab.width, ab.height)};
                for (auto& e : g.update(d, B + (i + 1) * kStep))
                    if (e.type == EventType::Fall && !fall) fall = std::move(e);
            }
            CHECK(fall && fall->judgedNs() == B + 8 * kStep && fall->timestamp_ns == B + 8 * kStep - 2'000'000'000ULL,
                  "22c: Fall stamped judged - 2.0 s (judged %lld ms, ts %lld ms, transition %.2f s)",
                  fall ? static_cast<long long>(fall->judgedNs() / 1'000'000ULL) : -1LL,
                  fall ? static_cast<long long>(fall->timestamp_ns / 1'000'000ULL) : -1LL,
                  fall ? std::get<graph::FallData>(fall->payload).transition_sec : -1.0f);
        }
        for (const float lead : {0.0f, 2.0f}) {   // 22c': lead_fall 0 → 판정 − window(1.0), 2 → 판정 − 3.0 s
            auto p = baseParams();
            p.lead_fall_sec = lead;
            graph::SpatioTemporalGraph g(kW, kH, p);
            std::optional<Event> fall;
            for (int i = 0; i < 8; ++i) {
                const cv::Rect ab = i < 6 ? cv::Rect(100, 100, 100, 250)
                                          : (i == 6 ? cv::Rect(75, 180, 150, 180) : cv::Rect(40, 260, 220, 110));
                std::vector<inference::Detection> d{det(ab.x, ab.y, ab.width, ab.height)};
                for (auto& e : g.update(d, B + (i + 1) * kStep))
                    if (e.type == EventType::Fall && !fall) fall = std::move(e);
            }
            const std::uint64_t want =
                B + 8 * kStep - static_cast<std::uint64_t>((p.fall_window_sec + lead) * 1e9 + 0.5);
            CHECK(fall && fall->judgedNs() == B + 8 * kStep && fall->timestamp_ns == want,
                  "22c': lead_fall %.1f -> Fall judged frame 7, stamped judged - %.1f s (ts %lld ms, want %lld ms)", lead,
                  p.fall_window_sec + lead, fall ? static_cast<long long>(fall->timestamp_ns / 1'000'000ULL) : -1LL,
                  static_cast<long long>(want / 1'000'000ULL));
        }
        {   // 22b: 프레임 0-9 x=640 에 앉음 → 40 px/프레임 왼쪽 경계까지 걸어가 사라짐. 떠남 확정(leave 5 s) 전에 소멸
            //      → 트랙 소멸 경로의 ENDED. 시각은 마지막 반경 내 관측이라 화면 이탈(L)보다 이르다.
            //      Re-ID 는 걸어 나가는 중(프레임 19, min_hits 20)에야 해석 → ENDED 는 반경 내 정체성(빈 값), ExitedFrame 은 해석된 id.
            auto p = baseParams();
            p.loiter_dwell_sec = 0.5f;
            p.loiter_leave_sec = 5.0f;
            p.reid.min_hits = 20;
            FakeExtractor fx;
            FakeGallery gal;
            const cv::Mat frame(kH, kW, CV_8UC3, cv::Scalar(0, 0, 0));
            graph::SpatioTemporalGraph g(kW, kH, p, &fx, &gal);
            std::vector<Event> all;
            int a = -1, L = -1, ax = 640;
            for (int i = 0; L < 0 || i <= L + 6; ++i) {
                const bool vis = L < 0;
                if (vis && i >= 10) ax = std::max(0, ax - 40);
                std::vector<inference::Detection> d;
                if (vis) d.push_back(det(ax, 400, 100, 250));
                for (auto& e : g.update(d, (i + 1) * kStep, frame)) all.push_back(std::move(e));
                if (vis) {
                    a = d[0].track_id;
                    if (ax == 0) L = i;
                }
            }
            const Event* en = findLoiter(all, a, graph::LoiterPhase::Ended);
            const Event* ex = nullptr;
            for (const auto& e : all)
                if (e.type == EventType::Transit && e.track_id == a &&
                    std::get<graph::TransitData>(e.payload).end == graph::TransitEnd::ExitedFrame) ex = &e;
            const int ef = en ? frameIndex(en->timestamp_ns) : -1;
            CHECK(en && ef >= 9 && ef <= L - 3,
                  "22b: ENDED after walking out is stamped at the last in-radius frame (ts %d, want 9..%d; exit L=%d)", ef,
                  L - 3, L);
            CHECK(en && std::fabs(std::get<graph::LoiteringData>(en->payload).dwell_sec - ef * 0.1f) < 0.051f,
                  "22b: ENDED dwell matches its time (dwell %.2f s, ts frame %d)",
                  en ? std::get<graph::LoiteringData>(en->payload).dwell_sec : -1.0f, ef);
            // 출발 = 앉은 자리의 마지막 반경 내 관측(프레임 10: 40 px) → 시각 = 1.1 − 0.5 = 0.6 s. ENDED(= 출발)보다 lead 만큼 앞
            CHECK(ex && frameIndex(ex->judgedNs()) == L && ex->timestamp_ns == 11 * kStep - 500'000'000ULL && en &&
                      ex->timestamp_ns + 500'000'000ULL == en->timestamp_ns,
                  "22b: ExitedFrame judged at the last observation (%d want %d), stamped at departure - 0.5 s (ts %lld ms, "
                  "want 600 = ENDED - 500)",
                  ex ? frameIndex(ex->judgedNs()) : -1, L, ex ? static_cast<long long>(ex->timestamp_ns / 1'000'000ULL) : -1LL);
            CHECK(en && ex && en->profile_id.empty() && !ex->profile_id.empty(),
                  "22b: ENDED keeps the in-radius identity (empty, got '%s'), ExitedFrame has the later one ('%s')",
                  en ? en->profile_id.c_str() : "-", ex ? ex->profile_id.c_str() : "-");
        }
    }

    // ---- [23] UnknownDetected 얼굴 사진 (post-freeze F) ----
    struct FakeFace : graph::IFaceScorer {
        std::vector<std::optional<float>> seq;   // 호출마다 차례로 (끝나면 마지막 값 반복)
        int calls = 0;
        int throw_at = -1;                       // 이 호출에서 예외
        std::optional<float> score(const cv::Mat&, const cv::Rect&) override {
            const int i = calls++;
            if (i == throw_at) throw std::runtime_error("fake face model error");
            if (seq.empty()) return std::nullopt;
            return seq[static_cast<std::size_t>(std::min<int>(i, static_cast<int>(seq.size()) - 1))];
        }
    };

    struct FaceRun {
        std::vector<std::pair<int, Event>> evs;   // (프레임 번호, 이벤트)
        int resolved_at = -1;
    };

    // 프레임 i: 픽셀 값 = i (keyframe 이 어느 프레임인지 확인용), ts = i × 100 ms. present_until 이후엔 사람 없음.
    FaceRun runFace(graph::SpatioTemporalGraph& g, int frames, int present_until, bool end_observation = false) {
        FaceRun r;
        constexpr std::uint64_t kMs = 1'000'000ULL;
        for (int i = 0; i < frames; ++i) {
            cv::Mat frame(480, 640, CV_8UC3, cv::Scalar(i % 256, 0, 0));
            std::vector<inference::Detection> d;
            if (i < present_until) d.push_back(det(100 + i, 100, 80, 240));   // x/100 = bucket 1 유지, 박스는 조금씩 이동
            auto evs = g.update(d, static_cast<std::uint64_t>(i + 1) * 100 * kMs, frame);
            if (r.resolved_at < 0 && g.reidStats().new_unknown > 0) r.resolved_at = i;
            for (auto& e : evs) r.evs.emplace_back(i, std::move(e));
        }
        if (end_observation)
            for (auto& e : g.endObservation()) r.evs.emplace_back(frames, std::move(e));
        return r;
    }

    const std::pair<int, Event>* findUnknown(const FaceRun& r) {
        for (const auto& pe : r.evs) if (pe.second.type == EventType::UnknownDetected) return &pe;
        return nullptr;
    }

    int pixel(const cv::Mat& m) { return m.empty() ? -1 : m.at<cv::Vec3b>(0, 0)[0]; }

    void testFacePhoto() {
        std::printf("[23] UnknownDetected face photo (immediate / wait for best / limit / track end / cut / error)\n");
        constexpr std::uint64_t kMs = 1'000'000ULL;
                {
            const graph::SpatioTemporalGraph::FacePhotoPolicy d{};
            CHECK(d.good == 0.8f && d.wait_sec == 30.0f && d.every_n == 3 && d.max_pending == 8,
                  "defaults: good 0.8 (replay-measured), wait 30 s (user decision), every 3 frames, 8 waiting");
        }
        {   // a) 채점기 없음 → 해석 프레임에 즉시, keyframe 은 graph 가 안 넣음
            FakeExtractor x; FakeGallery gal; graph::SpatioTemporalGraph g(640, 480, baseParams(), &x, &gal);
            const auto r = runFace(g, 5, 5);
            const auto* u = findUnknown(r);
            CHECK(u && u->first == r.resolved_at && u->second.keyframe.empty() &&
                      !std::get<graph::UnknownData>(u->second.payload).snapshot.empty(),
                  "a: no scorer -> UnknownDetected at the resolution frame %d (got %d), body crop, no graph keyframe",
                  r.resolved_at, u ? u->first : -1);
        }
        {   // b) 해석 순간 good → 즉시
            FakeExtractor x; FakeGallery gal; graph::SpatioTemporalGraph g(640, 480, baseParams(), &x, &gal); FakeFace f; f.seq = {0.8f};
            g.setFaceScorer(&f);
            const auto r = runFace(g, 5, 5);
            const auto* u = findUnknown(r);
            CHECK(u && u->first == r.resolved_at && u->second.keyframe.empty() && g.faceStats().immediate == 1 &&
                      g.pendingUnknowns() == 0,
                  "b: good face at resolution -> sent now (frame %d)", u ? u->first : -1);
        }
        {   // c) 낮음 → 기다림 → good 프레임에 보냄. 시각 = 해석 순간, judged/keyframe/box/crop = good 프레임
            FakeExtractor x; FakeGallery gal; graph::SpatioTemporalGraph g(640, 480, baseParams(), &x, &gal); FakeFace f;
            f.seq = {0.2f, 0.3f, 0.5f, 0.7f, 0.85f};   // 해석 1회 + 대기 중 every_n=1 채점
            graph::SpatioTemporalGraph::FacePhotoPolicy pol; pol.every_n = 1;
            g.setFaceScorer(&f, pol);
            const auto r = runFace(g, 12, 12);
            const auto* u = findUnknown(r);
            const int good_frame = r.resolved_at + 4;
            CHECK(u && u->first == good_frame, "c: sent at the good-face frame %d (got %d)", good_frame, u ? u->first : -1);
            if (u) {
                const auto& e = u->second;
                CHECK(e.timestamp_ns == static_cast<std::uint64_t>(r.resolved_at + 1) * 100 * kMs &&
                          e.judged_ns == static_cast<std::uint64_t>(good_frame + 1) * 100 * kMs,
                      "c: event time stays at resolution (as-of), judged = photo frame");
                CHECK(pixel(e.keyframe) == good_frame && e.box.x == 100 + good_frame &&
                          std::get<graph::UnknownData>(e.payload).snapshot.at<cv::Vec3b>(0, 0)[0] == good_frame,
                      "c: keyframe, box and crop all from the photo frame (keyframe %d, box.x %d)", pixel(e.keyframe),
                      e.box.x);
                CHECK(e.profile_id.rfind("unknown-", 0) == 0 && g.faceStats().sent_good == 1, "c: profile kept, sent_good");
            }
        }
        {   // d) 얼굴 끝내 없음 → 상한(1 s)에 해석 순간 몸 crop 으로
            FakeExtractor x; FakeGallery gal; graph::SpatioTemporalGraph g(640, 480, baseParams(), &x, &gal); FakeFace f;
            graph::SpatioTemporalGraph::FacePhotoPolicy pol; pol.every_n = 1; pol.wait_sec = 1.0f;
            g.setFaceScorer(&f, pol);
            const auto r = runFace(g, 20, 20);
            const auto* u = findUnknown(r);
            CHECK(u && u->first == r.resolved_at + 10 && pixel(u->second.keyframe) == r.resolved_at &&
                      g.faceStats().sent_timeout == 1 && g.faceStats().sent_no_face == 1,
                  "d: no face -> sent at the wait limit (frame %d, want %d) with the resolution frame (%d)",
                  u ? u->first : -1, r.resolved_at + 10, u ? pixel(u->second.keyframe) : -1);
        }
        {   // e) 최고 0.5 뒤 트랙 소멸 → 그 최고 사진으로
            FakeExtractor x; FakeGallery gal; graph::SpatioTemporalGraph g(640, 480, baseParams(), &x, &gal); FakeFace f;
            f.seq = {0.1f, 0.5f, 0.3f, 0.2f};
            graph::SpatioTemporalGraph::FacePhotoPolicy pol; pol.every_n = 1;
            g.setFaceScorer(&f, pol);
            const auto r = runFace(g, 15, 6);
            const auto* u = findUnknown(r);
            CHECK(u && u->first > 5 && pixel(u->second.keyframe) == r.resolved_at + 1 && g.faceStats().sent_lost == 1,
                  "e: track ended -> best photo (keyframe %d, want %d), sent at frame %d", u ? pixel(u->second.keyframe) : -1,
                  r.resolved_at + 1, u ? u->first : -1);
        }
        {   // f) 관측 단절(종료) → 그때까지의 최고로
            FakeExtractor x; FakeGallery gal; graph::SpatioTemporalGraph g(640, 480, baseParams(), &x, &gal); FakeFace f; f.seq = {0.1f, 0.4f};
            graph::SpatioTemporalGraph::FacePhotoPolicy pol; pol.every_n = 1;
            g.setFaceScorer(&f, pol);
            const auto r = runFace(g, 5, 5, true);
            const auto* u = findUnknown(r);
            CHECK(u && u->first == 5 && g.faceStats().sent_cut == 1 && g.pendingUnknowns() == 0,
                  "f: endObservation sends the waiting photo (frame %d)", u ? u->first : -1);
        }
        {   // g) 채점기 예외 → 끄고 대기분 즉시
            FakeExtractor x; FakeGallery gal; graph::SpatioTemporalGraph g(640, 480, baseParams(), &x, &gal); FakeFace f; f.seq = {0.1f}; f.throw_at = 1;
            graph::SpatioTemporalGraph::FacePhotoPolicy pol; pol.every_n = 1;
            g.setFaceScorer(&f, pol);
            const auto r = runFace(g, 6, 6);
            const auto* u = findUnknown(r);
            CHECK(u && u->first == r.resolved_at + 1 && g.faceStats().disabled_by_error && g.faceStats().sent_cut == 1,
                  "g: scorer error -> face photo off, waiting photo sent at once (frame %d)", u ? u->first : -1);
        }
        {   // h) every_n=3: 대기 중 3 프레임마다 채점
            FakeExtractor x; FakeGallery gal; graph::SpatioTemporalGraph g(640, 480, baseParams(), &x, &gal); FakeFace f;
            graph::SpatioTemporalGraph::FacePhotoPolicy pol; pol.every_n = 3; pol.wait_sec = 100.0f;
            g.setFaceScorer(&f, pol);
            const auto r = runFace(g, 1 + 9 + 1, 11);   // 해석 뒤 9..10 프레임
            const int waited = 10 - r.resolved_at;
            CHECK(f.calls - 1 >= waited / 3 && f.calls - 1 <= waited / 3 + 1,
                  "h: %d scorer calls for %d waiting frames (want 1 + %d..%d)", f.calls, waited, waited / 3, waited / 3 + 1);
        }
        {   // j) 트랙 파편화: 대기 중 옛 트랙이 사라지고 같은 프로필의 새 트랙이 있으면 대기를 옮긴다(즉시 보내지 않음)
            FakeExtractor x; FakeGallery gal; graph::SpatioTemporalGraph g(640, 480, baseParams(), &x, &gal); FakeFace f;
            f.seq = {std::nullopt};
            graph::SpatioTemporalGraph::FacePhotoPolicy pol; pol.every_n = 1; pol.wait_sec = 100.0f;
            g.setFaceScorer(&f, pol);
            int sent_at = -1, sent_trk = -1;
            for (int i = 0; i < 16; ++i) {
                if (i == 12) f.seq = {0.9f};
                cv::Mat frame(480, 640, CV_8UC3, cv::Scalar(i, 0, 0));
                std::vector<inference::Detection> d;
                if (i < 4) d.push_back(det(100, 100, 80, 240));     // 트랙 A
                else d.push_back(det(150, 300, 80, 170));           // 새 트랙 B (IoU 작음, 같은 bucket = 같은 사람)
                for (const auto& e : g.update(d, static_cast<std::uint64_t>(i + 1) * 100 * kMs, frame))
                    if (e.type == EventType::UnknownDetected) { sent_at = i; sent_trk = e.track_id; }
            }
            CHECK(g.faceStats().moved == 1 && g.faceStats().sent_lost == 0 && g.faceStats().sent_good == 1 && sent_at == 12,
                  "j: wait moved to the new track (moved %lld, lost %lld), sent on the good face at frame %d (trk %d)",
                  g.faceStats().moved, g.faceStats().sent_lost, sent_at, sent_trk);
        }
        {   // k) 한 프레임 채점 상한 2: 대기 3명, every_n 1 → 프레임마다 2회
            FakeExtractor x; FakeGallery gal; graph::SpatioTemporalGraph g(640, 480, baseParams(), &x, &gal); FakeFace f;
            graph::SpatioTemporalGraph::FacePhotoPolicy pol; pol.every_n = 1; pol.wait_sec = 100.0f;
            g.setFaceScorer(&f, pol);
            int max_per_frame = 0;
            for (int i = 0; i < 6; ++i) {
                cv::Mat frame(480, 640, CV_8UC3, cv::Scalar(i, 0, 0));
                std::vector<inference::Detection> d{det(100, 100, 80, 240), det(300, 100, 80, 240), det(500, 100, 80, 240)};
                const int before = f.calls;
                g.update(d, static_cast<std::uint64_t>(i + 1) * 100 * kMs, frame);
                if (i > 0) max_per_frame = std::max(max_per_frame, f.calls - before);
            }
            CHECK(g.pendingUnknowns() == 3 && max_per_frame == 2, "k: 3 waiting, at most %d scores per frame (want 2)",
                  max_per_frame);
        }
        {   // i) 대기 상한 1: 두 번째 Unknown 은 즉시 (overflow)
            FakeExtractor x; FakeGallery gal; graph::SpatioTemporalGraph g(640, 480, baseParams(), &x, &gal); FakeFace f;
            graph::SpatioTemporalGraph::FacePhotoPolicy pol; pol.max_pending = 1; pol.wait_sec = 100.0f;
            g.setFaceScorer(&f, pol);
            int unknowns = 0;
            for (int i = 0; i < 4; ++i) {
                cv::Mat frame(480, 640, CV_8UC3, cv::Scalar(i, 0, 0));
                std::vector<inference::Detection> d{det(100, 100, 80, 240), det(400, 100, 80, 240)};
                for (const auto& e : g.update(d, static_cast<std::uint64_t>(i + 1) * 100 * kMs, frame))
                    unknowns += e.type == EventType::UnknownDetected;
            }
            CHECK(unknowns == 1 && g.pendingUnknowns() == 1 && g.faceStats().sent_overflow == 1,
                  "i: max_pending 1 -> second unknown sent now (sent %d, waiting %zu)", unknowns, g.pendingUnknowns());
        }
    }

    // ---- [24] 서버 프로필 동기화: remapProfile / forgetProfile (post-freeze G) ----
    void testProfileSyncGraph() {
        std::printf("[24] profile sync in graph (remap to a registered id, forget -> re-identify, drop waiting photo, rebuild pair order)\n");
        constexpr std::uint64_t kMs = 1'000'000ULL;
        auto frameAt = [](int i) { return cv::Mat(480, 640, CV_8UC3, cv::Scalar(i % 256, 0, 0)); };
        {   // a) remap: 해석된 트랙 → 등록 id·known, 그 뒤 Loitering STARTED 가 등록 이름으로
            auto p = baseParams();
            p.loiter_dwell_sec = 1.0f;
            FakeExtractor x; FakeGallery gal; graph::SpatioTemporalGraph g(640, 480, p, &x, &gal);
            std::vector<Event> all;
            int i = 0;
            for (; i < 3; ++i) {
                std::vector<inference::Detection> d{det(100, 100, 80, 240)};
                for (auto& e : g.update(d, static_cast<std::uint64_t>(i + 1) * 100 * kMs, frameAt(i))) all.push_back(std::move(e));
            }
            std::string local;
            for (const auto& e : all) if (e.type == EventType::UnknownDetected) local = e.profile_id;
            const int renamed = g.remapProfile(local, "p-dad", true);
            std::string started_pid;
            bool started_known = false;
            for (; i < 40; ++i) {
                std::vector<inference::Detection> d{det(100, 100, 80, 240)};
                for (auto& e : g.update(d, static_cast<std::uint64_t>(i + 1) * 100 * kMs, frameAt(i)))
                    if (e.type == EventType::Loitering && started_pid.empty()) {
                        started_pid = e.profile_id;
                        started_known = e.profile_known;
                    }
            }
            const auto& tr = g.tracker().tracks();
            const bool track_renamed = !tr.empty() && tr.begin()->second.profile_id == "p-dad" &&
                                       tr.begin()->second.state == graph::TrackState::ResolvedKnown;
            CHECK(!local.empty() && renamed == 1 && track_renamed && started_pid == "p-dad" && started_known,
                  "a: remap %s -> p-dad renamed %d track(s); STARTED carries '%s' known %d", local.c_str(), renamed,
                  started_pid.c_str(), started_known);
            CHECK(g.remapProfile("unknown-none", "p-x", true) == 0 && g.remapProfile(local, local, true) == 0,
                  "a: remap of an absent id or to itself changes nothing");
        }
        {   // b) forget(2안): 그 트랙은 바로 다시 해석 → 새 unknown 과 UnknownDetected
            FakeExtractor x; FakeGallery gal; graph::SpatioTemporalGraph g(640, 480, baseParams(), &x, &gal);
            std::vector<std::string> unknown_ids;
            for (int i = 0; i < 8; ++i) {
                if (i == 4) {
                    const std::string first = unknown_ids.empty() ? std::string() : unknown_ids.front();
                    gal.by_bucket.clear();                 // 갤러리에서 지워짐(apply 가 remove)
                    CHECK(g.forgetProfile(first) == 1, "b: forget resets the live track");
                    const auto& t = g.tracker().tracks().begin()->second;
                    CHECK(t.profile_id.empty() && t.state == graph::TrackState::Pending && t.reid_samples == 0,
                          "b: track identity cleared (samples %d)", t.reid_samples);
                }
                std::vector<inference::Detection> d{det(100, 100, 80, 240)};
                for (const auto& e : g.update(d, static_cast<std::uint64_t>(i + 1) * 100 * kMs, frameAt(i)))
                    if (e.type == EventType::UnknownDetected) unknown_ids.push_back(e.profile_id);
            }
            CHECK(unknown_ids.size() == 2 && unknown_ids[0] != unknown_ids[1],
                  "b: deleted person on screen becomes a new unknown right away (%zu UnknownDetected)", unknown_ids.size());
        }
        {   // c) forget 은 얼굴 대기 중인 그 사람의 UnknownDetected 를 버린다(사진·임베딩 안 보냄)
            FakeExtractor x; FakeGallery gal; graph::SpatioTemporalGraph g(640, 480, baseParams(), &x, &gal); FakeFace f;
            graph::SpatioTemporalGraph::FacePhotoPolicy pol; pol.wait_sec = 100.0f;
            g.setFaceScorer(&f, pol);
            for (int i = 0; i < 3; ++i) {
                std::vector<inference::Detection> d{det(100, 100, 80, 240)};
                g.update(d, static_cast<std::uint64_t>(i + 1) * 100 * kMs, frameAt(i));
            }
            CHECK(g.pendingUnknowns() == 1, "c: one photo waiting");
            g.forgetProfile("unknown-1");
            auto ended = g.endObservation();
            int sent = 0;
            for (const auto& e : ended) sent += e.type == EventType::UnknownDetected && e.profile_id == "unknown-1";
            CHECK(g.pendingUnknowns() == 0 && sent == 0, "c: the deleted person's waiting photo is dropped, not sent");
        }
        {   // d) 대기 중 remap(unknown-1 → p-dad) 뒤 p-dad 삭제 → 그 대기 사진도 버림(리뷰 G2 nit)
            FakeExtractor x; FakeGallery gal; graph::SpatioTemporalGraph g(640, 480, baseParams(), &x, &gal); FakeFace f;
            graph::SpatioTemporalGraph::FacePhotoPolicy pol; pol.wait_sec = 100.0f;
            g.setFaceScorer(&f, pol);
            for (int i = 0; i < 3; ++i) {
                std::vector<inference::Detection> d{det(100, 100, 80, 240)};
                g.update(d, static_cast<std::uint64_t>(i + 1) * 100 * kMs, frameAt(i));
            }
            g.remapProfile("unknown-1", "p-dad", true);
            g.forgetProfile("p-dad");
            int sent = 0;
            for (const auto& e : g.endObservation()) sent += e.type == EventType::UnknownDetected;
            CHECK(g.pendingUnknowns() == 0 && sent == 0, "d: remap then delete still drops the waiting photo");
        }
        // e) 다시 만들기 쌍 Remove(p) → Upsert(p, merged_from=[u]) 를 실제 갤러리·적용 코드로: graph 에는 forget(p) 가 먼저,
        //    remap(u → p) 이 나중 → u 로 보이던 트랙은 p 로 남고(지워지지 않음), 보류 중인 Ended 도 p 로 나간다.
        //    순서가 반대(remap 뒤 forget)면 트랙 정체성이 지워지고 Ended 가 빈 id 로 나간다(리뷰 S1).
        auto runRebuild = [&](bool keep_order, std::int64_t rebuild_version, std::string& track_pid, bool& track_known, std::string& ended_pid,
                              bool& ended_known, std::string& local_id, std::vector<identity::SyncGraphOp>& ops) {
            auto p = baseParams();
            p.loiter_dwell_sec = 1.0f;
            FakeExtractor x;
            identity::InMemoryProfileGallery gal;
            graph::SpatioTemporalGraph g(1280, 720, p, &x, &gal);
            auto unit = [](int i) {
                std::vector<float> v(16, 0.0f);
                v[static_cast<std::size_t>(i)] = 1.0f;
                return v;
            };
            identity::SyncApplyState st;
            identity::SyncBatch b;
            b.camera_id = "cam-1";
            b.version = 1;
            identity::SyncChange reg;   // 등록 프로필 p-dad: 후보 2개(화면의 사람과 다른 방향)
            reg.upsert.profile_id = "p-dad";
            reg.upsert.display_name = "아빠";
            reg.upsert.sub_embeddings = {unit(14), unit(15)};
            b.changes = {reg};
            identity::applyGraphOps(g, identity::applyProfileChanges(gal, b, st, 16));
            // 3 s 머묾(Loitering STARTED) → 걸어 나감: 떠남 확정 뒤 Ended 가 보류된다(12e 와 같은 움직임)
            for (int i = 0; i < 45; ++i) {
                const int xx = i < 30 ? 100 : std::min(1000, 100 + 20 * (i - 29));
                std::vector<inference::Detection> d{det(xx, 100, 100, 250)};
                const cv::Mat frame(720, 1280, CV_8UC3, cv::Scalar(i % 256, 0, 0));
                for (const auto& e : g.update(d, static_cast<std::uint64_t>(i + 1) * 100 * kMs, frame))
                    if (e.type == EventType::UnknownDetected) local_id = e.profile_id;
            }
            identity::SyncChange rem, re;
            rem.remove = true;
            rem.upsert.profile_id = "p-dad";
            re.upsert.profile_id = "p-dad";
            re.upsert.display_name = "아빠";
            re.upsert.sub_embeddings = {unit(14)};
            re.upsert.merged_from = {local_id};
            // > 0: 서버가 rebuild_version 을 싣는 경로(쌍의 Remove 는 무시, Upsert 의 값이 저장값 0 과 달라 다시 만든다)
            rem.upsert.rebuild_version = re.upsert.rebuild_version = rebuild_version;
            b.version = 2;
            b.changes = {rem, re};
            const auto r = identity::applyProfileChanges(gal, b, st, 16);
            ops = r.graph_ops;
            if (keep_order) identity::applyGraphOps(g, r);
            else {   // 예전 순서(대조군): remaps 먼저, removed 나중
                for (const auto& rm : r.remaps) g.remapProfile(rm.first, rm.second, true);
                for (const auto& id : r.removed) g.forgetProfile(id);
            }
            const auto& tr = g.tracker().tracks();
            if (!tr.empty()) {
                track_pid = tr.begin()->second.profile_id;
                track_known = tr.begin()->second.state == graph::TrackState::ResolvedKnown;
            }
            int n = 0;
            for (const auto& e : g.endObservation())
                if (e.type == EventType::Loitering &&
                    std::get<graph::LoiteringData>(e.payload).phase == graph::LoiterPhase::Ended) {
                    ended_pid = e.profile_id;
                    ended_known = e.profile_known;
                    ++n;
                }
            return n;
        };
        {
            std::string track_pid, ended_pid = "?", local;
            bool track_known = false, ended_known = false;
            std::vector<identity::SyncGraphOp> ops;
            const int n = runRebuild(true, 0, track_pid, track_known, ended_pid, ended_known, local, ops);
            CHECK(!local.empty() && ops.size() == 2 && ops[0].forget && ops[0].id == "p-dad" && !ops[1].forget &&
                      ops[1].id == local && ops[1].to == "p-dad",
                  "e: rebuild pair gives forget(p-dad) then remap(%s -> p-dad) (%zu ops)", local.c_str(), ops.size());
            CHECK(track_pid == "p-dad" && track_known, "e: the absorbed unknown's live track stays bound to p-dad ('%s', known %d)",
                  track_pid.c_str(), track_known);
            CHECK(n == 1 && ended_pid == "p-dad" && ended_known, "e: the pending Ended keeps p-dad (n %d, '%s', known %d)", n,
                  ended_pid.c_str(), ended_known);
            std::string c_track = "?", c_ended = "?", c_local;
            bool c_tk = true, c_ek = true;
            std::vector<identity::SyncGraphOp> c_ops;
            runRebuild(false, 0, c_track, c_tk, c_ended, c_ek, c_local, c_ops);
            CHECK(c_track.empty() && c_ended.empty(),
                  "e control: remaps-then-removed would clear the track and the pending Ended ('%s', '%s')", c_track.c_str(),
                  c_ended.c_str());
        }
        {   // f) 같은 장면을 rebuild_version 경로로(쌍의 Remove 는 무시, Upsert 가 다시 만든다): graph 순서·결과가 같다
            std::string track_pid, ended_pid = "?", local;
            bool track_known = false, ended_known = false;
            std::vector<identity::SyncGraphOp> ops;
            const int n = runRebuild(true, 5, track_pid, track_known, ended_pid, ended_known, local, ops);
            CHECK(ops.size() == 2 && ops[0].forget && ops[0].id == "p-dad" && !ops[1].forget && ops[1].id == local &&
                      ops[1].to == "p-dad",
                  "f: a rebuild by rebuild_version gives forget(p-dad) then remap(%s -> p-dad) (%zu ops)", local.c_str(),
                  ops.size());
            CHECK(track_pid == "p-dad" && track_known && n == 1 && ended_pid == "p-dad" && ended_known,
                  "f: live track and pending Ended stay p-dad ('%s' known %d, Ended '%s' known %d)", track_pid.c_str(),
                  track_known, ended_pid.c_str(), ended_known);
        }
        {   // g) 다시 만든 p 에 묶여 있던 화면 안 트랙: 정체성을 지우고 새 p 와 다시 맞춰 본다 → 뺀 후보였던 사람은 새 unknown
            FakeExtractor x;
            identity::InMemoryProfileGallery gal;
            graph::SpatioTemporalGraph g(640, 480, baseParams(), &x, &gal);
            auto unit = [](int i) {
                std::vector<float> v(16, 0.0f);
                v[static_cast<std::size_t>(i)] = 1.0f;
                return v;
            };
            identity::SyncApplyState st;
            identity::SyncBatch b;
            b.camera_id = "cam-1";
            b.version = 1;
            identity::SyncChange reg;   // p-dad 의 후보 둘: 화면의 사람(방향 1 = 박스 x 100)과 다른 사람(방향 14)
            reg.upsert.profile_id = "p-dad";
            reg.upsert.display_name = "아빠";
            reg.upsert.sub_embeddings = {unit(1), unit(14)};
            b.changes = {reg};
            identity::applyGraphOps(g, identity::applyProfileChanges(gal, b, st, 16));
            std::vector<std::string> unknowns;
            std::string before;
            for (int i = 0; i < 10; ++i) {
                if (i == 5) {
                    before = g.tracker().tracks().begin()->second.profile_id;
                    identity::SyncChange re = reg;   // 화면의 사람(방향 1)을 뺀다
                    re.upsert.rebuild_version = 7;
                    re.upsert.sub_embeddings = {unit(14)};
                    b.version = 2;
                    b.changes = {re};
                    const auto r = identity::applyProfileChanges(gal, b, st, 16);
                    identity::applyGraphOps(g, r);
                    const auto& t = g.tracker().tracks().begin()->second;
                    CHECK(before == "p-dad" && r.rebuilt == 1 && t.profile_id.empty() && t.state == graph::TrackState::Pending,
                          "g: the track bound to the rebuilt profile loses its identity (was '%s', now '%s')", before.c_str(),
                          t.profile_id.c_str());
                }
                std::vector<inference::Detection> d{det(100, 100, 80, 240)};
                for (const auto& e : g.update(d, static_cast<std::uint64_t>(i + 1) * 100 * kMs, frameAt(i)))
                    if (e.type == EventType::UnknownDetected) unknowns.push_back(e.profile_id);
            }
            const auto& t = g.tracker().tracks().begin()->second;
            CHECK(unknowns.size() == 1 && t.profile_id == unknowns[0] && t.state == graph::TrackState::ResolvedUnknown &&
                      gal.has("p-dad"),
                  "g: the removed candidate is re-identified as a new unknown, not p-dad (%zu UnknownDetected, track '%s')",
                  unknowns.size(), t.profile_id.c_str());
        }
    }

    // ---- [26] UnknownDetected 장면 (post-freeze F, UnknownData.scene_jpeg) ----
    // runFace 의 프레임은 640x480, 픽셀 값 = 프레임 번호 → 장면이 어느 프레임인지 픽셀로 확인한다.
    void testUnknownScene() {
        std::printf("[26] UnknownDetected scene (same frame as the photo, downscaled like the clip keyframe)\n");
        constexpr std::uint64_t kMs = 1'000'000ULL;
        constexpr int kMaxW = 320, kMaxH = 240;   // 시험용 "클립 해상도" → 640x480 의 절반
        auto frameAt = [](int i) { return cv::Mat(480, 640, CV_8UC3, cv::Scalar(i % 256, 0, 0)); };
        auto tsAt = [&](int i) { return static_cast<std::uint64_t>(i + 1) * 100 * kMs; };
        auto sceneOf = [](const Event& e) -> const cv::Mat& { return std::get<graph::UnknownData>(e.payload).scene; };
        auto cropPixel = [](const Event& e) { return pixel(std::get<graph::UnknownData>(e.payload).snapshot); };

        {   // a) 채점기 없음: 해석 프레임에서 즉시 → 장면 = 그 프레임. 클립 대상이 아니면 keyframe 은 비어 있다
            FakeExtractor x; FakeGallery gal; graph::SpatioTemporalGraph g(640, 480, baseParams(), &x, &gal);
            const auto r = runFace(g, 5, 5);
            const auto* u = findUnknown(r);
            CHECK(u != nullptr, "a: UnknownDetected");
            if (u) {
                Event e = u->second;
                CHECK(sceneOf(e).empty(), "a: graph itself does not fill the scene");
                transmit::attachEventFrames(e, frameAt(u->first), tsAt(u->first), false, kMaxW, kMaxH);
                CHECK(pixel(sceneOf(e)) == r.resolved_at && cropPixel(e) == r.resolved_at && sceneOf(e).cols == kMaxW &&
                          sceneOf(e).rows == kMaxH,
                      "a: scene = resolution frame %d (got %d), %dx%d", r.resolved_at, pixel(sceneOf(e)), sceneOf(e).cols,
                      sceneOf(e).rows);
                CHECK(e.keyframe.empty() && e.frame_width == 640 && e.frame_height == 480,
                      "a: not a clip event -> no keyframe, frame size = original %dx%d", e.frame_width, e.frame_height);
                Event c = u->second;   // 클립 대상이면 keyframe 과 장면이 같은 버퍼(복사·인코딩 1회)
                transmit::attachEventFrames(c, frameAt(u->first), tsAt(u->first), true, kMaxW, kMaxH);
                CHECK(!c.keyframe.empty() && c.keyframe.data == sceneOf(c).data, "a: clip event -> keyframe shares the scene buffer");
            }
        }
        {   // b) 얼굴 대기: 최고 사진 = 해석 + 1 프레임, 보낸 것은 트랙이 사라진 뒤 → 장면은 사진 프레임(지금 프레임 아님)
            FakeExtractor x; FakeGallery gal; graph::SpatioTemporalGraph g(640, 480, baseParams(), &x, &gal); FakeFace f;
            f.seq = {0.1f, 0.5f, 0.3f, 0.2f};
            graph::SpatioTemporalGraph::FacePhotoPolicy pol; pol.every_n = 1;
            g.setFaceScorer(&f, pol);
            const auto r = runFace(g, 15, 6);
            const auto* u = findUnknown(r);
            CHECK(u && u->first > r.resolved_at + 1, "b: sent after the photo frame (frame %d)", u ? u->first : -1);
            if (u) {
                Event e = u->second;
                const int photo = r.resolved_at + 1;
                transmit::attachEventFrames(e, frameAt(u->first), tsAt(u->first), false, kMaxW, kMaxH);
                CHECK(pixel(sceneOf(e)) == photo && cropPixel(e) == photo && e.box.x == 100 + photo && e.judged_ns == tsAt(photo),
                      "b: scene, crop, box and judged time all from the photo frame %d (scene %d, crop %d, sent at %d)", photo,
                      pixel(sceneOf(e)), cropPixel(e), u->first);
                CHECK(sceneOf(e).cols == kMaxW && sceneOf(e).rows == kMaxH && e.keyframe.empty() && e.frame_width == 640,
                      "b: downscaled %dx%d, original-size frame released", sceneOf(e).cols, sceneOf(e).rows);
            }
        }
        {   // b2) 대기 중 더 좋은 프레임으로 여러 번 바뀌어도 마지막 최고 프레임을 따른다(good 에 닿아 보냄)
            FakeExtractor x; FakeGallery gal; graph::SpatioTemporalGraph g(640, 480, baseParams(), &x, &gal); FakeFace f;
            f.seq = {0.2f, 0.3f, 0.5f, 0.7f, 0.85f};
            graph::SpatioTemporalGraph::FacePhotoPolicy pol; pol.every_n = 1;
            g.setFaceScorer(&f, pol);
            const auto r = runFace(g, 12, 12);
            const auto* u = findUnknown(r);
            const int good_frame = r.resolved_at + 4;
            CHECK(u && u->first == good_frame, "b2: sent at the good-face frame");
            if (u) {
                Event e = u->second;
                transmit::attachEventFrames(e, frameAt(u->first), tsAt(u->first), true, kMaxW, kMaxH);
                CHECK(pixel(sceneOf(e)) == good_frame && cropPixel(e) == good_frame && e.keyframe.data == sceneOf(e).data,
                      "b2: scene follows the last best frame %d (got %d)", good_frame, pixel(sceneOf(e)));
            }
        }
        {   // c) 관측 단절(endObservation): 지금 프레임이 없어도 대기 중이던 사진 프레임으로
            FakeExtractor x; FakeGallery gal; graph::SpatioTemporalGraph g(640, 480, baseParams(), &x, &gal); FakeFace f; f.seq = {0.1f, 0.4f};
            graph::SpatioTemporalGraph::FacePhotoPolicy pol; pol.every_n = 1;
            g.setFaceScorer(&f, pol);
            const auto r = runFace(g, 5, 5, true);
            const auto* u = findUnknown(r);
            CHECK(u != nullptr, "c: UnknownDetected at endObservation");
            if (u) {
                Event e = u->second;
                transmit::attachEventFrames(e, cv::Mat(), 0, false, kMaxW, kMaxH);
                CHECK(!sceneOf(e).empty() && pixel(sceneOf(e)) == cropPixel(e) && e.frame_width == 640,
                      "c: input cut -> scene = waiting photo frame (scene %d, crop %d)", pixel(sceneOf(e)), cropPixel(e));
            }
        }
        {   // d) 프레임 없음 → 빈 값(이벤트는 그대로)
            graph::UnknownData d; d.profile_id = "unknown-x";
            Event e = Event::unknown(1, 0, cv::Rect(1, 2, 3, 4), tsAt(3), std::move(d));
            transmit::attachEventFrames(e, cv::Mat(), 0, true, kMaxW, kMaxH);
            CHECK(sceneOf(e).empty() && e.keyframe.empty() && e.frame_width == 0, "d: no frame at all -> empty scene, size unknown");
            Event late = e;   // 지금 프레임이 판정 프레임이 아니면(방어) 엉뚱한 화면을 싣지 않는다
            transmit::attachEventFrames(late, frameAt(9), tsAt(9), true, kMaxW, kMaxH);
            CHECK(sceneOf(late).empty() && late.keyframe.empty() && late.frame_width == 640,
                  "d: current frame is not the judged frame -> empty scene");
            Event bad = e;    // 축소 한계가 잘못됨 → 빈 값
            transmit::attachEventFrames(bad, frameAt(3), tsAt(3), true, 0, 0);
            CHECK(sceneOf(bad).empty() && bad.keyframe.empty(), "d: invalid downscale size -> empty scene");
        }
        {   // e) 다른 이벤트: 예전 규칙 그대로(클립 대상 + 이 프레임에서 판정됐을 때만 대표 이미지)
            Event l = Event::loitering(7, 0, cv::Rect(1, 2, 3, 4), tsAt(4), graph::LoiteringData{});
            Event a = l, b = l, c = l;
            transmit::attachEventFrames(a, frameAt(4), tsAt(4), true, kMaxW, kMaxH);
            transmit::attachEventFrames(b, frameAt(4), tsAt(4), false, kMaxW, kMaxH);
            transmit::attachEventFrames(c, frameAt(6), tsAt(6), true, kMaxW, kMaxH);
            CHECK(pixel(a.keyframe) == 4 && a.keyframe.cols == kMaxW && a.frame_width == 640, "e: clip event -> downscaled keyframe");
            CHECK(b.keyframe.empty() && b.frame_width == 640, "e: not a clip event -> no keyframe");
            CHECK(c.keyframe.empty() && c.frame_width == 640, "e: judged on an earlier frame -> no keyframe");
            cv::Mat small_frame(100, 200, CV_8UC3, cv::Scalar(9, 0, 0));   // 클립 해상도보다 작으면 키우지 않는다(새 버퍼)
            const cv::Mat same = transmit::downscaleToFit(small_frame, kMaxW, kMaxH);
            CHECK(same.cols == 200 && same.rows == 100 && same.data != small_frame.data, "e: never upscaled, separate buffer");
        }
        {   // 인코딩: 실패(JPEG 이 못 받는 2채널)·빈 입력은 빈 문자열, 던지지 않는다
            const cv::Mat two_ch(36, 64, CV_8UC2, cv::Scalar(1, 2));
            CHECK(transmit::encodeFrameJpeg(two_ch, "scene_check").empty() && transmit::encodeFrameJpeg(cv::Mat(), "scene_check").empty(),
                  "encode failure / empty input -> empty JPEG, no throw");
            const std::string ok = transmit::encodeFrameJpeg(frameAt(5), "scene_check");
            CHECK(ok.size() > 2 && static_cast<unsigned char>(ok[0]) == 0xFF && static_cast<unsigned char>(ok[1]) == 0xD8,
                  "valid frame -> JPEG (%zu bytes)", ok.size());
        }
        {   // j) 축소가 예외를 던져도(INTER_AREA 가 못 받는 32S 프레임) 던지지 않는다: 장면·대표 이미지를 비우고 이벤트는 그대로.
            //    계측: 프레임 없음 / 축소 실패를 따로 센다
            transmit::SceneCounters sc;
            Event e = Event::unknown(3, 0, cv::Rect(10, 10, 20, 40), tsAt(2), graph::UnknownData{});
            const cv::Mat bad(480, 640, CV_32SC3, cv::Scalar(1, 2, 3));
            bool threw = false;
            const auto prev_level = spdlog::get_level();
            spdlog::set_level(spdlog::level::off);
            const auto prev_handler = cv::redirectError([](int, const char*, const char*, const char*, int, void*) { return 0; });
            try { transmit::attachEventFrames(e, bad, tsAt(2), true, kMaxW, kMaxH, &sc); } catch (...) { threw = true; }
            cv::redirectError(prev_handler);
            spdlog::set_level(prev_level);
            CHECK(!threw && sceneOf(e).empty() && e.keyframe.empty() && e.frame_width == 640 && sc.frame_failed == 1 &&
                      sc.no_frame == 0,
                  "j: downscale exception -> no throw, scene and keyframe empty, counted as frame_failed (%llu)",
                  (unsigned long long)sc.frame_failed.load());
            Event n = Event::unknown(3, 0, cv::Rect(10, 10, 20, 40), tsAt(2), graph::UnknownData{});
            transmit::attachEventFrames(n, cv::Mat(), 0, true, kMaxW, kMaxH, &sc);       // 프레임 없음
            Event late = Event::unknown(3, 0, cv::Rect(10, 10, 20, 40), tsAt(2), graph::UnknownData{});
            transmit::attachEventFrames(late, frameAt(5), tsAt(5), true, kMaxW, kMaxH, &sc);   // 판정 프레임이 지금 프레임이 아님
            Event ok = Event::unknown(3, 0, cv::Rect(10, 10, 20, 40), tsAt(5), graph::UnknownData{});
            transmit::attachEventFrames(ok, frameAt(5), tsAt(5), true, kMaxW, kMaxH, &sc);
            Event l = Event::loitering(7, 0, cv::Rect(1, 2, 3, 4), tsAt(4), graph::LoiteringData{});
            transmit::attachEventFrames(l, cv::Mat(), 0, true, kMaxW, kMaxH, &sc);       // 다른 종류는 세지 않는다
            CHECK(sc.no_frame == 2 && sc.frame_failed == 1 && !sceneOf(ok).empty(),
                  "j: scene-missing counters: no_frame %llu (want 2), frame_failed %llu (want 1), other types not counted",
                  (unsigned long long)sc.no_frame.load(), (unsigned long long)sc.frame_failed.load());
        }
#ifdef USE_GRPC
        {   // f) 매퍼: scene → scene_jpeg (사진 프레임, 축소 크기), 실패는 비우고 이벤트는 나간다, 크기 상한 없음
            FakeExtractor x; FakeGallery gal; graph::SpatioTemporalGraph g(640, 480, baseParams(), &x, &gal); FakeFace f;
            f.seq = {0.1f, 0.5f, 0.3f, 0.2f};
            graph::SpatioTemporalGraph::FacePhotoPolicy pol; pol.every_n = 1;
            g.setFaceScorer(&f, pol);
            const auto r = runFace(g, 15, 6);
            const auto* u = findUnknown(r);
            CHECK(u != nullptr, "f: UnknownDetected");
            if (u) {
                const int photo = r.resolved_at + 1;
                Event e = u->second;
                transmit::attachEventFrames(e, frameAt(u->first), tsAt(u->first), false, kMaxW, kMaxH);
                transmit::EventStamp st{"cam-1-1700000000000-9", 1700000000123LL, "cam-1-1700000000000"};
                std::string memo = "stale";
                edge::event::v1::EventDTO dto;
                CHECK(dto.ParseFromString(transmit::encode(e, "cam-1", st, &memo)) && dto.has_unknown(), "f: parse");
                const std::string& sj = dto.unknown().scene_jpeg();
                const std::vector<unsigned char> raw(sj.begin(), sj.end());
                const cv::Mat dec = raw.empty() ? cv::Mat() : cv::imdecode(raw, cv::IMREAD_COLOR);
                CHECK(!dec.empty() && dec.cols == kMaxW && dec.rows == kMaxH && std::abs(pixel(dec) - photo) <= 2,
                      "f: scene_jpeg decodes to the photo frame %d at %dx%d (got %d, %dx%d, %zu bytes)", photo, kMaxW, kMaxH,
                      pixel(dec), dec.cols, dec.rows, sj.size());
                CHECK(!dto.unknown().snapshot_jpeg().empty() && dto.frame_width() == 640 && dto.frame_height() == 480 &&
                          dto.box().x() == 100 + photo,
                      "f: snapshot, box and original frame size go with it (box.x %d)", dto.box().x());
                CHECK(memo == sj, "f: encode() hands back the same scene JPEG (keyframe reuse)");
                CHECK(transmit::encode(e, "cam-1", st) == transmit::encode(e, "cam-1", st, &memo), "f: bytes do not depend on the out param");

                Event none = u->second;   // 프레임 없음 → scene_jpeg 없음(구 엣지와 같은 wire)
                std::get<graph::UnknownData>(none.payload).scene.release();
                none.keyframe.release();
                memo = "stale";
                CHECK(dto.ParseFromString(transmit::encode(none, "cam-1", st, &memo)) && dto.unknown().scene_jpeg().empty() &&
                          memo.empty() && !dto.unknown().snapshot_jpeg().empty(),
                      "f: no scene frame -> scene_jpeg empty, snapshot still sent");

                Event bad = e;            // 인코딩 실패 → 비움, 이벤트는 나간다
                std::get<graph::UnknownData>(bad.payload).scene = cv::Mat(36, 64, CV_8UC2, cv::Scalar(1, 2));
                std::string bytes;
                bool threw = false;
                try { bytes = transmit::encode(bad, "cam-1", st); } catch (const std::exception&) { threw = true; }
                CHECK(!threw && dto.ParseFromString(bytes) && dto.unknown().scene_jpeg().empty() &&
                          !dto.unknown().snapshot_jpeg().empty() && dto.unknown().profile_id() == e.profile_id,
                      "f: scene encode failure -> event still encoded, scene_jpeg empty");

                Event big = e;            // 크기 상한 없음: 잡음 1920x1080(JPEG 1 MB 초과)도 그대로 실린다
                cv::Mat noise(1080, 1920, CV_8UC3);
                cv::randu(noise, cv::Scalar::all(0), cv::Scalar::all(255));
                const std::size_t noise_bytes = transmit::encodeFrameJpeg(noise, "scene_check").size();
                std::get<graph::UnknownData>(big.payload).scene = noise;
                memo = "stale";
                const std::string big_bytes = transmit::encode(big, "cam-1", st, &memo);
                CHECK(noise_bytes > 1024 * 1024 && dto.ParseFromString(big_bytes) &&
                          dto.unknown().scene_jpeg().size() == noise_bytes && memo == dto.unknown().scene_jpeg() &&
                          !dto.unknown().snapshot_jpeg().empty() && big_bytes.size() > noise_bytes,
                      "f: no size cap: a %zu-byte scene is sent whole (event %zu bytes)", noise_bytes, big_bytes.size());

                Event l = Event::loitering(7, 0, cv::Rect(1, 2, 3, 4), tsAt(4), graph::LoiteringData{});
                memo = "stale";
                const std::string l_bytes = transmit::encode(l, "cam-1", st, &memo);
                CHECK(memo.empty(), "f: other event types hand back no scene");

                // i) include_scene = false(outbox 가 밀림): 장면만 빠지고 나머지는 같은 레코드
                memo = "stale";
                const std::string skipped = transmit::encode(e, "cam-1", st, &memo, false);
                CHECK(dto.ParseFromString(skipped) && dto.unknown().scene_jpeg().empty() && memo.empty() &&
                          !dto.unknown().snapshot_jpeg().empty() &&
                          skipped == transmit::stripSceneForDeadLetter(transmit::encode(e, "cam-1", st)),
                      "i: include_scene=false -> no scene_jpeg, nothing handed back, the rest identical (%zu bytes)",
                      skipped.size());

                // h) dead-letter 용 사본: 장면만 빠지고 나머지는 그대로. 장면이 없는 레코드·깨진 bytes 는 바이트 단위로 같다
                const std::string with_scene = transmit::encode(e, "cam-1", st);
                const std::string stripped = transmit::stripSceneForDeadLetter(with_scene);
                edge::event::v1::EventDTO full, cut;
                CHECK(full.ParseFromString(with_scene) && cut.ParseFromString(stripped) && !full.unknown().scene_jpeg().empty() &&
                          cut.unknown().scene_jpeg().empty() && !cut.unknown().snapshot_jpeg().empty() &&
                          cut.unknown().snapshot_jpeg() == full.unknown().snapshot_jpeg(),
                      "h: dead-letter copy has no scene_jpeg and the same snapshot (%zu -> %zu bytes)", with_scene.size(),
                      stripped.size());
                full.mutable_unknown()->clear_scene_jpeg();
                CHECK(cut.SerializeAsString() == full.SerializeAsString() && cut.event_id() == st.event_id &&
                          cut.unknown().embedding_size() == full.unknown().embedding_size(),
                      "h: every other field is unchanged");
                const std::string no_scene = transmit::encode(none, "cam-1", st);
                const std::string junk = "\xff\xff\xffnot a proto";
                CHECK(transmit::stripSceneForDeadLetter(l_bytes) == l_bytes &&
                          transmit::stripSceneForDeadLetter(no_scene) == no_scene &&
                          transmit::stripSceneForDeadLetter(junk) == junk && transmit::stripSceneForDeadLetter("").empty(),
                      "h: non-Unknown, scene-less Unknown and unparseable records pass through byte-identical");
                CHECK(transmit::stripSceneForDeadLetter(stripped) == stripped, "h: stripping twice changes nothing");
            }
        }
#endif
        {   // g) 비용 측정(출력만, 단언 없음): 합성 1280x720 → 640x360 축소 + JPEG. 이미지는 메모리에서만.
            auto measure = [](const char* name, const cv::Mat& frame) {
                constexpr int kN = 60;
                double sum_ds = 0, sum_enc = 0, max_ds = 0, max_enc = 0;
                std::size_t bytes = 0;
                for (int i = 0; i < kN + 5; ++i) {
                    const auto t0 = std::chrono::steady_clock::now();
                    const cv::Mat small = transmit::downscaleToFit(frame, 640, 360);
                    const auto t1 = std::chrono::steady_clock::now();
                    const std::string jpg = transmit::encodeFrameJpeg(small, "scene_check");
                    const auto t2 = std::chrono::steady_clock::now();
                    if (i < 5) continue;   // 준비 구간 제외
                    const double ds = std::chrono::duration<double, std::milli>(t1 - t0).count();
                    const double en = std::chrono::duration<double, std::milli>(t2 - t1).count();
                    sum_ds += ds; sum_enc += en; max_ds = std::max(max_ds, ds); max_enc = std::max(max_enc, en);
                    bytes = jpg.size();
                }
                std::printf("  [measure] %-22s 1280x720 -> 640x360: downscale mean %.2f ms max %.2f ms | JPEG q%d mean %.2f ms "
                            "max %.2f ms | %zu bytes (n=%d)\n", name, sum_ds / kN, max_ds, transmit::kFrameJpegQuality,
                            sum_enc / kN, max_enc, bytes, kN);
            };
            cv::Mat smooth(720, 1280, CV_8UC3);   // 완만한 밝기 변화 + 도형 + 약한 잡음(실내 화면에 가까운 쪽)
            for (int y = 0; y < smooth.rows; ++y)
                for (int xx = 0; xx < smooth.cols; ++xx)
                    smooth.at<cv::Vec3b>(y, xx) = cv::Vec3b(static_cast<uchar>(xx * 255 / smooth.cols),
                                                            static_cast<uchar>(y * 255 / smooth.rows),
                                                            static_cast<uchar>((xx + y) % 256));
            for (int k = 0; k < 40; ++k)
                cv::rectangle(smooth, cv::Rect(30 * k % 1200, 17 * k % 650, 60 + k, 50 + k), cv::Scalar(k * 6, 255 - k * 5, k * 3),
                              k % 3 == 0 ? cv::FILLED : 3);
            cv::Mat grain(smooth.size(), smooth.type());
            cv::randn(grain, cv::Scalar::all(0), cv::Scalar::all(6));
            cv::add(smooth, grain, smooth, cv::noArray(), CV_8UC3);
            cv::Mat noise(720, 1280, CV_8UC3);    // 균일 잡음 = 크기 최악
            cv::randu(noise, cv::Scalar::all(0), cv::Scalar::all(255));
            measure("gradient+shapes+grain", smooth);
            measure("uniform noise (worst)", noise);
        }
    }

    // ================= 27: ExitedFrame 으로 치는 변 (GRAPH_EXIT_EDGES=lr|all) =================
    // A 의 박스는 항상 위·아래 변에 닿아 있다(y 0, h 720 — 문간 카메라의 서 있는 사람).
    // x 600 에 정착(입장 구간) → 40 px 씩 x_end 까지 걷고 → 사라진다.
    struct ExitEdgeRun {
        int exited = 0, settled = 0, started = 0, ended = 0;
    };
    ExitEdgeRun runExitEdge(bool lr, int x_end, float dwell_sec = 1000.0f) {
        auto p = baseParams();
        p.exit_edges_lr = lr;
        p.loiter_dwell_sec = dwell_sec;
        graph::SpatioTemporalGraph g(kW, kH, p);
        ExitEdgeRun r;
        int ax = 600;
        const int dir = x_end < ax ? -1 : 1;
        bool gone = false;
        int after = 0;
        for (int i = 0; after < 8; ++i) {
            std::vector<inference::Detection> d;
            if (!gone) {
                if (i >= 8 && ax != x_end) ax = dir < 0 ? std::max(x_end, ax - 40) : std::min(x_end, ax + 40);
                d.push_back(det(ax, 0, 100, kH));
            } else {
                ++after;
            }
            for (auto& e : g.update(d, (i + 1) * kStep)) {
                if (e.type == EventType::Transit) {
                    const auto end = std::get<graph::TransitData>(e.payload).end;
                    ++(end == graph::TransitEnd::ExitedFrame ? r.exited : r.settled);
                } else if (e.type == EventType::Loitering) {
                    ++(std::get<graph::LoiteringData>(e.payload).phase == graph::LoiterPhase::Started ? r.started : r.ended);
                }
            }
            if (!gone && ax == x_end && i >= 8) gone = true;   // x_end 에서 한 프레임 관측한 뒤 사라짐
        }
        return r;
    }

    void testExitEdges() {
        std::printf("[27] ExitedFrame only at the left/right edges (GRAPH_EXIT_EDGES)\n");
        CHECK(graph::SpatioTemporalGraph::Params{}.exit_edges_lr, "27d: default is lr");
        {   // a) 화면 가운데(x 300)에서 소멸: 박스는 위·아래 변에 닿아 있다
            const ExitEdgeRun lr = runExitEdge(true, 300), all = runExitEdge(false, 300);
            CHECK(lr.exited == 0, "27a: lr — lost touching only top/bottom -> no ExitedFrame (%d)", lr.exited);
            CHECK(all.exited == 1, "27a: all — same loss is ExitedFrame as before (%d)", all.exited);
        }
        {   // b) 왼쪽 변(x 0)·오른쪽 변(x + w = 1280)에서 소멸
            const ExitEdgeRun l_lr = runExitEdge(true, 0), l_all = runExitEdge(false, 0);
            const ExitEdgeRun r_lr = runExitEdge(true, kW - 100), r_all = runExitEdge(false, kW - 100);
            CHECK(l_lr.exited == 1 && l_all.exited == 1, "27b: left edge -> ExitedFrame in both modes (lr %d, all %d)",
                  l_lr.exited, l_all.exited);
            CHECK(r_lr.exited == 1 && r_all.exited == 1, "27b: right edge -> ExitedFrame in both modes (lr %d, all %d)",
                  r_lr.exited, r_all.exited);
        }
        {   // b') 여백(exit_margin 10 px) 경계: 왼쪽에서 10 px 는 닿음, 20 px 는 아님
            const ExitEdgeRun at10 = runExitEdge(true, 10), at20 = runExitEdge(true, 20);
            CHECK(at10.exited == 1 && at20.exited == 0, "27b': lr uses exit_margin (x 10 -> %d want 1, x 20 -> %d want 0)",
                  at10.exited, at20.exited);
        }
        {   // c) 머무는 중(STARTED 뒤) 위·아래에 닿은 채 제자리에서 소멸 → ENDED 로 닫히고 Transit 없음
            const ExitEdgeRun lr = runExitEdge(true, 600, 0.5f);
            CHECK(lr.started == 1 && lr.ended == 1 && lr.exited == 0,
                  "27c: lr — open stay still closes with ENDED (started %d ended %d exited %d)", lr.started, lr.ended,
                  lr.exited);
        }
    }

    // ================= 28: 잠깐 보인 트랙 제외 (GRAPH_MIN_SEEN_SEC) =================
    struct SeenRun {
        std::vector<Event> all;
        std::vector<int> at;   // all[k] 가 나온 프레임
        int count(EventType t, int phase_or_end = -1) const {
            int n = 0;
            for (const auto& e : all) {
                if (e.type != t) continue;
                if (t == EventType::Loitering && phase_or_end >= 0 &&
                    static_cast<int>(std::get<graph::LoiteringData>(e.payload).phase) != phase_or_end) continue;
                if (t == EventType::Transit && phase_or_end >= 0 &&
                    static_cast<int>(std::get<graph::TransitData>(e.payload).end) != phase_or_end) continue;
                ++n;
            }
            return n;
        }
        int frameOf(EventType t, int phase_or_end = -1) const {
            for (std::size_t k = 0; k < all.size(); ++k) {
                const auto& e = all[k];
                if (e.type != t) continue;
                if (t == EventType::Loitering && phase_or_end >= 0 &&
                    static_cast<int>(std::get<graph::LoiteringData>(e.payload).phase) != phase_or_end) continue;
                if (t == EventType::Transit && phase_or_end >= 0 &&
                    static_cast<int>(std::get<graph::TransitData>(e.payload).end) != phase_or_end) continue;
                return at[k];
            }
            return -1;
        }
    };
    // boxes(i) = 프레임 i 의 검출들(빈 벡터 = 아무도 없음). frames 프레임을 돌린다.
    SeenRun runSeen(const graph::SpatioTemporalGraph::Params& p, int frames,
                    const std::function<std::vector<inference::Detection>(int)>& boxes,
                    graph::IReIdExtractor* ex = nullptr, graph::IProfileGallery* gal = nullptr) {
        graph::SpatioTemporalGraph g(kW, kH, p, ex, gal);
        const cv::Mat frame(kH, kW, CV_8UC3, cv::Scalar(0, 0, 0));
        SeenRun r;
        for (int i = 0; i < frames; ++i) {
            auto d = boxes(i);
            for (auto& e : g.update(d, (i + 1) * kStep, ex ? frame : cv::Mat())) {
                r.all.push_back(std::move(e));
                r.at.push_back(i);
            }
        }
        return r;
    }

    void testMinSeen() {
        std::printf("[28] briefly seen tracks are not companions or Loitering/Transit subjects (GRAPH_MIN_SEEN_SEC)\n");
        constexpr int kStarted = static_cast<int>(graph::LoiterPhase::Started);
        constexpr int kEnded = static_cast<int>(graph::LoiterPhase::Ended);
        constexpr int kSettledEnd = static_cast<int>(graph::TransitEnd::Settled);
        constexpr int kExitedEnd = static_cast<int>(graph::TransitEnd::ExitedFrame);
        CHECK(graph::SpatioTemporalGraph::Params{}.min_seen_sec == 1.5f, "28h: default min_seen_sec = 1.5");

        {   // a) 동반: A 는 프레임 0 부터(dwell 2.0 s → STARTED 프레임 20). C 는 프레임 2 부터(관측 1.8 s), B 는 프레임 12 부터(0.8 s)
            for (const float min_seen : {1.5f, 0.0f}) {
                auto p = baseParams();
                p.min_seen_sec = min_seen;
                p.loiter_dwell_sec = 2.0f;
                int c_id = -1, b_id = -1;
                const SeenRun r = runSeen(p, 24, [&](int i) {
                    std::vector<inference::Detection> d{det(100, 100, 100, 250)};
                    if (i >= 2) d.push_back(det(500, 100, 100, 250));
                    if (i >= 12) d.push_back(det(900, 100, 100, 250));
                    return d;
                });
                // 트랙 id: A 0, C 1, B 2 (생성 순서)
                c_id = 1; b_id = 2;
                const Event* st = nullptr;
                for (const auto& e : r.all)
                    if (e.type == EventType::Loitering && e.track_id == 0 &&
                        std::get<graph::LoiteringData>(e.payload).phase == graph::LoiterPhase::Started) st = &e;
                const std::vector<int> want = min_seen > 0.0f ? std::vector<int>{c_id} : std::vector<int>{c_id, b_id};
                CHECK(st && ids(st->present) == want, "28a: min_seen %.1f -> present %s (want %s)", min_seen,
                      st ? str(ids(st->present)).c_str() : "-", str(want).c_str());
            }
        }
        // b·c) 관측 프레임 0..8(누적 0.8 s) → 미관측 19 프레임(1.9 s) → 프레임 28 재관측(dwell 2.8 s ≥ 2.5, 누적 0.9 s)
        const auto flicker = [](int last) {
            return [last](int i) {
                std::vector<inference::Detection> d;
                if (i <= 8 || (i >= 28 && i <= last)) d.push_back(det(100, 100, 100, 250));
                return d;
            };
        };
        for (const float min_seen : {1.5f, 0.0f}) {   // b) 재관측 1 프레임 뒤 소멸
            auto p = baseParams();
            p.min_seen_sec = min_seen;
            p.tracker.max_missed_sec = 2.0f;
            p.loiter_dwell_sec = 2.5f;
            const SeenRun r = runSeen(p, 60, flicker(28));
            const int st = r.count(EventType::Loitering, kStarted), en = r.count(EventType::Loitering, kEnded);
            if (min_seen > 0.0f)
                CHECK(st == 0 && en == 0, "28b: flicker (0.9 s observed, dwell 2.8 s) -> no STARTED/ENDED (%d/%d)", st, en);
            else
                CHECK(st == 1 && en == 1 && r.frameOf(EventType::Loitering, kStarted) == 28,
                      "28b control: off -> STARTED on the re-observed frame and ENDED (%d/%d, frame %d)", st, en,
                      r.frameOf(EventType::Loitering, kStarted));
        }
        {   // c) 재관측이 이어지면 누적 1.5 s 가 되는 프레임(28 + 6 = 34)에 STARTED, 소멸 뒤 ENDED
            auto p = baseParams();
            p.tracker.max_missed_sec = 2.0f;
            p.loiter_dwell_sec = 2.5f;
            p.min_seen_sec = 1.5f;
            const SeenRun r = runSeen(p, 80, flicker(40));
            const Event* st = nullptr;
            for (const auto& e : r.all)
                if (e.type == EventType::Loitering &&
                    std::get<graph::LoiteringData>(e.payload).phase == graph::LoiterPhase::Started) st = &e;
            CHECK(r.count(EventType::Loitering, kStarted) == 1 && r.frameOf(EventType::Loitering, kStarted) == 34,
                  "28c: STARTED deferred to the frame the track reaches 1.5 s observed (frame %d want 34, count %d)",
                  r.frameOf(EventType::Loitering, kStarted), r.count(EventType::Loitering, kStarted));
            CHECK(st && frameIndex(st->judgedNs()) == 34 &&
                      st->timestamp_ns == st->judgedNs() - 3'000'000'000ULL &&
                      std::fabs(std::get<graph::LoiteringData>(st->payload).dwell_sec - 3.4f) < 0.01f,
                  "28c: deferred STARTED is stamped from its judged frame (judged - dwell 2.5 - lead 0.5), dwell_sec = real %.2f",
                  st ? std::get<graph::LoiteringData>(st->payload).dwell_sec : -1.0f);
            CHECK(r.count(EventType::Loitering, kEnded) == 1, "28c: the deferred STARTED still gets its ENDED (%d)",
                  r.count(EventType::Loitering, kEnded));
        }
        {   // d) 해석된 트랙: 관측 0.5 s 에도 주체(STARTED 프레임 5)이고 동반
            auto p = baseParams();
            p.min_seen_sec = 1.5f;
            p.loiter_dwell_sec = 0.5f;
            FakeExtractor ex;
            FakeGallery gal;
            const SeenRun r = runSeen(p, 10, [](int i) {
                std::vector<inference::Detection> d{det(100, 100, 100, 250)};
                if (i >= 3) d.push_back(det(500, 100, 100, 250));   // 프레임 5 에 관측 0.2 s, 해석됨
                return d;
            }, &ex, &gal);
            const Event* st = nullptr;
            for (std::size_t k = 0; k < r.all.size(); ++k)
                if (r.all[k].type == EventType::Loitering && r.all[k].track_id == 0 && !st) st = &r.all[k];
            CHECK(st && frameIndex(st->judgedNs()) == 5 && !st->profile_id.empty(),
                  "28d: a resolved track is a subject at once (STARTED frame %d want 5, profile '%s')",
                  st ? frameIndex(st->judgedNs()) : -1, st ? st->profile_id.c_str() : "");
            CHECK(st && ids(st->present) == std::vector<int>{1} && !st->present[0].profile_id.empty(),
                  "28d: a resolved track is a companion at once (present %s)", st ? str(ids(st->present)).c_str() : "-");
        }
        // e) 입장 직후 이동·정착: x 100 → 40 px 씩 x 340 (프레임 6) → 멈춤. 정착(0.2 s)은 프레임 8 쯤, 관측 1.5 s 는 프레임 15
        const auto walk_in = [](int leave_at) {
            return [leave_at](int i) {
                int x = 100 + 40 * std::min(i, 6);
                if (leave_at > 0 && i >= leave_at) x += 40 * std::min(i - leave_at + 1, 8);   // 다시 걸어 감 → x 660
                return std::vector<inference::Detection>{det(x, 100, 100, 250)};
            };
        };
        {
            auto off = baseParams();
            auto on = baseParams();
            on.min_seen_sec = 1.5f;
            const SeenRun r0 = runSeen(off, 30, walk_in(0)), r1 = runSeen(on, 30, walk_in(0));
            const int f0 = r0.frameOf(EventType::Transit, kSettledEnd), f1 = r1.frameOf(EventType::Transit, kSettledEnd);
            CHECK(r0.count(EventType::Transit, kSettledEnd) == 1 && f0 >= 7 && f0 <= 9,
                  "28e control: off -> SETTLED when it settles (frame %d)", f0);
            CHECK(r1.count(EventType::Transit, kSettledEnd) == 1 && f1 == 15,
                  "28e: SETTLED deferred to the frame the track reaches 1.5 s observed (frame %d want 15)", f1);
            // 자격이 생기기 전에(프레임 10) 다시 떠나 x 660 에 정착 → 미뤄 둔 판정은 버려지고, 새 정착의 Transit 1건만(출발 = x 340 자리)
            const SeenRun r2 = runSeen(on, 40, walk_in(10));
            const Event* tr = nullptr;
            for (const auto& e : r2.all) if (e.type == EventType::Transit) tr = &e;
            CHECK(r2.count(EventType::Transit, kSettledEnd) == 1 && tr &&
                      std::fabs(std::get<graph::TransitData>(tr->payload).from.x - 390.0f) < 45.0f &&
                      r2.frameOf(EventType::Transit, kSettledEnd) >= 18,
                  "28e: the segment ended before the track qualified -> that judgment is dropped, next Transit starts there "
                  "(count %d, from x %.0f want ~390, frame %d)",
                  r2.count(EventType::Transit, kSettledEnd), tr ? std::get<graph::TransitData>(tr->payload).from.x : -1.0f,
                  r2.frameOf(EventType::Transit, kSettledEnd));
        }
        for (const float min_seen : {1.5f, 0.0f}) {   // f) x 200 에서 왼쪽 변까지 5 프레임(관측 0.5 s) 뒤 소멸
            auto p = baseParams();
            p.min_seen_sec = min_seen;
            const SeenRun r = runSeen(p, 16, [](int i) {
                std::vector<inference::Detection> d;
                if (i <= 5) d.push_back(det(200 - 40 * i, 100, 100, 250));
                return d;
            });
            const int ex = r.count(EventType::Transit, kExitedEnd);
            CHECK(ex == (min_seen > 0.0f ? 0 : 1), "28f: min_seen %.1f -> ExitedFrame of a 0.5 s track %d (want %d)", min_seen,
                  ex, min_seen > 0.0f ? 0 : 1);
        }
        {   // g) Fall 면제: 직립 6 프레임 → 프레임 7 넘어짐(관측 0.7 s). 동반 B 는 프레임 3 부터(0.4 s) → present 에서는 빠진다
            auto p = baseParams();
            p.min_seen_sec = 1.5f;
            const SeenRun r = runSeen(p, 8, [](int i) {
                const cv::Rect ab = i < 6 ? cv::Rect(100, 100, 100, 250)
                                          : (i == 6 ? cv::Rect(75, 180, 150, 180) : cv::Rect(40, 260, 220, 110));
                std::vector<inference::Detection> d{det(ab.x, ab.y, ab.width, ab.height)};
                if (i >= 3) d.push_back(det(700, 100, 100, 250));
                return d;
            });
            const Event* fall = nullptr;
            for (const auto& e : r.all) if (e.type == EventType::Fall) fall = &e;
            CHECK(fall && r.frameOf(EventType::Fall) == 7, "28g: Fall is exempt from the subject condition (frame %d want 7)",
                  r.frameOf(EventType::Fall));
            CHECK(fall && fall->present.empty(), "28g: Fall companions use the same scene condition (present %s want [])",
                  fall ? str(ids(fall->present)).c_str() : "-");
        }
        // i) 미뤄진 SETTLED 와 STARTED 가 같은 프레임에 풀림: 40 px/프레임으로 240 px(관측 0.6 s) → 도착 뒤에는 4 프레임에 한 번만
        //    관측 → 자격(1.5 s)이 생기는 프레임에 SETTLED 와 STARTED(dwell 1.0 s 는 이미 참)가 함께 조건을 채운다. Transit 이
        //    arbitration 에서 이기므로 STARTED 는 소비하지 않고 다음 관측 프레임에 낸다(예전: SETTLED 1, STARTED 0, ENDED 1)
        for (const float settle : {0.2f, 1.0f}) {
            auto p = baseParams();
            p.min_seen_sec = settle < 1.0f ? 1.5f : 0.0f;   // settle == dwell 은 자격과 무관하게 같은 프레임
            p.settle_sec = settle;
            p.loiter_dwell_sec = 1.0f;
            p.tracker.max_missed_sec = 2.0f;
            const bool sparse = settle < 1.0f;
            const SeenRun r = runSeen(p, 130, [sparse](int i) {
                std::vector<inference::Detection> d;
                if (i <= 6) d.push_back(det(100 + 40 * i, 100, 100, 250));
                else if (i <= 70 && (!sparse || (i - 6) % 4 == 0)) d.push_back(det(340, 100, 100, 250));
                return d;
            });
            const int se = r.count(EventType::Transit, kSettledEnd), st = r.count(EventType::Loitering, kStarted),
                      en = r.count(EventType::Loitering, kEnded);
            const int fse = r.frameOf(EventType::Transit, kSettledEnd), fst = r.frameOf(EventType::Loitering, kStarted);
            CHECK(se == 1 && st == 1 && en == 1 && fst > fse && fst <= fse + (sparse ? 4 : 1),
                  "28i: settle %.1f, SETTLED and STARTED due on the same frame -> both go out, STARTED on the next observed "
                  "frame (SETTLED %d @%d, STARTED %d @%d, ENDED %d)", settle, se, fse, st, fst, en);
        }
    }

    // ================= 29: Fall 직후 Transit 억제 (GRAPH_FALL_TRANSIT_SUPPRESS_SEC) =================
    // 직립(x0, 100, 100x250) 6 프레임 → 프레임 6 숙임 → 프레임 7 넘어짐(Fall 판정) → 누운 박스(220x110)가 프레임마다 dx 씩
    // slide 프레임 동안 옮겨 감 → 멈춤. 누운 박스 중심은 직립 중심에서 아래로 90 px.
    cv::Rect fallBox(int i, int x0, int dx, int slide) {
        if (i < 6) return cv::Rect(x0, 100, 100, 250);
        if (i == 6) return cv::Rect(x0 - 25, 180, 150, 180);
        return cv::Rect(x0 - 60 + dx * std::min(std::max(0, i - 7), slide), 260, 220, 110);
    }

    void testFallTransitSuppress() {
        std::printf("[29] no Transit right after a Fall (GRAPH_FALL_TRANSIT_SUPPRESS_SEC)\n");
        constexpr int kSettledEnd = static_cast<int>(graph::TransitEnd::Settled);
        constexpr int kExitedEnd = static_cast<int>(graph::TransitEnd::ExitedFrame);
        CHECK(graph::SpatioTemporalGraph::Params{}.fall_transit_suppress_sec == 5.0f, "29g: default 5 s");

        for (const float sup : {5.0f, 0.0f}) {   // a) 넘어지며 5 프레임 × 40 px 옮겨 감(중심 이동 219 px ≥ 192) → 프레임 12 부터 정지
            auto p = baseParams();
            p.fall_transit_suppress_sec = sup;
            const SeenRun r = runSeen(p, 30, [](int i) {
                const cv::Rect b = fallBox(i, 100, 40, 5);
                return std::vector<inference::Detection>{det(b.x, b.y, b.width, b.height)};
            });
            const int falls = r.count(EventType::Fall), st = r.count(EventType::Transit, kSettledEnd);
            if (sup > 0.0f)
                CHECK(falls == 1 && st == 0 && r.frameOf(EventType::Fall) == 7,
                      "29a: Fall only, the settle after sliding is not a Transit (falls %d, settled %d)", falls, st);
            else
                CHECK(falls == 1 && st == 1 && r.frameOf(EventType::Transit, kSettledEnd) > 7,
                      "29a control: off -> Fall then SETTLED (falls %d, settled %d at frame %d)", falls, st,
                      r.frameOf(EventType::Transit, kSettledEnd));
        }
        for (const float sup : {5.0f, 0.0f}) {   // b) 옮겨 간 직후(프레임 13–27, 1.5 s) 놓쳤다 프레임 28 에 같은 자리에서 다시 잡힘
            auto p = baseParams();
            p.fall_transit_suppress_sec = sup;
            p.tracker.max_missed_sec = 2.0f;
            int ids_seen = 0, last_id = -1;
            graph::SpatioTemporalGraph g(kW, kH, p);
            int settled = 0, settled_at = -1, falls = 0;
            for (int i = 0; i < 40; ++i) {
                std::vector<inference::Detection> d;
                if (i <= 12 || i >= 28) {
                    const cv::Rect b = fallBox(i, 100, 40, 5);
                    d.push_back(det(b.x, b.y, b.width, b.height));
                }
                for (auto& e : g.update(d, (i + 1) * kStep)) {
                    if (e.type == EventType::Fall) ++falls;
                    if (e.type == EventType::Transit) { ++settled; settled_at = i; }
                }
                if (!d.empty() && d[0].track_id != last_id) { ++ids_seen; last_id = d[0].track_id; }
            }
            if (sup > 0.0f)
                CHECK(ids_seen == 1 && falls == 1 && settled == 0,
                      "29b: re-acquired on the floor with the same id -> still suppressed (ids %d, falls %d, transits %d)",
                      ids_seen, falls, settled);
            else
                // 직립 구간은 정착 구간이라 떠남 대기(1 s)가 재관측 프레임 28 에 확정 → 새 구간 → settle 0.2 s 뒤 프레임 30
                CHECK(ids_seen == 1 && falls == 1 && settled == 1 && settled_at >= 28 && settled_at <= 31,
                      "29b control: off -> SETTLED right after it is re-acquired (ids %d, transits %d at frame %d want 28..31)",
                      ids_seen, settled, settled_at);
        }
        {   // c) 억제 2 s: a 의 궤적(넘어지며 옮겨 가 프레임 12 부터 x 240 에 누움 — 정착 판정은 Fall 뒤 약 1.2 s, 억제됨)
            //    → 누운 채 프레임 30–35 에 240 px 더 옮겨 가 멈춤 → Fall 뒤 2 s 를 넘겨 SETTLED 1건.
            //    억제된 첫 정착이 출발점을 소비했으므로 from = 첫 누운 자리(중심 350, 315), 직립 자리(150, 225)가 아니다
            auto p = baseParams();
            p.fall_transit_suppress_sec = 2.0f;
            const SeenRun r = runSeen(p, 60, [](int i) {
                cv::Rect b = fallBox(i, 100, 40, 5);                 // 프레임 12 부터 x 240 에 누움(중심 x 350)
                if (i >= 30) b.x += 40 * std::min(i - 29, 6);        // 프레임 35 부터 x 480 (중심 x 590)
                return std::vector<inference::Detection>{det(b.x, b.y, b.width, b.height)};
            });
            const Event* tr = nullptr;
            for (const auto& e : r.all) if (e.type == EventType::Transit) tr = &e;
            CHECK(r.count(EventType::Fall) == 1 && r.count(EventType::Transit, kSettledEnd) == 1 &&
                      r.frameOf(EventType::Transit, kSettledEnd) >= 30,
                  "29c: after the suppress time a move while still down is a Transit again (settled %d at frame %d)",
                  r.count(EventType::Transit, kSettledEnd), r.frameOf(EventType::Transit, kSettledEnd));
            CHECK(tr && std::fabs(std::get<graph::TransitData>(tr->payload).from.x - 350.0f) < 45.0f &&
                      std::fabs(std::get<graph::TransitData>(tr->payload).from.y - 315.0f) < 5.0f,
                  "29c: the suppressed settle consumed the origin -> next Transit starts where the person lay "
                  "(from %.0f,%.0f want ~350,315)",
                  tr ? std::get<graph::TransitData>(tr->payload).from.x : -1.0f,
                  tr ? std::get<graph::TransitData>(tr->payload).from.y : -1.0f);
        }
        {   // d) 넘어져 제자리(프레임 7–11) → 프레임 12 에 일어섬(h/w 2.5) → 40 px 씩 240 px 걸어가 멈춤 → Fall 뒤 약 2 s 에 SETTLED
            auto p = baseParams();
            p.tracker.iou_thresh = 0.1f;   // 누운 박스 → 선 박스 전환의 IoU 가 낮다
            const SeenRun r = runSeen(p, 35, [](int i) {
                cv::Rect b = fallBox(i, 100, 0, 0);
                if (i >= 12) b = cv::Rect(100 + 40 * std::min(i - 12, 6), 100, 100, 250);
                return std::vector<inference::Detection>{det(b.x, b.y, b.width, b.height)};
            });
            const int f = r.frameOf(EventType::Transit, kSettledEnd);
            // 걷기 시작(프레임 13) + 떠남 대기 1 s + settle 0.2 s → 프레임 26 쯤 = Fall 뒤 약 1.9 s (< 5 s)
            CHECK(r.count(EventType::Fall) == 1 && r.count(EventType::Transit, kSettledEnd) == 1 && f >= 18 && f <= 30,
                  "29d: standing up ends the suppression before the 5 s (settled %d at frame %d, want 1 in [18, 30])",
                  r.count(EventType::Transit, kSettledEnd), f);
        }
        for (const float sup : {5.0f, 0.0f}) {   // e) x 400 에서 넘어져 누운 채 40 px 씩 왼쪽 변까지(프레임 16, x 0) → 소멸
            auto p = baseParams();
            p.fall_transit_suppress_sec = sup;
            const SeenRun r = runSeen(p, 30, [](int i) {
                std::vector<inference::Detection> d;
                if (i <= 16) {
                    const cv::Rect b = fallBox(i, 400, -40, 9);
                    d.push_back(det(std::max(0, b.x), b.y, b.width, b.height));
                }
                return d;
            });
            const int ex = r.count(EventType::Transit, kExitedEnd);
            CHECK(r.count(EventType::Fall) == 1 && ex == (sup > 0.0f ? 0 : 1),
                  "29e: suppress %.0f s -> lost at the left edge while down: ExitedFrame %d (want %d)", sup, ex,
                  sup > 0.0f ? 0 : 1);
        }
        {   // f) 넘어진 자리에 그대로 → 누운 자리의 Loitering STARTED 는 억제하지 않는다
            auto p = baseParams();
            p.loiter_dwell_sec = 1.0f;
            const SeenRun r = runSeen(p, 30, [](int i) {
                const cv::Rect b = fallBox(i, 100, 0, 0);
                return std::vector<inference::Detection>{det(b.x, b.y, b.width, b.height)};
            });
            const int st = r.count(EventType::Loitering, static_cast<int>(graph::LoiterPhase::Started));
            CHECK(r.count(EventType::Fall) == 1 && st >= 1 && r.count(EventType::Transit) == 0,
                  "29f: Loitering on the floor is kept (falls %d, started %d, transits %d)", r.count(EventType::Fall), st,
                  r.count(EventType::Transit));
        }
    }

    // ================= 30: Transit 시각 = 출발 =================
    // x 100 에 프레임 0–9 정지(정착) → 프레임 10 부터 v px/프레임으로 dist 만큼 → 정지. 2D 반경 64 px:
    //   v 40 → 마지막 반경 내 = 프레임 10(40 px), v 20 → 프레임 12(60 px)
    std::vector<inference::Detection> walkFrom100(int i, int v, int dist) {
        const int x = 100 + (i < 10 ? 0 : std::min(dist, v * (i - 9)));
        return {det(x, 100, 100, 250)};
    }
    const Event* firstTransit(const SeenRun& r, graph::TransitEnd end) {
        for (const auto& e : r.all)
            if (e.type == EventType::Transit && std::get<graph::TransitData>(e.payload).end == end) return &e;
        return nullptr;
    }

    // ================= 34: Fall 전이 최소 시간 (GRAPH_FALL_TRANSITION_MIN_SEC) =================
    // 박스: 직립 U(100x250, h/w 2.5) · 사이 M(140x200, 1.43) · 넘어짐 F(200x120, 0.6, 중심 하강 65 px = 0.09) ·
    // 넘어짐 모양이지만 하강이 모자란 L(200x120, 하강 25 px = 0.035 < 0.05). U–F · U–L IoU 0.32(같은 트랙).
    struct FallStep {
        int ms;        // 첫 프레임부터의 시각
        char kind;     // 'U' 'M' 'F' 'L'
    };
    struct FallMinRun {
        std::vector<int> fall_ms;          // Fall 이 판정된 프레임의 시각
        std::vector<float> transition;     // 그 Fall 의 transition_sec
        long long too_fast = 0;            // settleStats().fall_too_fast
        std::size_t info_lines = 0;        // info 로 찍힌 "Fall rejected" 줄 수
    };
    FallMinRun runFallMin(float min_sec, const std::vector<FallStep>& steps) {
        auto p = baseParams();
        p.fall_transition_min_sec = min_sec;
        LogCapture cap;
        spdlog::default_logger()->set_level(spdlog::level::info);   // "Fall rejected" 는 info (throttle 된 것은 debug)
        graph::SpatioTemporalGraph g(kW, kH, p);
        FallMinRun r;
        constexpr std::uint64_t kBase = 1'000'000'000ULL;
        for (const auto& s : steps) {
            cv::Rect b(400, 100, 100, 250);
            if (s.kind == 'M') b = cv::Rect(380, 150, 140, 200);
            else if (s.kind == 'F') b = cv::Rect(350, 230, 200, 120);
            else if (s.kind == 'L') b = cv::Rect(350, 190, 200, 120);
            std::vector<inference::Detection> d{det(b.x, b.y, b.width, b.height)};
            for (auto& e : g.update(d, kBase + static_cast<std::uint64_t>(s.ms) * 1'000'000ULL)) {
                if (e.type != EventType::Fall) continue;
                r.fall_ms.push_back(s.ms);
                r.transition.push_back(std::get<graph::FallData>(e.payload).transition_sec);
            }
        }
        r.too_fast = g.settleStats().fall_too_fast;
        r.info_lines = cap.count("info graph: Fall rejected");
        return r;
    }
    // 직립 0 … 495 ms(33 ms 간격, 16 프레임). 마지막 직립 표본 = 495 ms.
    std::vector<FallStep> uprightLead() {
        std::vector<FallStep> v;
        for (int i = 0; i < 16; ++i) v.push_back({i * 33, 'U'});
        return v;
    }
    void hold(std::vector<FallStep>& v, char kind, int from_ms, int to_ms) {
        for (int t = from_ms; t <= to_ms; t += 33) v.push_back({t, kind});
    }

    void testFallTransitionMin() {
        std::printf("[34] Fall needs a minimum transition time (GRAPH_FALL_TRANSITION_MIN_SEC)\n");
        constexpr int kU = 495;   // 마지막 직립 표본
        CHECK(graph::SpatioTemporalGraph::Params{}.fall_transition_min_sec == 0.15f, "34i: default 0.15 s");

        {   // a) 0.07 s 에 뒤집힘 → 없음. 그대로 1.5 s 누워 있어도(직립 표본이 window 에 남은 1 s 내내 다시 판정) 나가지 않는다.
            auto v = uprightLead();
            hold(v, 'F', kU + 70, kU + 70 + 1500);
            const FallMinRun r = runFallMin(0.15f, v);
            CHECK(r.fall_ms.empty(),
                  "34a: a 0.07 s flip is not a Fall, and it does not fire later while lying (falls %zu, first at %d ms)",
                  r.fall_ms.size(), r.fall_ms.empty() ? -1 : r.fall_ms[0]);
            CHECK(r.too_fast == 1 && r.info_lines == 1,
                  "34a: counted and logged once for the one upright sample (count %lld, info lines %zu)", r.too_fast,
                  r.info_lines);
        }
        {   // b) 0.33 s: 직립 → 사이 표본 둘 → 넘어짐. 사이 표본은 건너뛴다(직립 표본 기준 0.33 s)
            auto v = uprightLead();
            v.push_back({kU + 110, 'M'});
            v.push_back({kU + 220, 'M'});
            hold(v, 'F', kU + 330, kU + 330 + 500);
            const FallMinRun r = runFallMin(0.15f, v);
            CHECK(r.fall_ms.size() == 1 && r.fall_ms[0] == kU + 330 &&
                      std::fabs(r.transition[0] - 0.33f) < 0.001f && r.too_fast == 0,
                  "34b: a 0.33 s transition fires on the first fallen frame (falls %zu at %d ms, transition %.3f)",
                  r.fall_ms.size(), r.fall_ms.empty() ? -1 : r.fall_ms[0], r.transition.empty() ? -1.0f : r.transition[0]);
        }
        for (const int gap : {150, 149}) {   // c) 경계: 전이 ≥ 값이면 Fall
            auto v = uprightLead();
            hold(v, 'F', kU + gap, kU + gap + 1200);
            const FallMinRun r = runFallMin(0.15f, v);
            if (gap == 150)
                CHECK(r.fall_ms.size() == 1 && r.fall_ms[0] == kU + 150 && r.too_fast == 0,
                      "34c: exactly 0.150 s fires (falls %zu at %d ms)", r.fall_ms.size(),
                      r.fall_ms.empty() ? -1 : r.fall_ms[0]);
            else
                CHECK(r.fall_ms.empty() && r.too_fast == 1, "34c: 0.149 s does not (falls %zu, count %lld)",
                      r.fall_ms.size(), r.too_fast);
        }
        {   // d) 끔(0): 한 프레임(33 ms)에 뒤집혀도 그 프레임에 나간다(기존 동작)
            auto v = uprightLead();
            hold(v, 'F', kU + 33, kU + 33 + 500);
            const FallMinRun r = runFallMin(0.0f, v);
            CHECK(r.fall_ms.size() == 1 && r.fall_ms[0] == kU + 33 && r.too_fast == 0 && r.info_lines == 0,
                  "34d: off -> a single-frame flip fires as before (falls %zu at %d ms)", r.fall_ms.size(),
                  r.fall_ms.empty() ? -1 : r.fall_ms[0]);
            const FallMinRun on = runFallMin(0.15f, v);
            CHECK(on.fall_ms.empty() && on.too_fast == 1, "34d control: default -> no Fall (falls %zu)",
                  on.fall_ms.size());
        }
        {   // e) 거절(0.07 s) → 0.5 s 누움 → 0.6 s 서 있음 → 사이 표본 하나 → 0.2 s 에 넘어짐: 뒤의 Fall 만 나간다
            auto v = uprightLead();
            hold(v, 'F', kU + 70, kU + 70 + 500);
            const int up0 = kU + 70 + 500 + 33;
            hold(v, 'U', up0, up0 + 594);          // 마지막 직립 표본 = up0 + 594
            v.push_back({up0 + 594 + 100, 'M'});
            hold(v, 'F', up0 + 594 + 200, up0 + 594 + 200 + 500);
            const FallMinRun r = runFallMin(0.15f, v);
            CHECK(r.fall_ms.size() == 1 && r.fall_ms[0] == up0 + 594 + 200 &&
                      std::fabs(r.transition[0] - 0.2f) < 0.001f && r.too_fast == 1,
                  "34e: rejected, then up again and a fall at normal speed fires (falls %zu at %d ms want %d, count %lld)",
                  r.fall_ms.size(), r.fall_ms.empty() ? -1 : r.fall_ms[0], up0 + 594 + 200, r.too_fast);
        }
        {   // f) 직립↔넘어짐을 프레임마다 오감(0.9 s, 넘어짐 프레임 14 번): 매번 새 빠른 전이 → 매번 거절. info 로그는 1 s 에 한 줄
            auto v = uprightLead();
            int flips = 0;
            for (int k = 0; k < 28; ++k) {
                v.push_back({kU + 33 * (k + 1), k % 2 == 0 ? 'F' : 'U'});
                if (k % 2 == 0) ++flips;
            }
            const FallMinRun r = runFallMin(0.15f, v);
            CHECK(r.fall_ms.empty() && r.too_fast == flips && r.info_lines == 1,
                  "34f: repeated flips are each rejected, one info line per second (falls %zu, count %lld want %d, info "
                  "lines %zu)", r.fall_ms.size(), r.too_fast, flips, r.info_lines);
            // 대조(끔): 같은 트랙으로 이어져 있고(트랙이 갈려서 조용한 것이 아님) 뒤집힐 때마다 나간다
            const FallMinRun off = runFallMin(0.0f, v);
            CHECK(static_cast<int>(off.fall_ms.size()) == flips, "34f control: off -> every flip fires (falls %zu want %d)",
                  off.fall_ms.size(), flips);
        }
        {   // g) 하강량이 늦게 차는 Fall: 넘어진 모양(h/w 0.6)이 먼저, 하강 0.05 는 0.1 s 뒤. 전이는 "첫" 넘어짐 표본으로 잰다
            auto v = uprightLead();
            v.push_back({kU + 100, 'M'});
            v.push_back({kU + 200, 'L'});          // 넘어진 모양, 하강 미달 → 아직 판정 없음
            hold(v, 'F', kU + 300, kU + 300 + 500);
            const FallMinRun r = runFallMin(0.15f, v);
            CHECK(r.fall_ms.size() == 1 && r.fall_ms[0] == kU + 300 &&
                      std::fabs(r.transition[0] - 0.3f) < 0.001f && r.too_fast == 0,
                  "34g: late descent still fires (gate 0.2 s from the first fallen sample; falls %zu at %d ms, "
                  "transition_sec %.3f want 0.300 = judged frame)", r.fall_ms.size(), r.fall_ms.empty() ? -1 : r.fall_ms[0],
                  r.transition.empty() ? -1.0f : r.transition[0]);
            auto w = uprightLead();
            w.push_back({kU + 70, 'L'});           // 0.07 s 에 뒤집힘(하강 미달) → 하강은 0.2 s 에 참
            hold(w, 'F', kU + 200, kU + 200 + 1200);
            const FallMinRun q = runFallMin(0.15f, w);
            CHECK(q.fall_ms.empty() && q.too_fast == 1,
                  "34g: a 0.07 s flip whose descent arrives at 0.2 s is still measured from the first fallen sample -> "
                  "rejected (falls %zu, count %lld)", q.fall_ms.size(), q.too_fast);
            const FallMinRun off = runFallMin(0.0f, w);
            CHECK(off.fall_ms.size() == 1 && off.fall_ms[0] == kU + 200, "34g control: off -> fires at 0.2 s (falls %zu)",
                  off.fall_ms.size());
        }
        {   // h) 한계(고정): 숙인 채(사이 값) 0.5 s → 흔들림으로 한 프레임만 직립 → 33 ms 뒤 넘어짐. 가장 최근 직립 표본
            //    기준이라 실제 넘어짐이어도 거절된다(끔이면 나간다).
            std::vector<FallStep> v;
            for (int i = 0; i < 16; ++i) v.push_back({i * 33, 'M'});
            v.push_back({528, 'U'});
            hold(v, 'F', 561, 561 + 1200);
            const FallMinRun r = runFallMin(0.15f, v);
            const FallMinRun off = runFallMin(0.0f, v);
            CHECK(r.fall_ms.empty() && r.too_fast == 1 && off.fall_ms.size() == 1,
                  "34h: a single jittery upright sample right before the fall makes it too fast (falls %zu, off %zu)",
                  r.fall_ms.size(), off.fall_ms.size());
        }
        {   // j) 거절(0.07 s) 뒤 사이 표본 몇 개를 거쳐 다시 넘어짐 모양(같은 직립 표본이 window 안): 첫 넘어짐 표본은 그대로라 계속 거절
            auto v = uprightLead();
            v.push_back({kU + 70, 'F'});
            for (int t = kU + 103; t <= kU + 235; t += 33) v.push_back({t, 'M'});
            hold(v, 'F', kU + 268, kU + 268 + 1200);
            const FallMinRun r = runFallMin(0.15f, v);
            CHECK(r.fall_ms.empty() && r.too_fast == 1,
                  "34j: fallen at 0.07 s, in-between frames, fallen again inside the window -> still rejected (falls %zu, "
                  "count %lld)", r.fall_ms.size(), r.too_fast);
        }
        {   // k) 한계(문서화): 직립 뒤 0.2 s 동안 관측이 없다가 넘어짐 모양 → 간격이 그대로 전이 시간이라 나간다(공백 낀 흔들림은 통과)
            auto v = uprightLead();
            hold(v, 'F', kU + 200, kU + 200 + 500);
            const FallMinRun r = runFallMin(0.15f, v);
            CHECK(r.fall_ms.size() == 1 && r.fall_ms[0] == kU + 200 && r.too_fast == 0,
                  "34k: upright, a 0.2 s gap without observations, fallen -> fires (falls %zu at %d ms)", r.fall_ms.size(),
                  r.fall_ms.empty() ? -1 : r.fall_ms[0]);
        }
        // l) 거절된 전이는 Fall 이 아니므로 Fall 뒤 Transit 억제(5 s)도 걸리지 않는다: [29] a 의 장면에서 프레임 6 의 숙인 박스를
        //    직립 비율(120x190, h/w 1.58 — 추적이 이어지게 두 박스 사이에 둠)로 바꿔 한 프레임(0.1 s)에 뒤집히게 한다.
        //    검사 끔(0)이면 Fall 이 나가고 옮겨 가 멈춘 자리의 SETTLED 는 억제된다. 기본값이면 Fall 이 없고 SETTLED 가 나간다.
        for (const float min_sec : {0.0f, 0.15f}) {
            constexpr int kSettledEnd = static_cast<int>(graph::TransitEnd::Settled);
            auto p = baseParams();
            p.fall_transit_suppress_sec = 5.0f;
            p.fall_transition_min_sec = min_sec;
            const SeenRun r = runSeen(p, 30, [](int i) {
                const cv::Rect b = i == 6 ? cv::Rect(90, 170, 120, 190) : fallBox(i, 100, 40, 5);
                return std::vector<inference::Detection>{det(b.x, b.y, b.width, b.height)};
            });
            const int falls = r.count(EventType::Fall), st = r.count(EventType::Transit, kSettledEnd);
            if (min_sec == 0.0f)
                CHECK(falls == 1 && st == 0, "34l control: check off -> Fall, and the Transit after it is suppressed (falls %d, "
                      "settled %d)", falls, st);
            else
                CHECK(falls == 0 && st == 1,
                      "34l: a rejected transition is not a Fall, so the Transit after it is not suppressed (falls %d, settled "
                      "%d)", falls, st);
        }
    }

    void testTransitDepartureTime() {
        std::printf("[30] Transit time = departure - lead, capped at judged - max\n");
        constexpr std::uint64_t kHalf = 500'000'000ULL;
        {
            const graph::SpatioTemporalGraph::Params d{};
            CHECK(d.lead_transit_depart_sec == 0.5f && d.transit_back_max_sec == 5.0f,
                  "30g: defaults lead_transit_depart %.1f (0.5), transit_back_max %.1f (5.0)", d.lead_transit_depart_sec,
                  d.transit_back_max_sec);
        }
        {   // a) 같은 출발(프레임 10), 간 거리만 다름(320 / 640 px): 판정은 늦어져도 시각은 같은 출발 − 0.5 s.
            //    걸음이 느리면(20 px/프레임) 마지막 반경 내 관측이 프레임 12 → 시각도 그만큼 늦다
            const SeenRun near = runSeen(baseParams(), 60, [](int i) { return walkFrom100(i, 40, 320); });
            const SeenRun far = runSeen(baseParams(), 60, [](int i) { return walkFrom100(i, 40, 640); });
            const SeenRun slow = runSeen(baseParams(), 60, [](int i) { return walkFrom100(i, 20, 320); });
            const Event* f = firstTransit(near, graph::TransitEnd::Settled);
            const Event* s = firstTransit(far, graph::TransitEnd::Settled);
            const Event* w = firstTransit(slow, graph::TransitEnd::Settled);
            CHECK(f && s && w && f->timestamp_ns == 11 * kStep - kHalf && s->timestamp_ns == f->timestamp_ns &&
                      w->timestamp_ns == 13 * kStep - kHalf,
                  "30a: SETTLED stamped at departure - 0.5 s (near %lld ms, far %lld ms want 600; slow walk %lld ms want 800)",
                  f ? static_cast<long long>(f->timestamp_ns / 1'000'000ULL) : -1LL,
                  s ? static_cast<long long>(s->timestamp_ns / 1'000'000ULL) : -1LL,
                  w ? static_cast<long long>(w->timestamp_ns / 1'000'000ULL) : -1LL);
            CHECK(f && s && s->judgedNs() >= f->judgedNs() + 3 * kStep,
                  "30a: the longer walk is judged later, its time is not (judged - time: near %lld ms, far %lld ms)",
                  f ? static_cast<long long>((f->judgedNs() - f->timestamp_ns) / 1'000'000ULL) : -1LL,
                  s ? static_cast<long long>((s->judgedNs() - s->timestamp_ns) / 1'000'000ULL) : -1LL);
        }
        for (const float lead : {0.0f, 1.0f}) {   // b) lead 를 바꾸면 시각만 움직인다 (출발 = 프레임 10 = 1.1 s)
            auto p = baseParams();
            p.lead_transit_depart_sec = lead;
            const SeenRun r = runSeen(p, 45, [](int i) { return walkFrom100(i, 40, 320); });
            const Event* e = firstTransit(r, graph::TransitEnd::Settled);
            const std::uint64_t want = 11 * kStep - static_cast<std::uint64_t>(lead * 1e9f);
            CHECK(e && e->timestamp_ns == want, "30b: lead %.1f -> time %lld ms (want %lld)", lead,
                  e ? static_cast<long long>(e->timestamp_ns / 1'000'000ULL) : -1LL, static_cast<long long>(want / 1'000'000ULL));
        }
        {   // c) 상한: 640 px 를 가면 판정 − (출발 − 0.5) = 2.2 s. 상한 6 s(기본)면 그대로 출발 − 0.5, 1 s 면 판정 − 1 s
            //    (출발보다 늦은 시각), 0 이면 시각 = 판정
            for (const float cap : {6.0f, 1.0f, 0.0f}) {
                auto p = baseParams();
                p.transit_back_max_sec = cap;
                const SeenRun r = runSeen(p, 60, [](int i) { return walkFrom100(i, 40, 640); });
                const Event* e = firstTransit(r, graph::TransitEnd::Settled);
                const std::uint64_t dep = 11 * kStep - kHalf;
                const std::uint64_t cap_ns = static_cast<std::uint64_t>(cap * 1e9f);
                const std::uint64_t want = !e ? 0 : std::max(dep, e->judgedNs() > cap_ns ? e->judgedNs() - cap_ns : 0);
                CHECK(e && e->judgedNs() - dep > 15 * kStep && e->timestamp_ns == want &&
                          (cap >= 6.0f ? e->timestamp_ns == dep : e->timestamp_ns == e->judgedNs() - cap_ns),
                      "30c: cap %.0f s, departure - 0.5 s is %lld ms before judged -> judged - time %lld ms", cap,
                      e ? static_cast<long long>((e->judgedNs() - dep) / 1'000'000ULL) : -1LL,
                      e ? static_cast<long long>((e->judgedNs() - e->timestamp_ns) / 1'000'000ULL) : -1LL);
            }
        }
        {   // d) ExitedFrame, 이동 중 이탈: x 480 에 정착 → 40 px/프레임 왼쪽 변까지(떠남 확정 뒤에도 계속 이동) → 소멸.
            //    출발점 = 보존된 정착 자리, 출발 = 프레임 10 → 시각 0.6 s. 판정 = 마지막 관측
            const auto leave_left = [](int i) {
                std::vector<inference::Detection> d;
                const int x = 480 - (i < 10 ? 0 : 40 * (i - 9));
                if (x >= 0) d.push_back(det(x, 100, 100, 250));
                return d;
            };
            const SeenRun r = runSeen(baseParams(), 70, leave_left);
            const Event* e = firstTransit(r, graph::TransitEnd::ExitedFrame);
            CHECK(e && e->timestamp_ns == 11 * kStep - kHalf && frameIndex(e->judgedNs()) == 21,
                  "30d: ExitedFrame stamped at departure - 0.5 s (time %lld ms want 600, judged frame %d want 21)",
                  e ? static_cast<long long>(e->timestamp_ns / 1'000'000ULL) : -1LL, e ? frameIndex(e->judgedNs()) : -1);
            auto p = baseParams();
            p.transit_back_max_sec = 0.5f;
            const SeenRun rc = runSeen(p, 70, leave_left);
            const Event* ec = firstTransit(rc, graph::TransitEnd::ExitedFrame);
            CHECK(ec && ec->timestamp_ns == ec->judgedNs() - kHalf && frameIndex(ec->judgedNs()) == 21,
                  "30d: the cap counts from the last observation (judged - time %lld ms want 500)",
                  ec ? static_cast<long long>((ec->judgedNs() - ec->timestamp_ns) / 1'000'000ULL) : -1LL);
        }
        {   // e) 같은 도착의 STARTED(판정 − dwell − 0.5 = 도착 구간 시작 − 0.5) 보다 SETTLED 가 앞. 동반 B 는 판정 프레임 값
            auto p = baseParams();
            p.loiter_dwell_sec = 0.5f;
            int b_id = -1;
            graph::SpatioTemporalGraph g(kW, kH, p);
            std::vector<Event> all;
            for (int i = 0; i < 45; ++i) {
                auto d = walkFrom100(i, 20, 320);
                d.push_back(det(800 + 2 * i, 400, 100, 250));   // B: 프레임마다 2 px 이동 → 어느 프레임의 장면인지 보인다
                for (auto& e : g.update(d, (i + 1) * kStep)) all.push_back(std::move(e));
                b_id = d[1].track_id;
            }
            const Event* se = nullptr;
            const Event* st = nullptr;
            for (const auto& e : all) {
                if (e.track_id == b_id) continue;
                if (e.type == EventType::Transit && !se) se = &e;
                if (e.type == EventType::Loitering && se && !st &&
                    std::get<graph::LoiteringData>(e.payload).phase == graph::LoiterPhase::Started) st = &e;
            }
            CHECK(se && st && se->timestamp_ns < st->timestamp_ns && se->judgedNs() < st->judgedNs(),
                  "30e: SETTLED time is before the same arrival's STARTED time (%lld ms vs %lld ms)",
                  se ? static_cast<long long>(se->timestamp_ns / 1'000'000ULL) : -1LL,
                  st ? static_cast<long long>(st->timestamp_ns / 1'000'000ULL) : -1LL);
            CHECK(se && se->present.size() == 1 && se->present[0].box.x == 800 + 2 * frameIndex(se->judgedNs()),
                  "30e: companions are still the judged frame's scene (B x %d, want %d)",
                  se && !se->present.empty() ? se->present[0].box.x : -1, se ? 800 + 2 * frameIndex(se->judgedNs()) : -1);
        }
        {   // f) 입장 구간이 출발점: 프레임 0 부터 바로 40 px/프레임으로 320 px → 정지. 입장 구간의 마지막 반경 내 = 프레임 1(40 px)
            //    → 시각 = 0.2 − 0.5 → 0 에서 잘림. 10 s 띄워 정확히 본다
            constexpr std::uint64_t B = 100 * kStep;
            graph::SpatioTemporalGraph g(kW, kH, baseParams());
            std::optional<Event> se;
            for (int i = 0; i < 30; ++i) {
                std::vector<inference::Detection> d{det(100 + std::min(320, 40 * i), 100, 100, 250)};
                for (auto& e : g.update(d, B + (i + 1) * kStep))
                    if (e.type == EventType::Transit && !se) se = std::move(e);
            }
            CHECK(se && se->timestamp_ns == B + 2 * kStep - kHalf,
                  "30f: entry segment as the origin -> its last in-radius observation - 0.5 s (%+lld ms from the first frame, "
                  "want -400)",
                  se ? static_cast<long long>(se->timestamp_ns / 1'000'000ULL) - static_cast<long long>((B + kStep) / 1'000'000ULL)
                     : 0LL);
        }
        {   // h) 출발점 = 지금 구간(checkExit 의 seg->last_inside_ns 분기): 떠남 확정(leave 5 s) 전에 화면 밖으로.
            //    x 480 정착 → 프레임 10 부터 40 px/프레임 → 마지막 반경 내 = 프레임 10 → 시각 0.6 s (d 는 떠남 확정 뒤 = 보존된 출발점)
            auto p = baseParams();
            p.loiter_leave_sec = 5.0f;
            const auto leave_left = [](int i) {
                std::vector<inference::Detection> d;
                const int x = 480 - (i < 10 ? 0 : 40 * (i - 9));
                if (x >= 0) d.push_back(det(x, 100, 100, 250));
                return d;
            };
            const SeenRun r = runSeen(p, 70, leave_left);
            const Event* e = firstTransit(r, graph::TransitEnd::ExitedFrame);
            CHECK(e && e->timestamp_ns == 11 * kStep - kHalf && frameIndex(e->judgedNs()) == 21,
                  "30h: ExitedFrame from the current settled segment -> its last in-radius observation - 0.5 s (time %lld ms "
                  "want 600, judged frame %d want 21)",
                  e ? static_cast<long long>(e->timestamp_ns / 1'000'000ULL) : -1LL, e ? frameIndex(e->judgedNs()) : -1);
            // 입장 구간(정착 전): 프레임 0 부터 바로 걸어 나감. lead 0 으로 0 에서 잘리지 않게 → 시각 = 프레임 1(40 px, 0.2 s)
            auto q = baseParams();
            q.lead_transit_depart_sec = 0.0f;
            const SeenRun r2 = runSeen(q, 70, [](int i) {
                std::vector<inference::Detection> d;
                if (480 - 40 * i >= 0) d.push_back(det(480 - 40 * i, 100, 100, 250));
                return d;
            });
            const Event* e2 = firstTransit(r2, graph::TransitEnd::ExitedFrame);
            CHECK(e2 && e2->timestamp_ns == 2 * kStep && frameIndex(e2->judgedNs()) == 12,
                  "30h: ExitedFrame of a track that never settled -> the entry segment's last in-radius observation (time %lld "
                  "ms want 200, judged frame %d want 12)",
                  e2 ? static_cast<long long>(e2->timestamp_ns / 1'000'000ULL) : -1LL, e2 ? frameIndex(e2->judgedNs()) : -1);
        }
    }

    // ================= 31: 기본 Params 통합 시나리오 =================
    // baseParams() 는 min_seen·far_k 를 끄고 settle 0.2 s 를 쓴다 → 기본값 조합(실제 실행 설정)을 그대로 도는 시나리오.
    // 프레임 0: x 1080 에 나타나 40 px/프레임 왼쪽으로 → x 600 (프레임 12) 에 머묾(프레임 12–69, 5.8 s) → 프레임 70 부터 다시
    // 왼쪽으로 → x 0 (프레임 84) 뒤 사라짐 → 소멸(max_missed 2 s).
    void testDefaultParamsScenario() {
        std::printf("[31] default Params: enter -> stay -> exit left\n");
        const graph::SpatioTemporalGraph::Params p{};
        const SeenRun r = runSeen(p, 130, [](int i) {
            std::vector<inference::Detection> d;
            int x = 1080 - 40 * std::min(i, 12);
            if (i >= 70) x = 600 - 40 * (i - 69);
            if (x >= 0) d.push_back(det(x, 100, 100, 250));
            return d;
        });
        constexpr int kStarted = static_cast<int>(graph::LoiterPhase::Started);
        constexpr int kEnded = static_cast<int>(graph::LoiterPhase::Ended);
        constexpr int kSettledEnd = static_cast<int>(graph::TransitEnd::Settled);
        constexpr int kExitedEnd = static_cast<int>(graph::TransitEnd::ExitedFrame);
        const int se = r.count(EventType::Transit, kSettledEnd), st = r.count(EventType::Loitering, kStarted),
                  en = r.count(EventType::Loitering, kEnded), ex = r.count(EventType::Transit, kExitedEnd);
        CHECK(se == 1 && st == 1 && en == 1 && ex == 1 && r.all.size() == 4,
              "31: SETTLED %d, STARTED %d, ENDED %d, EXITED_FRAME %d (want 1 each), %zu events in all (want 4)", se, st, en,
              ex, r.all.size());
        const Event *eSe = nullptr, *eSt = nullptr, *eEn = nullptr, *eEx = nullptr;
        for (const auto& e : r.all) {
            if (e.type == EventType::Transit)
                (std::get<graph::TransitData>(e.payload).end == graph::TransitEnd::Settled ? eSe : eEx) = &e;
            else if (e.type == EventType::Loitering)
                (std::get<graph::LoiteringData>(e.payload).phase == graph::LoiterPhase::Started ? eSt : eEn) = &e;
        }
        const auto ms = [](const Event* e) { return e ? static_cast<long long>(e->timestamp_ns / 1'000'000ULL) : -1LL; };
        const auto jf = [](const Event* e) { return e ? frameIndex(e->judgedNs()) : -1; };
        std::printf("       SETTLED t=%lld ms judged f%d | STARTED t=%lld ms f%d | ENDED t=%lld ms f%d | EXITED t=%lld ms f%d\n",
                    ms(eSe), jf(eSe), ms(eSt), jf(eSt), ms(eEn), jf(eEn), ms(eEx), jf(eEx));
        // SETTLED: 도착(프레임 12) + settle 1.0 s 에 판정, 시각 = 입장 구간의 마지막 반경 내 관측(프레임 1) − 0.5 → 0 에서 잘림
        CHECK(eSe && jf(eSe) >= 21 && jf(eSe) <= 24 && eSe->timestamp_ns <= 2 * kStep,
              "31: SETTLED judged about 1 s after arriving (frame %d want 21..24), stamped at the departure (%lld ms <= 200)",
              jf(eSe), ms(eSe));
        // STARTED: dwell 3.0 s 에 판정, 시각 = 판정 − 3.5 s. SETTLED 보다 뒤
        CHECK(eSt && jf(eSt) >= 40 && jf(eSt) <= 45 && eSt->timestamp_ns == eSt->judgedNs() - 3'500'000'000ULL && eSe &&
                  eSe->timestamp_ns < eSt->timestamp_ns && eSe->judgedNs() < eSt->judgedNs(),
              "31: STARTED judged 3 s into the stay (frame %d want 40..45), judged - 3.5 s, after SETTLED", jf(eSt));
        // ENDED = 마지막 반경 내 관측(프레임 70 근처), EXITED 시각 = 같은 출발 − 0.5 s, 판정 = 마지막 관측(프레임 84)
        CHECK(eEn && eEx && frameIndex(eEn->timestamp_ns) >= 69 && frameIndex(eEn->timestamp_ns) <= 72 &&
                  eEx->timestamp_ns + 500'000'000ULL == eEn->timestamp_ns && jf(eEx) == 84,
              "31: ENDED at the last in-radius frame (%d want 69..72), EXITED_FRAME 0.5 s before it (%lld ms), judged at the "
              "last observation (frame %d want 84)",
              eEn ? frameIndex(eEn->timestamp_ns) : -1, ms(eEx), jf(eEx));
    }

    // ================= 32: 늦게 내는 Loitering ENDED 의 동반 정체성 =================
    // 켜기 전에는 임베딩을 내지 않는 추출기 — 동반이 "스냅샷 뒤에" 해석되게 한다.
    struct GatedExtractor : graph::IReIdExtractor {
        bool on = false;
        FakeExtractor inner;
        std::optional<inference::ReIdEmbedding> extract(const cv::Mat& f, const cv::Rect& box) override {
            if (!on) return std::nullopt;
            return inner.extract(f, box);
        }
    };

    void testCompanionIdentityRefresh() {
        std::printf("[32] late Loitering ENDED: a companion resolved after the snapshot gets its identity\n");
        const cv::Mat frame(kH, kW, CV_8UC3, cv::Scalar(0, 0, 0));
        // 32a: 체류 중 소멸(6a 와 같은 장면). A 는 L 까지, B 는 계속. Re-ID 는 L 다음 프레임부터 → B 는 스냅샷(L) 때 미해석,
        //      A 의 ENDED(소멸 판정 = L + 4 근처) 전에 등록 프로필로 해석된다.
        {
            auto p = baseParams();
            p.loiter_dwell_sec = 0.5f;
            GatedExtractor ex;
            FakeGallery gal;
            gal.by_bucket[6] = graph::ProfileMatch{"profile-mom", 0.99f, true};   // B 의 x = 600 + 2i
            graph::SpatioTemporalGraph g(kW, kH, p, &ex, &gal);
            std::vector<Event> all;
            const int L = 9;
            int a = -1, b = -1;
            for (int i = 0; i < 16; ++i) {
                ex.on = i > L;
                std::vector<inference::Detection> d;
                if (i <= L) d.push_back(det(100, 100, 100, 250));     // A
                d.push_back(detB(i));                                  // B
                for (auto& e : g.update(d, (i + 1) * kStep, frame)) all.push_back(std::move(e));
                if (i <= L) a = d[0].track_id;
                b = d[i <= L ? 1 : 0].track_id;
            }
            const Event* st = findLoiter(all, a, graph::LoiterPhase::Started);
            CHECK(st && st->present.size() == 1 && st->present[0].profile_id.empty(),
                  "32a: B is unresolved while A stays (STARTED companion '%s')",
                  st && !st->present.empty() ? st->present[0].profile_id.c_str() : "-");
            const Event* en = findLoiter(all, a, graph::LoiterPhase::Ended);
            checkBAt(en, b, L, "32a Ended");   // 목록·박스는 스냅샷(L) 그대로
            CHECK(en && en->present.size() == 1 && en->present[0].profile_id == "profile-mom" &&
                      en->present[0].profile_known,
                  "32a: companion identity filled at emit ('%s' known=%d, want profile-mom known)",
                  en && !en->present.empty() ? en->present[0].profile_id.c_str() : "-",
                  en && !en->present.empty() ? static_cast<int>(en->present[0].profile_known) : -1);
            CHECK(en && en->profile_id.empty() && frameIndex(en->timestamp_ns) == L,
                  "32a: the subject keeps its last in-radius identity (empty), got '%s'",
                  en ? en->profile_id.c_str() : "-");
        }
        // 32b·c: F2 보류(13a 와 같은 장면: 마지막 반경 내 = 프레임 32, 보류는 그 뒤에 열림). Re-ID 는 프레임 33 부터.
        //   동반 C 는 c_until 까지 보인다 — 끝까지 남으면 ENDED 에 지금 정체성, 해석 뒤 소멸했으면(프레임 40) 스냅샷의 빈 값.
        //   a_until: A 가 보류 중 소멸(b) / 끝까지 돌아 시간 초과(c).
        struct Held {
            const char* name;
            int a_until, c_until;
            bool want_filled;
            int at_lo, at_hi;
        };
        const Held cases[] = {
            {"32b held, subject lost, companion alive", 60, 1000, true, 61, 66},
            {"32b control: companion track gone", 60, 40, false, 61, 66},
            {"32c held, expired, companion alive", 1000, 1000, true, 142, 144},
            {"32c control: companion track gone", 1000, 40, false, 142, 144},
        };
        for (const Held& hc : cases) {
            auto p = baseParams();
            p.loiter_dwell_sec = 1.0f;
            p.settle_sec = 0.5f;          // 원을 도는 동안 정착 못 함
            GatedExtractor ex;
            FakeGallery gal;              // 비어 있음 → 해석되면 unknown-N + UnknownDetected (해석 시점의 증거)
            graph::SpatioTemporalGraph g(kW, kH, p, &ex, &gal);
            std::vector<std::pair<int, Event>> all;
            int a = -1, c = -1;
            for (int i = 0; i < 160; ++i) {
                ex.on = i > 32;
                std::vector<inference::Detection> d;
                if (i <= hc.a_until) {
                    const cv::Rect r = circleBox(i, 30);
                    d.push_back(det(r.x, r.y, r.width, r.height));
                }
                if (i <= hc.c_until) d.push_back(det(50, 550, 100, 150));
                for (auto& e : g.update(d, (i + 1) * kStep, frame)) all.emplace_back(i, std::move(e));
                if (i <= hc.a_until) a = d[0].track_id;
                if (i <= hc.c_until) c = d.back().track_id;
            }
            int at = -1, c_resolved_at = -1;
            const Event* en = nullptr;
            std::string c_pid;
            for (const auto& [i, e] : all) {
                if (e.type == EventType::Loitering && e.track_id == a && !en &&
                    std::get<graph::LoiteringData>(e.payload).phase == graph::LoiterPhase::Ended) {
                    en = &e;
                    at = i;
                }
                if (e.type == EventType::UnknownDetected && e.track_id == c && c_resolved_at < 0) {
                    c_resolved_at = i;
                    c_pid = e.profile_id;
                }
            }
            CHECK(en && at >= hc.at_lo && at <= hc.at_hi && frameIndex(en->timestamp_ns) == 32,
                  "%s: ENDED emitted at frame %d (want %d..%d), stamped at the last in-radius frame", hc.name, at,
                  hc.at_lo, hc.at_hi);
            CHECK(c_resolved_at > 32 && c_resolved_at < at && !c_pid.empty(),
                  "%s: C resolved after the snapshot and before the ENDED (frame %d)", hc.name, c_resolved_at);
            if (!en) continue;
            CHECK(ids(en->present) == std::vector<int>{c} && en->present[0].box == cv::Rect(50, 550, 100, 150),
                  "%s: present is still the snapshot list %s (want [%d])", hc.name, str(ids(en->present)).c_str(), c);
            if (en->present.size() != 1) continue;
            const auto& o = en->present[0];
            if (hc.want_filled)
                CHECK(o.profile_id == c_pid && !o.profile_known, "%s: companion identity filled ('%s', want '%s')",
                      hc.name, o.profile_id.c_str(), c_pid.c_str());
            else
                CHECK(o.profile_id.empty() && !o.profile_known,
                      "%s: companion keeps the snapshot identity (empty), got '%s'", hc.name, o.profile_id.c_str());
            CHECK(en->profile_id.empty(), "%s: the subject keeps its last in-radius identity (empty), got '%s'", hc.name,
                  en->profile_id.c_str());
        }
        // 32d: 지금 값이 주체와 같은 프로필인 동반은 채우지 않는다. A = profile-dad(프레임 0 에 해석). B 는 A 가 사라진 뒤에야
        //      해석되는데(추출기가 B 의 박스에는 L 뒤부터 답한다) 임베딩이 같아 비어 있는 profile-dad 로 붙는다(A 의 트랙은
        //      미관측이라 상호 배제에 걸리지 않는다). A 의 ENDED 에 "profile-dad 가 profile-dad 와 함께" 가 실리면 안 된다.
        {
            struct SameFace : graph::IReIdExtractor {
                bool late_on = false;
                std::optional<inference::ReIdEmbedding> extract(const cv::Mat&, const cv::Rect& box) override {
                    if (box.x >= 500 && !late_on) return std::nullopt;
                    inference::ReIdEmbedding e;
                    e.values.assign(16, 0.0f);
                    e.values[1] = 1.0f;
                    e.raw_norm = 1.0f;
                    return e;
                }
            };
            auto p = baseParams();
            p.loiter_dwell_sec = 0.5f;
            SameFace ex;
            FakeGallery gal;
            gal.by_bucket[1] = graph::ProfileMatch{"profile-dad", 0.99f, true};
            graph::SpatioTemporalGraph g(kW, kH, p, &ex, &gal);
            std::vector<Event> all;
            const int L = 9;
            int a = -1, b = -1;
            for (int i = 0; i < 16; ++i) {
                ex.late_on = i > L;
                std::vector<inference::Detection> d;
                if (i <= L) d.push_back(det(100, 100, 100, 250));     // A
                d.push_back(detB(i));                                  // B
                for (auto& e : g.update(d, (i + 1) * kStep, frame)) all.push_back(std::move(e));
                if (i <= L) a = d[0].track_id;
                b = d[i <= L ? 1 : 0].track_id;
            }
            const Event* en = findLoiter(all, a, graph::LoiterPhase::Ended);
            CHECK(g.reidStats().matched_known == 2 && g.reidStats().new_unknown == 0,
                  "32d: B resolved to A's profile after A was lost (matched known %lld want 2, new unknown %lld want 0)",
                  g.reidStats().matched_known, g.reidStats().new_unknown);
            checkBAt(en, b, L, "32d Ended");
            CHECK(en && en->profile_id == "profile-dad" && en->present.size() == 1 && en->present[0].profile_id.empty() &&
                      !en->present[0].profile_known,
                  "32d: a companion now resolved to the subject's own profile keeps the snapshot identity (subject '%s', "
                  "companion '%s' want empty)", en ? en->profile_id.c_str() : "-",
                  en && !en->present.empty() ? en->present[0].profile_id.c_str() : "-");
        }
    }

    // ================= 33: 가림으로 끊긴 체류 이어받기 (GRAPH_OCCLUSION_COVER_MIN) =================
    // 기본 Params(settle 1.0, dwell 3.0, min_seen 1.5, max_missed 2.0, merge 10, 2R = 128 px), 10 fps.
    //  A  : (600,300,100,250) 프레임 0..49 → STARTED 프레임 30. 프레임 50 부터 미검출 → 트랙 소멸 프레임 70.
    //  B  : (x,150,200,500) 프레임 33 부터 40 px/프레임 오른쪽으로, 프레임 49 에 x = b_x49 (660 → A 박스의 0.4 를 덮음,
    //       680 → 0.2). 프레임 49 에 관측 1.6 s(자격 있음). b_until 까지 지나간다: 60(기본) = 마지막 박스가 오른쪽 변에
    //       닿음 → 소멸(프레임 81)이 EXITED_FRAME = "나갔다". 59 = 변에 닿기 전에 사라짐 = 제자리 소멸.
    //       b_stops 면 프레임 49 의 자리에 멈춰 끝까지. b_miss_from..b_miss_until 은 미검출(트랙이 끊겨 새 id 로 돌아온다).
    //  A' : (new_x, 425 − new_h/2, 100, new_h) 프레임 new_from..new_until — A 트랙과 IoU < 0.3 이거나 A 소멸 뒤라 새 트랙이
    //       된다. new_walk > 0 이면 왼쪽에서 20 px/프레임으로 걸어 들어와 프레임 new_from + new_walk 에 new_x 에 멈춘다.
    //  Re-ID(reid): 박스 높이가 정체성 — 250 = profile-dad(A), 500 = profile-son(B), 252 = profile-mom, 그 밖(251) =
    //       갤러리에 없음 → 새 unknown. 기본 정책이라 해석은 트랙 생성 약 2.5 s 뒤(관측 1.5 s + 표본 3장).
    struct HeightExtractor : graph::IReIdExtractor {
        bool on = true;
        std::optional<inference::ReIdEmbedding> extract(const cv::Mat&, const cv::Rect& box) override {
            if (!on) return std::nullopt;
            inference::ReIdEmbedding e;
            e.values.assign(16, 0.0f);
            e.values[static_cast<std::size_t>(box.height % 16)] = 1.0f;
            e.raw_norm = 1.0f;
            return e;
        }
    };
    struct OcclCfg {
        int b_x49 = 660;
        bool b_stops = false;
        int b_until = 60;
        int b_miss_from = -1, b_miss_until = -1;
        int new_from = -1, new_until = 100000, new_x = 600, new_h = 250, new_walk = 0;
        bool a_drifts = false;        // 프레임 46..49 에 50 px/프레임 옮겨 가 떠남이 확정된 뒤(F2 보류) 사라진다
        bool a_walks_out = false;     // 프레임 46..60 에 B 와 나란히 40 px/프레임 걸어 오른쪽 변으로 나간다(B 에 덮인 채)
        bool a2 = false;              // 둘째로 앉은 사람 (760,300,100,250) 프레임 0..49 — 프레임 49 에 B 에 다 덮인다
        float cover_min = 0.3f;
        float max_missed = 2.0f;      // tracker 의 트랙 유지 시간 (미검출 뒤 소멸까지)
        int frames = 200;
        bool reid = false;
        int reid_until = 100000;      // 이 프레임까지만 임베딩을 낸다
        int remap_at = -1;            // 이 프레임 뒤에 remapProfile(profile-dad -> profile-papa)
        int forget_at = -1;           // 이 프레임 뒤에 forgetProfile(profile-dad)
        int end_obs_at = -1;          // 이 프레임 뒤에 endObservation() 하고 끝
        std::function<void(int, std::vector<inference::Detection>&)> extra;   // 그 밖의 검출
    };
    struct OcclRun {
        std::vector<std::pair<int, Event>> ev;
        graph::SpatioTemporalGraph::SettleStats st;
        int carried_at = -1;          // 처음 이어받은 프레임 (이벤트가 없어 계측으로 본다)
        int count(graph::LoiterPhase ph) const {
            int n = 0;
            for (const auto& [i, e] : ev)
                if (e.type == EventType::Loitering && std::get<graph::LoiteringData>(e.payload).phase == ph) ++n;
            return n;
        }
        // k 번째(0 부터) Loitering 이벤트와 나간 프레임
        const std::pair<int, Event>* nth(graph::LoiterPhase ph, int k) const {
            for (const auto& x : ev)
                if (x.second.type == EventType::Loitering &&
                    std::get<graph::LoiteringData>(x.second.payload).phase == ph && k-- == 0) return &x;
            return nullptr;
        }
        // episode seq 의 ENDED
        const std::pair<int, Event>* ended(std::uint64_t seq) const {
            for (const auto& x : ev)
                if (x.second.type == EventType::Loitering) {
                    const auto& d = std::get<graph::LoiteringData>(x.second.payload);
                    if (d.phase == graph::LoiterPhase::Ended && d.episode_seq == seq) return &x;
                }
            return nullptr;
        }
        // 판정 박스의 x 가 box_x 인 STARTED (앉은 사람을 자리로 구분)
        const std::pair<int, Event>* startedAt(int box_x) const {
            for (const auto& x : ev)
                if (x.second.type == EventType::Loitering && x.second.box.x == box_x &&
                    std::get<graph::LoiteringData>(x.second.payload).phase == graph::LoiterPhase::Started) return &x;
            return nullptr;
        }
        int transits(int track_id) const {
            int n = 0;
            for (const auto& [i, e] : ev) n += e.type == EventType::Transit && e.track_id == track_id;
            return n;
        }
        // 이벤트가 나간 순서(ev 안의 위치). 없으면 -1
        int pos(const std::pair<int, Event>* x) const { return x ? static_cast<int>(x - ev.data()) : -1; }
    };
    OcclRun runOccl(const OcclCfg& c) {
        graph::SpatioTemporalGraph::Params p{};
        p.occlusion_cover_min = c.cover_min;
        p.tracker.max_missed_sec = c.max_missed;
        HeightExtractor ex;
        FakeGallery gal;
        gal.by_bucket[250 % 16] = graph::ProfileMatch{"profile-dad", 0.99f, true};
        gal.by_bucket[500 % 16] = graph::ProfileMatch{"profile-son", 0.99f, true};
        gal.by_bucket[252 % 16] = graph::ProfileMatch{"profile-mom", 0.99f, true};
        graph::SpatioTemporalGraph g(kW, kH, p, c.reid ? &ex : nullptr, c.reid ? &gal : nullptr);
        const cv::Mat frame(kH, kW, CV_8UC3, cv::Scalar(0, 0, 0));
        OcclRun r;
        for (int i = 0; i < c.frames; ++i) {
            ex.on = i <= c.reid_until;
            std::vector<inference::Detection> d;
            if (i <= (c.a_walks_out ? 60 : 49)) {
                int ax = 600;
                if (c.a_drifts && i >= 46) ax += 50 * (i - 45);
                if (c.a_walks_out && i >= 46) ax += 40 * (i - 45);
                d.push_back(det(ax, 300, 100, 250));
            }
            if (c.a2 && i <= 49) d.push_back(det(760, 300, 100, 250));
            if (i >= 33 && (c.b_stops || i <= c.b_until) && !(i >= c.b_miss_from && i <= c.b_miss_until))
                d.push_back(det(c.b_x49 - 40 * (49 - std::min(i, c.b_stops ? 49 : i)), 150, 200, 500));
            if (c.new_from >= 0 && i >= c.new_from && i <= c.new_until)
                d.push_back(det(c.new_x - 20 * std::max(0, c.new_from + c.new_walk - i), 425 - c.new_h / 2, 100, c.new_h));
            if (c.extra) c.extra(i, d);
            for (auto& e : g.update(d, (i + 1) * kStep, c.reid ? frame : cv::Mat())) r.ev.emplace_back(i, std::move(e));
            if (r.carried_at < 0 && g.settleStats().occlusion_carried > 0) r.carried_at = i;
            if (i == c.remap_at) g.remapProfile("profile-dad", "profile-papa", true);
            if (i == c.forget_at) g.forgetProfile("profile-dad");
            if (i == c.end_obs_at) {
                for (auto& e : g.endObservation()) r.ev.emplace_back(i, std::move(e));
                break;
            }
        }
        if (c.end_obs_at < 0) g.endObservation();   // 열린 것을 닫아 계측을 맞춘다(이벤트는 보지 않는다)
        r.st = g.settleStats();
        CHECK(r.st.occlusion_held ==
                  r.st.occlusion_carried + r.st.occlusion_expired + r.st.occlusion_refused + r.st.occlusion_cut,
              "33: every hold ends one way — held %lld = carried %lld + expired %lld + refused %lld + cut %lld",
              r.st.occlusion_held, r.st.occlusion_carried, r.st.occlusion_expired, r.st.occlusion_refused,
              r.st.occlusion_cut);
        return r;
    }

    void testOcclusionCarryOver() {
        std::printf("[33] occlusion carry-over: an episode cut by an occluded track loss continues on the new track\n");
        using Ph = graph::LoiterPhase;
        const auto seq = [](const std::pair<int, Event>* x) {
            return x ? std::get<graph::LoiteringData>(x->second.payload).episode_seq : 0ULL;
        };
        const auto dwell = [](const std::pair<int, Event>* x) {
            return x ? std::get<graph::LoiteringData>(x->second.payload).dwell_sec : -1.0f;
        };
        const auto startNs = [](const std::pair<int, Event>* x) {
            return x ? std::get<graph::LoiteringData>(x->second.payload).episode_start_ns : 0ULL;
        };
        const auto tsFrame = [](const std::pair<int, Event>* x) { return x ? frameIndex(x->second.timestamp_ns) : -1; };
        const auto pid = [](const std::pair<int, Event>* x) { return x ? x->second.profile_id.c_str() : "-"; };
        // 한 episode 로 이어졌는가: STARTED 1, ENDED 1, 같은 seq, ENDED 는 다른(새) 트랙
        const auto oneEpisode = [&](const OcclRun& r) {
            const auto* st = r.nth(Ph::Started, 0);
            const auto* en = r.nth(Ph::Ended, 0);
            return r.count(Ph::Started) == 1 && r.count(Ph::Ended) == 1 && st && en && seq(en) == seq(st) &&
                   en->second.track_id != st->second.track_id && r.st.occlusion_carried == 1;
        };
        // 이어받지 않음: A 의 ENDED 가 원래 시각(프레임 49)으로 [lo, hi] 프레임에 나가고, 새 트랙은 at 프레임에 자기 STARTED 를
        // 평소 시각(판정 − 3.5 s)으로 낸다. ENDED 가 STARTED 보다 먼저 나간다.
        const auto refused = [&](const OcclRun& r, const char* name, int lo, int hi, int at) {
            const auto* st = r.nth(Ph::Started, 0);
            const auto* st2 = r.nth(Ph::Started, 1);
            const auto* en = st ? r.ended(seq(st)) : nullptr;
            CHECK(r.count(Ph::Started) == 2 && st && st2 && en && en->second.track_id == st->second.track_id &&
                      tsFrame(en) == 49 && en->first >= lo && en->first <= hi && std::fabs(dwell(en) - 4.9f) < 0.05f,
                  "%s: not carried over — A's ENDED at its original time (frame %d want 49, dwell %.2f want 4.9), "
                  "emitted at %d (want %d..%d), STARTED %d (want 2)", name, tsFrame(en), dwell(en), en ? en->first : -1,
                  lo, hi, r.count(Ph::Started));
            CHECK(st2 && en && st2->first == at && seq(st2) != seq(en) && st2->second.track_id != en->second.track_id &&
                      st2->second.timestamp_ns == (at + 1) * kStep - 3'500'000'000ULL &&
                      st2->second.judgedNs() == (at + 1) * kStep && r.pos(en) < r.pos(st2),
                  "%s: the new track sends its own STARTED as usual (emitted %d want %d, time %lld ms want %lld, after "
                  "the ENDED)", name, st2 ? st2->first : -1, at,
                  st2 ? static_cast<long long>(st2->second.timestamp_ns / 1'000'000ULL) : -1LL,
                  static_cast<long long>(((at + 1) * kStep - 3'500'000'000ULL) / 1'000'000ULL));
            CHECK(r.st.occlusion_held == 1 && r.st.occlusion_carried == 0 && r.st.occlusion_refused == 1 &&
                      r.st.occlusion_expired == 0,
                  "%s: stats held %lld carried %lld refused %lld expired %lld (want 1/0/1/0)", name, r.st.occlusion_held,
                  r.st.occlusion_carried, r.st.occlusion_refused, r.st.occlusion_expired);
        };
        CHECK(graph::SpatioTemporalGraph::Params{}.occlusion_cover_min == 0.3f, "33i: default occlusion_cover_min = 0.3");

        {   // a) B 는 오른쪽 변으로 나감(프레임 60, 소멸 81). A 소멸(프레임 70) 뒤 프레임 75 에 새 트랙 → 정착 85, 자격(관측
            //    1.5 s) 90 → 이어받음(가린 사람이 나갔으니 그 자리의 새 트랙은 가려졌던 사람). 프레임 130 까지 머묾.
            OcclCfg c;
            c.new_from = 75;
            c.new_until = 130;
            const OcclRun r = runOccl(c);
            const auto* st = r.nth(Ph::Started, 0);
            const auto* en = r.nth(Ph::Ended, 0);
            CHECK(r.count(Ph::Started) == 1 && r.count(Ph::Ended) == 1 && st && st->first == 30,
                  "33a: one episode — STARTED %d (want 1, frame %d want 30), ENDED %d (want 1)", r.count(Ph::Started),
                  st ? st->first : -1, r.count(Ph::Ended));
            CHECK(st && en && seq(en) == seq(st) && startNs(en) == startNs(st) && en->second.track_id != st->second.track_id,
                  "33a: the ENDED closes the same episode (seq %llu/%llu, same start) on the new track (%d -> %d)",
                  static_cast<unsigned long long>(seq(st)), static_cast<unsigned long long>(seq(en)),
                  st ? st->second.track_id : -1, en ? en->second.track_id : -1);
            // ENDED = 새 트랙의 마지막 반경 내 관측(프레임 130), 소멸 판정(프레임 151 근처)에 나감. 총 체류 = 프레임 0..130
            CHECK(en && tsFrame(en) == 130 && en->first >= 150 && en->first <= 152 && std::fabs(dwell(en) - 13.0f) < 0.05f,
                  "33a: ENDED stamped at the new track's last in-radius frame (%d want 130), emitted at %d, dwell %.2f "
                  "(want 13.0 — the whole stay)", tsFrame(en), en ? en->first : -1, dwell(en));
            CHECK(r.st.occlusion_held == 1 && r.st.occlusion_carried == 1 && r.st.occlusion_expired == 0 &&
                      r.st.occlusion_refused == 0 && r.st.occlusion_cut == 0 && r.carried_at == 90,
                  "33a: stats held %lld carried %lld expired %lld refused %lld cut %lld (want 1/1/0/0/0), carried over "
                  "at frame %d (want 90: settled and qualified)", r.st.occlusion_held, r.st.occlusion_carried,
                  r.st.occlusion_expired, r.st.occlusion_refused, r.st.occlusion_cut, r.carried_at);
        }
        {   // a2) 이어받은 정착에는 Transit 이 없다. 제자리에 생긴 새 트랙은 입장 구간이라 원래 Transit 이 없으므로(a 로는
            //     확인되지 않는다), 왼쪽(x 80)에서 걸어 들어와 프레임 101 에 그 자리에 멈추는 새 트랙으로 본다:
            //     끔이면 정착(프레임 109)에 Transit Settled 가 나가고, 켬이면 이어받아 나가지 않는다.
            OcclCfg c;
            c.new_from = 75;
            c.new_walk = 26;
            c.new_until = 160;
            const OcclRun r = runOccl(c);
            const auto* en = r.nth(Ph::Ended, 0);
            CHECK(oneEpisode(r) && tsFrame(en) == 160 && r.transits(en->second.track_id) == 0,
                  "33a2: a new track that walked in and settled there continues the episode without a Transit (STARTED "
                  "%d ENDED %d, ENDED frame %d want 160, transits %d want 0)", r.count(Ph::Started), r.count(Ph::Ended),
                  tsFrame(en), en ? r.transits(en->second.track_id) : -1);
            OcclCfg off = c;
            off.cover_min = 0.0f;
            const OcclRun r0 = runOccl(off);
            const auto* st2 = r0.nth(Ph::Started, 1);
            CHECK(r0.count(Ph::Started) == 2 && st2 && r0.transits(st2->second.track_id) == 1,
                  "33a2 control: off -> the same new track has its Transit Settled (%d want 1) and its own STARTED (%d "
                  "want 2)", st2 ? r0.transits(st2->second.track_id) : -1, r0.count(Ph::Started));
        }
        {   // b) 소급: 새 트랙이 프레임 52(옛 트랙이 아직 살아 있음, IoU 0.11)에 생겨 62 정착, 67 자격 → 옛 트랙 소멸(70)에
            //    이어받음. B 는 새 트랙이 생긴 뒤에도 보였다(프레임 59 까지 — 보류가 생기기 전의 관측) → 새 트랙은 B 가 아니다.
            //    B 의 소멸(프레임 80)을 기다리지 않고 보류가 생긴 프레임에 이어받는다.
            OcclCfg c;
            c.new_from = 52;
            c.new_x = 680;
            c.new_until = 130;
            c.b_until = 59;   // 변으로 나가지 않아도 된다: 새 트랙과 함께 보인 것으로 설명된다
            const OcclRun r = runOccl(c);
            const auto* st = r.nth(Ph::Started, 0);
            const auto* en = r.nth(Ph::Ended, 0);
            CHECK(r.count(Ph::Started) == 1 && r.count(Ph::Ended) == 1 && st && en && seq(en) == seq(st) &&
                      en->second.track_id != st->second.track_id && tsFrame(en) == 130 &&
                      std::fabs(dwell(en) - 13.0f) < 0.05f,
                  "33b: a new track already settled when the old one is removed continues the episode (STARTED %d, "
                  "ENDED %d, ENDED frame %d, dwell %.2f)", r.count(Ph::Started), r.count(Ph::Ended), tsFrame(en), dwell(en));
            CHECK(r.st.occlusion_held == 1 && r.st.occlusion_carried == 1 && r.carried_at == 70,
                  "33b: stats held %lld carried %lld (want 1/1), carried over at frame %d (want 70: the occluder was "
                  "seen after the new track appeared, before the hold existed)", r.st.occlusion_held,
                  r.st.occlusion_carried, r.carried_at);
        }
        {   // c) 대조군: 덮임 0.2 (< 0.3) → 소멸 프레임(70)에 ENDED(시각 = 프레임 49), 새 트랙은 자기 STARTED(프레임 105)
            OcclCfg c;
            c.b_x49 = 680;
            c.new_from = 75;
            const OcclRun r = runOccl(c);
            const auto* en = r.nth(Ph::Ended, 0);
            const auto* st2 = r.nth(Ph::Started, 1);
            CHECK(r.count(Ph::Started) == 2 && r.count(Ph::Ended) == 1 && en && en->first == 70 && tsFrame(en) == 49 &&
                      st2 && st2->first == 105 && seq(st2) != seq(en),
                  "33c: cover 0.2 -> ENDED at the loss as before (emitted %d want 70, stamped %d want 49), second STARTED "
                  "at %d (want 105)", en ? en->first : -1, tsFrame(en), st2 ? st2->first : -1);
            CHECK(r.st.occlusion_held == 0, "33c: nothing held (%lld)", r.st.occlusion_held);
        }
        {   // d) 가린 B 가 그 자리(A 의 자리에서 2R 안)에 멈춤 → 새 트랙이 아니라 이어받지 못함. 보류 10 s 뒤(프레임 149) ENDED.
            OcclCfg c;
            c.b_stops = true;
            const OcclRun r = runOccl(c);
            const auto* st = r.nth(Ph::Started, 0);
            const auto* stB = r.nth(Ph::Started, 1);
            const auto* en = r.nth(Ph::Ended, 0);
            CHECK(r.count(Ph::Started) == 2 && stB && st && stB->second.track_id != st->second.track_id &&
                      seq(stB) != seq(st),
                  "33d: the occluder that stops there opens its own episode (STARTED %d want 2)", r.count(Ph::Started));
            CHECK(r.count(Ph::Ended) == 1 && en && st && en->second.track_id == st->second.track_id && seq(en) == seq(st) &&
                      en->first == 149 && tsFrame(en) == 49,
                  "33d: A's episode is not taken over — ENDED after the hold (emitted %d want 149), original time "
                  "(frame %d want 49)", en ? en->first : -1, tsFrame(en));
            CHECK(r.st.occlusion_held == 1 && r.st.occlusion_carried == 0 && r.st.occlusion_expired == 1,
                  "33d: stats held %lld carried %lld expired %lld (want 1/0/1)", r.st.occlusion_held,
                  r.st.occlusion_carried, r.st.occlusion_expired);
        }
        {   // e) 새 트랙 없음 → 보류 시간 초과(마지막 관측 프레임 49 + 10 s = 프레임 149)에 ENDED, 시각·체류는 원래 값
            const OcclRun r = runOccl(OcclCfg{});
            const auto* en = r.nth(Ph::Ended, 0);
            CHECK(r.count(Ph::Started) == 1 && r.count(Ph::Ended) == 1 && en && en->first == 149 && tsFrame(en) == 49 &&
                      std::fabs(dwell(en) - 4.9f) < 0.05f,
                  "33e: no new track -> ENDED when the hold expires (emitted %d want 149), original time (frame %d want "
                  "49), dwell %.2f (want 4.9)", en ? en->first : -1, tsFrame(en), dwell(en));
            CHECK(r.st.occlusion_expired == 1 && r.st.occlusion_carried == 0, "33e: stats expired %lld carried %lld",
                  r.st.occlusion_expired, r.st.occlusion_carried);
        }
        {   // f) 새 트랙이 160 px 떨어진 곳(> 2R 128)에 정착 → 이어받지 못함: 자기 STARTED, A 의 ENDED 는 보류 뒤 원래 시각
            OcclCfg c;
            c.new_from = 75;
            c.new_x = 760;
            const OcclRun r = runOccl(c);
            const auto* st = r.nth(Ph::Started, 0);
            const auto* st2 = r.nth(Ph::Started, 1);
            const auto* en = r.nth(Ph::Ended, 0);
            CHECK(r.count(Ph::Started) == 2 && r.count(Ph::Ended) == 1 && st && st2 && en && seq(st2) != seq(st) &&
                      seq(en) == seq(st) && en->second.track_id == st->second.track_id && en->first == 149 &&
                      tsFrame(en) == 49,
                  "33f: a new track settling 160 px away does not continue (STARTED %d want 2, ENDED emitted %d want "
                  "149, stamped %d want 49)", r.count(Ph::Started), en ? en->first : -1, tsFrame(en));
            CHECK(r.st.occlusion_carried == 0 && r.st.occlusion_expired == 1 && r.st.occlusion_refused == 0,
                  "33f: stats carried %lld expired %lld refused %lld (a track elsewhere does not close the hold)",
                  r.st.occlusion_carried, r.st.occlusion_expired, r.st.occlusion_refused);
        }
        {   // g) 떠남 보류(F2) 중 소멸: A 가 프레임 46..49 에 옮겨 가(마지막 반경 내 = 46, 떠남 확정 49) 가려진 채 사라짐
            OcclCfg c;
            c.a_drifts = true;
            c.new_from = 75;
            c.new_until = 130;
            const OcclRun r = runOccl(c);
            const auto* st = r.nth(Ph::Started, 0);
            const auto* en = r.nth(Ph::Ended, 0);
            CHECK(r.count(Ph::Started) == 1 && r.count(Ph::Ended) == 1 && st && en && seq(en) == seq(st) &&
                      en->second.track_id != st->second.track_id && tsFrame(en) == 130 && r.st.occlusion_carried == 1,
                  "33g: a held (leave-pending) ENDED of an occluded loss is carried over too (STARTED %d, ENDED %d, "
                  "ENDED frame %d, carried %lld)", r.count(Ph::Started), r.count(Ph::Ended), tsFrame(en),
                  r.st.occlusion_carried);
            OcclCfg n = c;      // 새 트랙 없음 → 그 보류의 원래 시각(프레임 46)으로, 보류가 열린 때(프레임 49) + 10 s 에
            n.new_from = -1;
            const OcclRun r2 = runOccl(n);
            const auto* en2 = r2.nth(Ph::Ended, 0);
            CHECK(r2.count(Ph::Ended) == 1 && en2 && tsFrame(en2) == 46 && en2->first == 149,
                  "33g: not continued -> the pending ENDED keeps its time (frame %d want 46) and its deadline (emitted "
                  "%d want 149)", tsFrame(en2), en2 ? en2->first : -1);
        }
        {   // h) 새 트랙이 프레임 75..86 만 보임(정착은 했지만 관측 1.1 s — 자격 없음) → 이어받지 못함
            OcclCfg c;
            c.new_from = 75;
            c.new_until = 86;
            const OcclRun r = runOccl(c);
            const auto* st = r.nth(Ph::Started, 0);
            const auto* en = r.nth(Ph::Ended, 0);
            CHECK(r.count(Ph::Started) == 1 && r.count(Ph::Ended) == 1 && st && en &&
                      en->second.track_id == st->second.track_id && en->first == 149 && tsFrame(en) == 49 &&
                      r.st.occlusion_carried == 0,
                  "33h: a briefly seen new track does not continue the episode (ENDED emitted %d want 149, stamped %d "
                  "want 49, carried %lld)", en ? en->first : -1, tsFrame(en), r.st.occlusion_carried);
        }
        {   // i) 끔(0): a 와 같은 장면이 지금처럼 ENDED(프레임 70) + 둘째 STARTED
            OcclCfg c;
            c.cover_min = 0.0f;
            c.new_from = 75;
            c.new_until = 130;
            const OcclRun r = runOccl(c);
            const auto* en = r.nth(Ph::Ended, 0);
            CHECK(r.count(Ph::Started) == 2 && r.count(Ph::Ended) == 2 && en && en->first == 70 && r.st.occlusion_held == 0,
                  "33i: off -> ENDED at the loss and a second episode (STARTED %d ENDED %d, first ENDED emitted %d)",
                  r.count(Ph::Started), r.count(Ph::Ended), en ? en->first : -1);
        }
        {   // j) 이어받은 뒤의 정체성 = 새 트랙 자신의 값. A = profile-dad.
            //    새 트랙이 끝까지 미해석(Re-ID 가 프레임 49 뒤 꺼짐) → ENDED 의 정체성은 비어 있다(A 의 이름을 붙이지 않는다).
            OcclCfg c;
            c.reid = true;
            c.reid_until = 49;
            c.new_from = 75;
            c.new_until = 130;
            const OcclRun r = runOccl(c);
            const auto* st = r.nth(Ph::Started, 0);
            const auto* en = r.nth(Ph::Ended, 0);
            CHECK(st && st->second.profile_id == "profile-dad", "33j: STARTED carries A's identity ('%s')", pid(st));
            CHECK(oneEpisode(r) && en->second.profile_id.empty() && !en->second.profile_known,
                  "33j: carried over by a track that stays unresolved -> the ENDED has no identity ('%s' known=%d, "
                  "STARTED %d ENDED %d)", pid(en), en ? static_cast<int>(en->second.profile_known) : -1,
                  r.count(Ph::Started), r.count(Ph::Ended));
            // 이어받은(프레임 90) 뒤 A 의 프로필로 해석됨(프레임 100 근처) → 그 이름
            OcclCfg c1 = c;
            c1.reid_until = 100000;
            const OcclRun r1 = runOccl(c1);
            const auto* en1 = r1.nth(Ph::Ended, 0);
            CHECK(oneEpisode(r1) && en1->second.profile_id == "profile-dad" && en1->second.profile_known,
                  "33j: the carrying track resolved to A's profile -> the ENDED keeps it ('%s')", pid(en1));
            // 이어받은 뒤 다른 프로필(높이 252 → profile-mom)로 해석됨 → 새 트랙의 값(이미 이어받은 것은 되돌리지 않는다)
            OcclCfg c2 = c1;
            c2.new_h = 252;
            const OcclRun r2 = runOccl(c2);
            const auto* en2 = r2.nth(Ph::Ended, 0);
            CHECK(oneEpisode(r2) && en2->second.profile_id == "profile-mom",
                  "33j: resolved to another profile after the carry-over -> the ENDED reports the new track's identity "
                  "('%s', STARTED %d ENDED %d)", pid(en2), r2.count(Ph::Started), r2.count(Ph::Ended));
            // 이어받은 episode 의 remap · forget (프레임 110, Re-ID 는 105 뒤 꺼짐 — 다시 해석되지 않게): 새 트랙의 값을 따라간다
            OcclCfg c3 = c1;
            c3.reid_until = 105;
            c3.remap_at = 110;
            const OcclRun r3 = runOccl(c3);
            const auto* en3 = r3.nth(Ph::Ended, 0);
            CHECK(oneEpisode(r3) && en3->second.profile_id == "profile-papa" && en3->second.profile_known,
                  "33j: remapProfile after the carry-over reaches the carried episode's ENDED ('%s')", pid(en3));
            OcclCfg c4 = c1;
            c4.reid_until = 105;
            c4.forget_at = 110;
            const OcclRun r4 = runOccl(c4);
            const auto* en4 = r4.nth(Ph::Ended, 0);
            CHECK(oneEpisode(r4) && en4->second.profile_id.empty() && !en4->second.profile_known,
                  "33j: forgetProfile after the carry-over empties the carried episode's ENDED ('%s')", pid(en4));
        }
        {   // k) 보류 중 프로필 병합(remap) → 보류 ENDED 도 새 id. 보류 중 삭제(forget) → 빈 값. 보류 중 관측 단절 → 그 ENDED 가
            //    나간다(observation_cut 아님).
            OcclCfg c;
            c.reid = true;
            c.remap_at = 100;
            const OcclRun r = runOccl(c);
            const auto* en = r.nth(Ph::Ended, 0);
            CHECK(en && en->first == 149 && en->second.profile_id == "profile-papa" && en->second.profile_known,
                  "33k: remapProfile reaches the held ENDED ('%s')", pid(en));
            OcclCfg cf;
            cf.reid = true;
            cf.forget_at = 100;
            const OcclRun rf = runOccl(cf);
            const auto* enf = rf.nth(Ph::Ended, 0);
            CHECK(rf.count(Ph::Ended) == 1 && enf && enf->first == 149 && tsFrame(enf) == 49 &&
                      enf->second.profile_id.empty() && !enf->second.profile_known,
                  "33k: forgetProfile during the hold empties the held ENDED ('%s', emitted %d want 149)", pid(enf),
                  enf ? enf->first : -1);
            // 삭제된 뒤에는 Re-ID 증거의 기준(episode 의 프로필)이 없다: B 가 제자리에서 사라졌고(b_until 59) 새 트랙이
            // profile-dad 로 해석돼도(프레임 100 근처) 이어받지 못한다 → 새 트랙의 STARTED 판정(프레임 105)에 닫힌다.
            OcclCfg cf2 = cf;
            cf2.forget_at = 72;
            cf2.b_until = 59;
            cf2.new_from = 75;
            const OcclRun rf2 = runOccl(cf2);
            const auto* enf2 = rf2.nth(Ph::Ended, 0);
            CHECK(rf2.count(Ph::Started) == 2 && enf2 && enf2->first == 105 && tsFrame(enf2) == 49 &&
                      enf2->second.profile_id.empty() && rf2.st.occlusion_refused == 1,
                  "33k: after forgetProfile there is no profile to match -> not carried over (STARTED %d want 2, ENDED "
                  "emitted %d want 105, '%s', refused %lld)", rf2.count(Ph::Started), enf2 ? enf2->first : -1, pid(enf2),
                  rf2.st.occlusion_refused);
            OcclCfg c2;
            c2.end_obs_at = 100;
            const OcclRun r2 = runOccl(c2);
            const auto* en2 = r2.nth(Ph::Ended, 0);
            CHECK(r2.count(Ph::Ended) == 1 && en2 && en2->first == 100 && tsFrame(en2) == 49 &&
                      !std::get<graph::LoiteringData>(en2->second.payload).observation_cut,
                  "33k: endObservation flushes the held ENDED (emitted %d want 100, stamped %d want 49, not an "
                  "observation cut)", en2 ? en2->first : -1, tsFrame(en2));
            CHECK(r2.st.occlusion_held == 1 && r2.st.occlusion_cut == 1 && r2.st.ended_lost == 0,
                  "33k: stats held %lld cut %lld, F2 lost %lld (want 1/1/0)", r2.st.occlusion_held, r2.st.occlusion_cut,
                  r2.st.ended_lost);
        }
        {   // l) 가려진 채 좌·우 변으로 나간 트랙은 보류하지 않는다: A 가 프레임 46..60 에 B 에 다 덮인 채 오른쪽 변까지 걸어가
            //    사라짐(떠남 확정 = F2 보류 중) → 소멸(프레임 81)에 EXITED_FRAME 과 ENDED 가 바로 나간다. 그 뒤 A 의 자리에
            //    생긴 새 트랙은 자기 STARTED.
            OcclCfg c;
            c.a_walks_out = true;
            c.new_from = 85;
            const OcclRun r = runOccl(c);
            const auto* st = r.nth(Ph::Started, 0);
            const auto* en = r.nth(Ph::Ended, 0);
            CHECK(r.st.occlusion_held == 0 && st && en && en->second.track_id == st->second.track_id &&
                      en->first >= 80 && en->first <= 82 && tsFrame(en) >= 45 && tsFrame(en) <= 47 &&
                      r.transits(st->second.track_id) == 1,
                  "33l: an occluded loss at the left/right edge is not held (held %lld want 0, ENDED emitted %d want "
                  "80..82, stamped %d want 45..47, EXITED %d want 1)", r.st.occlusion_held, en ? en->first : -1,
                  tsFrame(en), st ? r.transits(st->second.track_id) : -1);
            CHECK(r.count(Ph::Started) == 2, "33l: the new track at A's place opens its own episode (STARTED %d want 2)",
                  r.count(Ph::Started));
        }
        {   // m) S1 — 가린 B 가 그 자리에 선 채 B 의 트랙도 끊김(프레임 50..72 미검출 → A 와 함께 프레임 70 에 소멸), 프레임 73 에
            //    새 id B′ 로 다시 잡힘. B′ 는 "새 트랙"이고 A 의 자리 2R 안에 정착하지만 가린 사람의 행방이 설명되지 않는다
            //    → 이어받지 않는다: B′ 의 STARTED 판정(프레임 103)에 A 의 ENDED 가 원래 시각으로, B′ 는 자기 STARTED.
            OcclCfg c;
            c.b_stops = true;
            c.b_miss_from = 50;
            c.b_miss_until = 72;
            refused(runOccl(c), "33m S1 (occluder's own track broke)", 103, 103, 103);
            // Re-ID 가 켜져 있으면 B′ 가 B 의 프로필(profile-son)로 해석되는 순간(프레임 98 근처) 닫힌다. ENDED 는 A 의 이름.
            OcclCfg c2 = c;
            c2.reid = true;
            const OcclRun r2 = runOccl(c2);
            refused(r2, "33m S1 with Re-ID (new track resolves to the occluder's profile)", 95, 102, 103);
            const auto* st2 = r2.nth(Ph::Started, 1);
            const auto* en2 = r2.nth(Ph::Ended, 0);
            CHECK(en2 && st2 && en2->second.profile_id == "profile-dad" && st2->second.profile_id == "profile-son",
                  "33m: the ENDED is A's ('%s' want profile-dad), the STARTED is B's ('%s' want profile-son)", pid(en2),
                  pid(st2));
        }
        {   // n) 가린 B 가 변에 닿기 전에 사라짐(b_until 59 = 제자리 소멸, 프레임 80) + A 의 자리에 새 트랙(프레임 75, 정착 85,
            //    자격 90, STARTED 판정 105, Re-ID 해석 100 근처). 소거가 안 되므로 Re-ID 양성 증거만 이어받는다.
            OcclCfg c;
            c.b_until = 59;
            c.new_from = 75;
            c.new_until = 160;
            refused(runOccl(c), "33n no Re-ID, occluder vanished in place", 105, 105, 105);
            OcclCfg cd = c;      // A 의 프로필로 해석 → 그 프레임에 이어받음
            cd.reid = true;
            const OcclRun rd = runOccl(cd);
            const auto* end = rd.nth(Ph::Ended, 0);
            CHECK(oneEpisode(rd) && tsFrame(end) == 160 && end->second.profile_id == "profile-dad" &&
                      rd.st.occlusion_refused == 0,
                  "33n: the new track resolved to the episode's profile -> carried over (STARTED %d ENDED %d, ENDED "
                  "frame %d want 160, '%s')", rd.count(Ph::Started), rd.count(Ph::Ended), tsFrame(end), pid(end));
            OcclCfg cn = cd;     // 새 unknown 으로 해석 → 증거 아님 → STARTED 판정 때 이어받지 않음
            cn.new_h = 251;
            const OcclRun rn = runOccl(cn);
            refused(rn, "33n new unknown is not evidence", 105, 105, 105);
            const auto* stn = rn.nth(Ph::Started, 1);
            CHECK(stn && stn->second.profile_id == "unknown-1", "33n: the new track is a NEW unknown ('%s')", pid(stn));
            OcclCfg cm = cd;     // 다른 기존 프로필(profile-mom)로 해석 → 그 프레임에 닫힘
            cm.new_h = 252;
            refused(runOccl(cm), "33n resolved to another existing profile", 95, 104, 105);
        }
        {   // o) 소거가 되는 경우(B 는 변으로 나감)의 Re-ID: 새 트랙이 걸어 들어와(프레임 75..101, 해석 100 근처) 해석된 뒤
            //    정착(프레임 109 — 멈추기 두 프레임 전부터 반경 안)한다.
            OcclCfg c;
            c.reid = true;
            c.new_from = 75;
            c.new_walk = 26;
            c.new_until = 160;
            c.new_h = 251;       // 새 unknown → 막지 않는다
            const OcclRun rn = runOccl(c);
            const auto* enn = rn.nth(Ph::Ended, 0);
            CHECK(oneEpisode(rn) && enn->second.profile_id == "unknown-1" && !enn->second.profile_known,
                  "33o: a NEW unknown does not block the carry-over when the occluder is accounted for (STARTED %d "
                  "ENDED %d, '%s' want unknown-1)", rn.count(Ph::Started), rn.count(Ph::Ended), pid(enn));
            const auto blocked = [&](int h, const char* name) {
                OcclCfg cb = c;
                cb.new_h = h;
                const OcclRun r = runOccl(cb);
                const auto* st = r.nth(Ph::Started, 0);
                const auto* st2 = r.nth(Ph::Started, 1);
                const auto* en = st ? r.ended(seq(st)) : nullptr;
                CHECK(r.count(Ph::Started) == 2 && en && st2 && en->second.track_id == st->second.track_id &&
                          tsFrame(en) == 49 && en->first == 109 && st2->first == 129 &&
                          r.transits(st2->second.track_id) == 1 && r.st.occlusion_refused == 1 &&
                          r.st.occlusion_carried == 0,
                      "33o: %s -> blocked even though the occluder left (STARTED %d want 2, A's ENDED emitted %d want "
                      "109 stamped %d want 49, own STARTED at %d want 129, Transit %d want 1, refused %lld)", name,
                      r.count(Ph::Started), en ? en->first : -1, tsFrame(en), st2 ? st2->first : -1,
                      st2 ? r.transits(st2->second.track_id) : -1, r.st.occlusion_refused);
            };
            blocked(500, "resolved to the occluder's profile");
            blocked(252, "resolved to another existing profile");
            c.new_h = 250;
            const OcclRun rd = runOccl(c);
            CHECK(oneEpisode(rd) && rd.nth(Ph::Ended, 0)->second.profile_id == "profile-dad",
                  "33o: resolved to the episode's profile -> carried over (STARTED %d ENDED %d)", rd.count(Ph::Started),
                  rd.count(Ph::Ended));
        }
        {   // p) 12/3 파일 4 의 151.5 s 모양: B 가 오른쪽 변으로 나가고(마지막 관측 프레임 60) 바로 다음 프레임(61)에 가려졌던
            //    사람이 새 트랙으로 잡힌다. B 는 새 트랙이 생긴 뒤 관측되지 않았지만 변으로 나갔다 → B 의 소멸(프레임 81)에
            //    나간 것이 확인되면 이어받는다(새 트랙의 STARTED 판정 91 보다 앞).
            OcclCfg c;
            c.new_from = 61;
            c.new_x = 680;
            c.new_until = 130;
            const OcclRun r = runOccl(c);
            const auto* en = r.nth(Ph::Ended, 0);
            CHECK(oneEpisode(r) && tsFrame(en) == 130 && std::fabs(dwell(en) - 13.0f) < 0.05f && r.carried_at == 81,
                  "33p: the occluder left by the edge one frame before the new track appeared -> carried over (STARTED "
                  "%d ENDED %d, ENDED frame %d, dwell %.2f) when its exit is known (frame %d want 81)",
                  r.count(Ph::Started), r.count(Ph::Ended), tsFrame(en), dwell(en), r.carried_at);
            // 대조: 같은 간격인데 B 가 변에 닿기 전에 사라짐(마지막 관측 59, 새 트랙 60) → 이어받지 않음(STARTED 판정 90)
            OcclCfg c2 = c;
            c2.b_until = 59;
            c2.new_from = 60;
            refused(runOccl(c2), "33p control (occluder vanished short of the edge)", 90, 90, 90);
        }
        {   // q) 보류 2개 + 새 트랙 1개. A1 (600) 과 A2 (760) 가 함께 앉아 있다가 B 에 가려져(0.4 / 1.0) 함께 사라짐.
            //    새 트랙은 두 자리 모두 2R 안. 가까운 자리의 episode 를 이어받고 다른 보류는 그대로 남아 시간 초과로 닫힌다.
            const auto two = [&](int new_x, int b_until) {
                OcclCfg c;
                c.a2 = true;
                c.new_from = 75;
                c.new_x = new_x;
                c.new_until = 130;
                c.b_until = b_until;
                return runOccl(c);
            };
            {   // A2 에 가깝다(40 px 대 120 px) → 늦게 열린 episode 여도 A2 의 것
                const OcclRun r = two(720, 60);
                const auto* s1 = r.startedAt(600);
                const auto* s2 = r.startedAt(760);
                const auto* e1 = r.ended(seq(s1));
                const auto* e2 = r.ended(seq(s2));
                CHECK(r.count(Ph::Started) == 2 && r.count(Ph::Ended) == 2 && s1 && s2 && e1 && e2 &&
                          e2->second.track_id != s2->second.track_id && tsFrame(e2) == 130 &&
                          e1->second.track_id == s1->second.track_id && tsFrame(e1) == 49 && e1->first == 149,
                      "33q: the new track takes the nearer hold (A2's ENDED on the new track at frame %d want 130; A1's "
                      "ENDED stamped %d want 49, emitted %d want 149; STARTED %d ENDED %d)", tsFrame(e2), tsFrame(e1),
                      e1 ? e1->first : -1, r.count(Ph::Started), r.count(Ph::Ended));
                CHECK(r.st.occlusion_held == 2 && r.st.occlusion_carried == 1 && r.st.occlusion_expired == 1 &&
                          r.st.occlusion_refused == 0,
                      "33q: stats held %lld carried %lld expired %lld refused %lld (want 2/1/1/0)", r.st.occlusion_held,
                      r.st.occlusion_carried, r.st.occlusion_expired, r.st.occlusion_refused);
            }
            {   // 두 자리에서 같은 거리(80 px) → 오래된 episode(작은 seq)
                const OcclRun r = two(680, 60);
                const auto* s1 = r.startedAt(600);
                const auto* s2 = r.startedAt(760);
                const auto* old_s = seq(s1) < seq(s2) ? s1 : s2;
                const auto* new_s = seq(s1) < seq(s2) ? s2 : s1;
                const auto* eo = r.ended(seq(old_s));
                const auto* en = r.ended(seq(new_s));
                CHECK(s1 && s2 && eo && en && seq(s1) != seq(s2) && eo->second.track_id != old_s->second.track_id &&
                          tsFrame(eo) == 130 && en->second.track_id == new_s->second.track_id && en->first == 149,
                      "33q: equal distance -> the older episode is taken (its ENDED at frame %d want 130 on the new "
                      "track; the other emitted %d want 149)", tsFrame(eo), en ? en->first : -1);
            }
            {   // 가를 수 없음(B 가 제자리에서 사라짐) → 새 트랙의 STARTED 판정(프레임 105)에 두 보류 모두 닫힌다
                const OcclRun r = two(680, 59);
                const auto* s1 = r.startedAt(600);
                const auto* s2 = r.startedAt(760);
                const auto* e1 = r.ended(seq(s1));
                const auto* e2 = r.ended(seq(s2));
                CHECK(r.count(Ph::Started) == 3 && e1 && e2 && e1->first == 105 && e2->first == 105 &&
                          tsFrame(e1) == 49 && tsFrame(e2) == 49 && r.st.occlusion_held == 2 &&
                          r.st.occlusion_refused == 2 && r.st.occlusion_carried == 0,
                      "33q: undecidable -> both holds close at the new track's STARTED (STARTED %d want 3, ENDED "
                      "emitted %d/%d want 105, refused %lld want 2)", r.count(Ph::Started), e1 ? e1->first : -1,
                      e2 ? e2->first : -1, r.st.occlusion_refused);
            }
        }
        {   // r) 연쇄: A → 새 트랙 N1(프레임 75..136, 이어받음 90) → N1 도 지나가는 C 에 가려져(프레임 136 에 0.4) 사라짐 →
            //    C 는 오른쪽 변으로 나감(프레임 147) → 새 트랙 N2(프레임 160..200)가 다시 이어받음. STARTED 1, ENDED 1.
            OcclCfg c;
            c.new_from = 75;
            c.new_until = 136;
            c.frames = 240;
            c.extra = [](int i, std::vector<inference::Detection>& d) {
                if (i >= 120 && i <= 147) d.push_back(det(660 - 40 * (136 - i), 150, 200, 500));   // C
                if (i >= 160 && i <= 200) d.push_back(det(600, 300, 100, 250));                    // N2
            };
            const OcclRun r = runOccl(c);
            const auto* st = r.nth(Ph::Started, 0);
            const auto* en = r.nth(Ph::Ended, 0);
            CHECK(r.count(Ph::Started) == 1 && r.count(Ph::Ended) == 1 && st && en && seq(en) == seq(st) &&
                      startNs(en) == startNs(st) && tsFrame(en) == 200 && std::fabs(dwell(en) - 20.0f) < 0.05f,
                  "33r: chained carry-over keeps one episode (STARTED %d ENDED %d, ENDED frame %d want 200, dwell %.2f "
                  "want 20.0)", r.count(Ph::Started), r.count(Ph::Ended), tsFrame(en), dwell(en));
            CHECK(r.st.occlusion_held == 2 && r.st.occlusion_carried == 2, "33r: stats held %lld carried %lld (want 2/2)",
                  r.st.occlusion_held, r.st.occlusion_carried);
        }
        {   // s) 가린 트랙이 둘: 지나가는 B(0.4, 변으로 나감)와 옆에 서 있던 B2(0.5, 프레임 22..49 뒤 제자리에서 사라짐).
            //    둘 다 설명돼야 한다 — B2 의 조각일 수 있으므로 이어받지 않는다(B 만 있으면 a 처럼 이어받는다).
            OcclCfg c;
            c.new_from = 75;
            c.extra = [](int i, std::vector<inference::Detection>& d) {
                if (i >= 22 && i <= 49) d.push_back(det(650, 250, 150, 350));
            };
            refused(runOccl(c), "33s two occluders, one vanished in place", 105, 105, 105);
        }
        {   // u) 가린 B 의 트랙이 미관측인 채 아직 살아 있다(지워지지 않음) + Re-ID 없음. 트랙 유지 5 s(> dwell 3 s — 기본값
            //    2 s 로는 생기지 않는 순서): A 소멸 프레임 100, B 는 프레임 59 뒤 미검출(변에 닿지 않음) → 소멸 110.
            //    새 트랙(프레임 75, x 680 — A 의 얼린 박스와 IoU 0.11)의 STARTED 판정(프레임 105)에 B 의 행방은 미정이다
            //    (나가지도, 새 트랙 뒤에 보이지도 않음) → 가를 수 없으므로 이어받지 않는다: A 의 ENDED 원래 시각, 자기 STARTED.
            OcclCfg c;
            c.max_missed = 5.0f;
            c.b_until = 59;
            c.new_from = 75;
            c.new_x = 680;
            c.new_until = 130;
            refused(runOccl(c), "33u occluder alive but unobserved at the STARTED frame", 105, 105, 105);
            // 대조: B 가 프레임 104 에 같은 자리에서 다시 검출됨 → 같은 트랙(아직 살아 있었다)의 관측이 새 트랙 생성 뒤다
            // → 소거 성립 → 그 프레임에 이어받는다. (트랙이 이미 지워졌다면 새 id 라 가린 트랙의 관측이 아니다.)
            OcclCfg c2 = c;
            c2.extra = [](int i, std::vector<inference::Detection>& d) {
                if (i == 104) d.push_back(det(660 + 40 * 10, 150, 200, 500));
            };
            const OcclRun r2 = runOccl(c2);
            CHECK(oneEpisode(r2) && r2.carried_at == 104 && r2.st.occlusion_refused == 0,
                  "33u control: the occluder's live track observed again at frame 104 -> carried over there (STARTED %d "
                  "ENDED %d, carried at %d want 104, refused %lld)", r2.count(Ph::Started), r2.count(Ph::Ended),
                  r2.carried_at, r2.st.occlusion_refused);
        }
        {   // v) 새 트랙 둘이 같은 프레임(90: 둘 다 정착 + 자격)에 한 보류의 후보 → 낮은 track_id 가 이어받는다(트랙별 판정은
            //    track_id 순 — tracker 의 unordered_map 순회 순서와 무관). B 는 변으로 나감(a 와 같음). 두 트랙은 A 의 자리에서
            //    같은 거리(50 px): 왼쪽 (550) · 오른쪽 (650), 프레임 75..130. id 는 생긴 프레임의 검출 순서대로 붙는다.
            //    순회 순서를 흔들려고 검출 순서를 바꾸고, 프레임 74 에만 보이는 조각 트랙 fill 개로 map 의 모양도 바꾼다.
            for (const int fill : {0, 1, 5, 12}) {
                for (const bool right_first : {false, true}) {
                    OcclCfg c;
                    c.extra = [fill, right_first](int i, std::vector<inference::Detection>& d) {
                        if (i == 74)
                            for (int k = 0; k < fill; ++k) d.push_back(det(20 + 60 * k, 10, 30, 60));
                        if (i < 75 || i > 130) return;
                        d.push_back(det(right_first ? 650 : 550, 300, 100, 250));
                        d.push_back(det(right_first ? 550 : 650, 300, 100, 250));
                    };
                    const OcclRun r = runOccl(c);
                    const auto* st = r.nth(Ph::Started, 0);
                    const auto* st2 = r.nth(Ph::Started, 1);
                    const auto* en = st ? r.ended(seq(st)) : nullptr;
                    const int want_x = right_first ? 650 : 550;
                    CHECK(r.count(Ph::Started) == 2 && r.count(Ph::Ended) == 2 && st && st2 && en &&
                              r.st.occlusion_held == 1 && r.st.occlusion_carried == 1 && r.carried_at == 90 &&
                              st2->first == 105 && seq(st2) != seq(st) &&
                              en->second.track_id != st->second.track_id && en->second.track_id < st2->second.track_id &&
                              en->second.box.x == want_x && st2->second.box.x == 1200 - want_x,
                          "33v fill %d %s first: two new tracks qualify for one hold in the same frame -> the lower "
                          "track_id carries it (carrier trk %d at x %d want %d, the other trk %d sends its own STARTED "
                          "at %d want 105; carried at %d want 90, STARTED %d ENDED %d)", fill,
                          right_first ? "right" : "left", en ? en->second.track_id : -1, en ? en->second.box.x : -1,
                          want_x, st2 ? st2->second.track_id : -1, st2 ? st2->first : -1, r.carried_at,
                          r.count(Ph::Started), r.count(Ph::Ended));
                }
            }
        }
        {   // w) Fall 직후 억제(fall_transit_suppress_sec) 중의 소멸. X 는 (400,100) 에 서 있다가(STARTED) 프레임 17 에 넘어져
            //    누운 채 왼쪽 변까지 밀려가(프레임 26, x 0) 사라진다. 그 마지막 박스의 0.41 을 서 있는 O (20,100,90,400) 가 덮는다.
            //    억제 중이면 이 소멸은 EXITED_FRAME 을 내지 않는다(29e: 누운 박스가 변에 닿은 것은 "나갔다"가 아니다). 보류를
            //    하지 않는 조건은 "그 소멸이 EXITED_FRAME 을 내는가"와 같은 식(lossExitsFrame)이므로 → 떠난 증거가 없는
            //    가려진 소멸 = 보류한다. 의도된 동작: 넘어진 사람은 그 자리에 있을 가능성이 크고, 못 이으면 ENDED 가 원래
            //    시각으로 보류 시간 뒤에 나갈 뿐이다. 억제를 끄면 같은 소멸이 EXITED_FRAME 을 내고 보류하지 않는다.
            for (const float sup : {5.0f, 0.0f}) {
                auto p = baseParams();
                p.loiter_dwell_sec = 1.0f;
                p.fall_transit_suppress_sec = sup;
                graph::SpatioTemporalGraph g(kW, kH, p);
                int x_id = -1, falls = 0, exited = 0, ended = 0, ended_at = -1, ended_ts = -1, started = 0;
                for (int i = 0; i < 140; ++i) {
                    std::vector<inference::Detection> d;
                    if (i <= 26) {
                        const cv::Rect b = fallBox(i - 10, 400, -40, 9);
                        d.push_back(det(std::max(0, b.x), b.y, b.width, b.height));
                    }
                    d.push_back(det(20, 100, 90, 400));
                    for (auto& e : g.update(d, (i + 1) * kStep)) {
                        if (e.track_id != x_id) continue;
                        if (e.type == EventType::Fall) ++falls;
                        if (e.type == EventType::Transit &&
                            std::get<graph::TransitData>(e.payload).end == graph::TransitEnd::ExitedFrame) ++exited;
                        if (e.type != EventType::Loitering) continue;
                        if (std::get<graph::LoiteringData>(e.payload).phase == Ph::Started) ++started;
                        if (std::get<graph::LoiteringData>(e.payload).phase == Ph::Ended) {
                            ++ended;
                            ended_at = i;
                            ended_ts = frameIndex(e.timestamp_ns);
                        }
                    }
                    if (i == 0) x_id = d[0].track_id;
                }
                const auto st = g.settleStats();
                if (sup > 0.0f)
                    // 보류: 마지막 관측(프레임 26) + 10 s = 프레임 126 에 ENDED, 시각은 마지막 반경 내 관측(프레임 16 — 서 있던 자리)
                    CHECK(falls == 1 && started == 1 && exited == 0 && ended == 1 && ended_at == 126 && ended_ts == 16 &&
                              st.occlusion_held == 1 && st.occlusion_expired == 1 && st.transit_after_fall >= 1,
                          "33w: lost at the edge while the Fall suppression is active and covered -> no EXITED_FRAME "
                          "(%d), so the ENDED is held (held %lld) and goes out when the hold expires (ENDED %d at frame "
                          "%d want 126, stamped %d want 16; falls %d, STARTED %d, expired %lld)", exited,
                          st.occlusion_held, ended, ended_at, ended_ts, falls, started, st.occlusion_expired);
                else
                    CHECK(falls == 1 && started == 1 && exited == 1 && ended == 1 && ended_at == 30 && ended_ts == 16 &&
                              st.occlusion_held == 0,
                          "33w control: suppression off -> the same loss is an EXITED_FRAME (%d want 1) and is not held "
                          "(held %lld): ENDED at the loss (%d at frame %d want 30, stamped %d want 16)", exited,
                          st.occlusion_held, ended, ended_at, ended_ts);
            }
        }
        {   // t) 시작할 때의 설정 경고: 트랙 유지 시간이 dwell 이상이면 새 트랙의 STARTED 가 옛 트랙의 소멸보다 먼저 나갈 수
            //    있고, 병합 창 이상이면 보류 자체가 없다.
            const auto warns = [](float max_missed, float cover_min, const char* needle) {
                LogCapture cap;
                graph::SpatioTemporalGraph::Params p{};
                p.tracker.max_missed_sec = max_missed;
                p.occlusion_cover_min = cover_min;
                graph::SpatioTemporalGraph g(kW, kH, p);
                return cap.count(needle);
            };
            const char* kDwell = "TRACKER_MAX_MISSED_SEC(3) >= GRAPH_LOITER_DWELL_SEC(3)";
            const char* kMerge = "TRACKER_MAX_MISSED_SEC(10) >= GRAPH_LOITER_MERGE_SEC(10)";
            CHECK(warns(3.0f, 0.3f, kDwell) == 1 && warns(10.0f, 0.3f, kMerge) == 1,
                  "33t: a warning when max_missed >= dwell (%zu want 1) and when max_missed >= merge window (%zu want 1)",
                  warns(3.0f, 0.3f, kDwell), warns(10.0f, 0.3f, kMerge));
            CHECK(warns(2.0f, 0.3f, "TRACKER_MAX_MISSED_SEC") == 0 && warns(3.0f, 0.0f, "TRACKER_MAX_MISSED_SEC") == 0,
                  "33t: no warning with the defaults (%zu) or with carry-over off (%zu)",
                  warns(2.0f, 0.3f, "TRACKER_MAX_MISSED_SEC"), warns(3.0f, 0.0f, "TRACKER_MAX_MISSED_SEC"));
        }
    }

}  // namespace

int main() {
    spdlog::set_level(spdlog::level::warn);   // graph info 로그 숨김
    testSnapshot();
    testLoiterEnded();
    testExitedFrame();
    testEndObservation();
    testReobserved();
    testLeaveAndSettle();
    testClassFlip();
    testSwitchLog();
    testClassGate();
    testGroupNms();
    testFragmentation();
    testFragmentationReview();
    testPlaces();
    testPlacesReview();
    testTrackTimeout();
    testPlacesReview3();
    testBoxRadius();
    testBoxRadiusF1Scope();
    testReIdOverlapGate();
    testReIdReviewFollowups();
    testOnsetTimes();
    testFacePhoto();
    testProfileSyncGraph();
    testFar2DMove();
    testFar2DMore();
    testUnknownScene();
    testExitEdges();
    testMinSeen();
    testFallTransitSuppress();
    testFallTransitionMin();
    testTransitDepartureTime();
    testDefaultParamsScenario();
    testCompanionIdentityRefresh();
    testOcclusionCarryOver();
#ifdef USE_GRPC
    testMapper();
    testClipHeaderMapper();
    testProfileChangeMapper();
#else
    std::printf("[8] skipped (USE_GRPC=OFF)\n");
#endif
    std::printf("\nscene_check: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
