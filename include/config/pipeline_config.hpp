#pragma once
#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace edge::config {

struct PipelineConfig
{
    std::string pipeline_str;
    // 클립 분기 없는 같은 파이프라인. 기본 파이프라인 생성이 실패하면(x264enc 미설치 등)
    // FrameGrabber 가 이걸로 재시도 → 클립만 꺼지고 추론은 계속. 빈 값 = 재시도 없음.
    std::string pipeline_str_fallback;

    // ---- 입력 끊김 감지 / 재시작 (SRS REQ-01 예외 시나리오) ----
    // 소비자는 main 루프뿐이라 기본값의 단일 출처는 여기(ClipEncode 와 같은 원칙).
    struct InputWatch {
        // 추론 분기 프레임이 이만큼 안 오면 끊김(Stalled). 프레임은 소스 fps(추론 페이스 아님)로
        // 오므로 30 fps 기준 90 프레임 공백. 클립 recorder 의 stall_timeout(3 s)과 맞춘다.
        float stall_sec = 3.0f;
        float restart_sec = 5.0f;   // 재시작 시도 간격 — SRS "5초 단위"
    };
    InputWatch input;
    // ---- depth–YOLO join (common/frame_join.hpp) ----
    // depth 결과가 먼저 왔을 때 같은 프레임의 YOLO 결과를 기다리는 한도(JOIN_WAIT_MS, 0–200).
    // 0 = 기다리지 않음(가장 가까운 것과 바로 짝 = 이 설정이 생기기 전 동작). 기본 50 ms = 30 fps 에서 1.5 프레임:
    // YOLO 가 한 프레임 안에 따라오면 같은 프레임과 짝이 되고, 못 따라오면 그만큼만 늦고 가장 가까운 것으로 간다.
    int join_wait_ms = 50;
    // VIDEO_SOURCE=file 인가. 파일의 EOS 는 "입력이 끝남" → 재시작(같은 영상 재생 = 이벤트 중복)
    // 대신 정상 종료. PIPELINE_STR 은 소스를 알 수 없어 false(라이브 취급 = EOS 도 재시작).
    bool input_is_file = false;

    // ---- 이벤트 클립 인코딩 (tee → x264enc 분기) ----
    // 기본값의 단일 출처는 여기: 이 값으로 파이프라인 문자열을 만드는 것이 config 자신이다
    // (graph/transmit 튜닝과 달리 소유자 Params 가 따로 없음).
    // Orin Nano 는 NVENC 가 없어 x264(CPU) — 해상도/fps 는 CPU 예산(<70%) 조절 손잡이.
    struct ClipEncode {
        bool enabled = true;
        int width = 640;            // 짝수 (I420 4:2:0)
        int height = 360;
        // 30 fps / 1200 kbps (12-03, 이전 15 / 800): 15 fps 는 넘어짐 같은 빠른 동작이 계단처럼 끊겨 보였다.
        // 실측-Jetson(파일 1, 서버 없음): 인코더 29.98 pkt/s, yolo fps 29.89 (15/800 은 29.88), CPU 코어 평균 25 % (23 %),
        // VDD_IN +0.9 W, 클립 평균 1481 KB (995 KB). 파일 크기는 fps 가 아니라 bitrate 가 정한다.
        int fps = 30;               // GOP = fps → 키프레임 1 s 간격 = 클립 자르기 정밀도
        int bitrate_kbps = 1200;
        // x264 스레드 상한. 0 = x264 자동(코어 수 기반 → 추론 워커와 코어 경합 가능).
        int threads = 2;
    };
    ClipEncode clip;

    // ---- 이벤트 클립 수집/업로드 (CLIP_ENABLED 일 때만 소비) ----
    // nullopt = 소유자 Params(ClipRecorder / ClipSpool / GrpcClipSender) 기본값 — 튜닝 키와 같은 원칙.
    struct ClipTuning {
        std::optional<float> pre_sec;            // ClipRecorder: 이벤트 전
        std::optional<float> post_sec;           //               이벤트 후
        std::optional<float> pre_loiter_sec;     // CLIP_PRE_LOITER_SEC: Loitering STARTED 클립만의 PRE (기본 3 s, clip_window.hpp)
        std::optional<float> post_fall_sec;      // CLIP_POST_FALL_SEC: Fall 클립만의 POST (기본 5 s, clip_window.hpp)
        std::optional<bool>  merge;              // CLIP_MERGE: 같은 창 클립 요청 병합 (기본 꺼짐 — 서버 연결 표 뒤에 켬)
        std::optional<int>   merge_tol_ms;       // CLIP_MERGE_TOL_MS: 판정 시각 허용 차(= 병합 대기, 기본 2500)
        std::optional<float> merge_max_span_sec; // CLIP_MERGE_MAX_SPAN_SEC: 한 클립에 든 이벤트들의 판정 시각 폭 상한(기본 5)
        std::optional<float> post_loiter_started_sec;   // CLIP_POST_LOITER_STARTED_SEC: Loitering STARTED 클립만의 POST (기본 4 s)
        std::optional<float> spool_max_gb;       // ClipSpool: pending 합 상한
        std::optional<float> spool_min_free_gb;  //            파일시스템 여유 하한
        std::optional<int>   dead_max;           //            dead-letter 개수 상한
        std::optional<int>   rpc_timeout_ms;     // GrpcClipSender: 스트림 1회 deadline
        std::optional<int>   stall_timeout_ms;   // GrpcClipSender: 조각 Write 정체 한도 (0 = 끔)
        std::optional<int>   finish_timeout_ms;  // GrpcClipSender: 마지막 조각 뒤 서버 응답 한도 (0 = 끔)
    };
    // 종료 때 남은 클립 업로드를 마칠 유예(ms, post-freeze J3). 0 = 바로 끊음(이전 동작). 상한 60000.
    // 기본 8000: 4번 실측에서 종료 때 남은 클립 3개, 대기열 클립 1개 전송 중앙값 약 2.3 s(최대 4.5 s) → 3 × 2.3 ≈ 7 s.
    // docker stop 기본 10 s 안에 남은 종료 작업(약 1 s)까지 들어가게 10 s 보다 짧게.
    int clip_shutdown_grace_ms = 8000;
    ClipTuning clip_tuning;
    // 스풀 경로는 config 가 기본값을 갖는다: ClipSpool 기본("" = 메모리만)은 테스트용이고,
    // 운영 의도는 write-ahead(디스크 먼저). 상대 경로는 실행 디렉터리 기준 → 배포는 SSD 절대 경로 권장.
    std::string clip_spool_dir = "data/clip_spool";
    // ---- 체류 전체 영상: 카메라 연속 녹화 조각 (proto ClipHeader 14–18, 사용자 결정 12-04) ----
    // 상한에 걸리지 않은 열린 Loitering 체류가 하나라도 있는 동안 카메라 영상을 이어서 녹화하고, 조각(segment)으로 잘라
    // 자르는 대로 올린다. 이벤트 클립과 스풀·업로더·채널이 따로다(조각이 밀려도 Fall·STARTED 클립은 막히지 않는다).
    // 소비자가 여럿(recorder·packager·spool)이라 기본값의 단일 출처는 여기(ClipEncode 와 같은 원칙).
    struct ClipStay {
        // 기본 꺼짐: 조각 필드를 모르는 서버는 조각을 짝 없는 이벤트 클립으로 저장한다(proto 주석) → 서버 구현 뒤에 켠다.
        // CLIP_ENABLED=0 이거나 Loitering 이 CLIP_EVENT_TYPES 에 없으면 켜도 동작하지 않는다.
        bool enabled = false;
        // "ts"(MPEG-TS, video/mp2t) | "fmp4"(fragmented MP4, video/mp4 + segment_init_size). config 는 clip 헤더를 모르므로 이름.
        std::string format = "ts";
        // 조각 길이: 조각 시작에서 이만큼 지난 뒤의 첫 키프레임에서 자른다(그 키프레임이 다음 조각의 첫 프레임).
        // 실제 길이 = 이 값 ~ 이 값 + GOP(1 s). 짧을수록 서버에 빨리 보이고(전송 지연 ≈ 조각 길이), 조각 수·요청 수가 는다.
        float segment_sec = 10.0f;
        // 체류 하나를 조각으로 덮는 상한(체류 시작부터). 넘으면 그 체류는 조각의 episode_ids 에서 빠지고, 다른 체류가 없으면
        // 녹화가 끝난다. 그 체류의 ENDED 는 원래대로 자기 이벤트 클립을 받는다. 하루 종일 앉아 있는 사람이 스풀·서버를
        // 채우지 않게(1200 kbps × 2 h ≈ 1.1 GB [계산]).
        float max_sec = 7200.0f;
        // spool_max_gb(아래)를 바이트로 — 단위는 GiB(2^30). 스풀 상한(main)과 설정 경고(from_env)가 같은 식을 쓴다.
        std::uint64_t spool_max_bytes() const {
            return static_cast<std::uint64_t>(spool_max_gb * (1024.0 * 1024.0 * 1024.0));
        }
        // 조각 스풀(<CLIP_SPOOL_DIR>/stay)의 pending 상한. 넘으면 가장 오래된 조각부터 버린다(서버는 빠진 index 를
        // "그 구간 없음"으로 본다). 이벤트 클립 스풀(CLIP_SPOOL_MAX_GB)과 따로 센다. 2 GiB ≈ 1200 kbps 로 약 3.7 h [계산].
        float spool_max_gb = 2.0f;
        // 앞을 막는 조각: 같은 조각의 연속 Transient 가운데 **서버가 닿는다고 확인된 동안의 실패**가 이 횟수가 되면
        // dead-letter 하고 다음 조각으로 간다(스풀이 오래된 것부터라 한 조각이 뒤 전체를 막는다). 0 = 끔.
        // 세는 실패 = 그 연속이 시작된 뒤 다른 RPC(이벤트 전송·이벤트 클립)가 서버에 받아들여졌고, 그 accept 가 실패
        // 시각에서 60 s 안인 것. 그 앞의 실패(단절 중에 쌓인 것)와 증거 없는 실패는 세지 않는다. 한 번 버린 뒤에는
        // 조각 하나가 올라갈 때까지 다시 버리지 않는다(이벤트만 받는 서버에서 조각을 차례로 버리지 않게). 정확한 규칙과
        // 한계는 clip_uploader.hpp.
        // accept 하나로 세는 실패는 이 값의 절반(올림)까지다 → 2 이상이면 서로 다른 accept 가 둘 이상 있어야 찬다
        // (첫 실패 → 이벤트 accept 한 번 → 진짜 단절로는 차지 않는다). 1 은 accept 한 번 뒤의 실패 한 번으로 찬다.
        // 20 의 근거: (1) accept 하나가 10 번까지 → 세어진 실패 가운데 10 번 이상은 두 accept 사이의 것이다. 이것은
        // 재시도 간격과 무관하다(녹화 중에는 조각이 스풀에 들어올 때마다 backoff 대기가 끊겨, 60 s 안의 실패 수는 조각
        // 길이에 따라 달라진다 — 그래서 간격이 아니라 횟수로 막는다). (2) 걸리는 시간: backoff 대기 합이 연속 처음부터면
        // 12.6 + 13×10 ≈ 143 s, 이미 상한이면 20×10 = 200 s [계산], 시도 자체의 시간(멈춘 연결은 CLIP_STALL_TIMEOUT_MS
        // 15 s 까지)을 더하면 약 2.5–8 분 — 대기가 끊기지 않을 때의 값이고, 녹화 중이면 대기가 조각 길이 이하라 더 짧을 수
        // 있다(그래도 accept 둘이 필요하다). 서버 재시작·프록시 reload 는 걸린 시간이 아니라 증거로 가른다: 그동안 이벤트도
        // 받아들여지지 않으면(accept 없음) 세어지는 실패가 없어 차지 않는다. 재시작 뒤 이벤트는 받는데 조각 저장만 늦게
        // 올라오면 그 사이에 찰 수 있다(SEGMENT_SEC 2 면 수십 초 안에 20 번 — clip_uploader.hpp 한계 (1)). (3) 그동안 밀리는
        // 조각은 10 s 에 하나 = 15–50 개 ≈ 24–80 MB (1200 kbps) → 2 GiB 스풀의 4 % 이하라 버려지는 조각 없이 풀린다.
        int stuck_max_transient = 20;
    };
    ClipStay clip_stay;
    // 클립을 만들 이벤트 종류. config 는 graph 헤더를 모르므로 소문자 이름(fall/loitering/transit/unknown).
    // unknown 기본 제외: 정체성 이벤트라 영상 증거보다 스냅샷(+임베딩)이 목적.
    std::set<std::string> clip_event_types{"fall", "loitering", "transit"};

    int width;
    int height;
    int fps;
    std::string preprocessor_backend;   // "cpu" | "cuda" | "vic"
    std::string yolo_engine_path;
    // Depth Anything V2 TRT 엔진. GPU 아키텍처 종속 — MX450 엔진은 Jetson 에서 재빌드.
    std::string depth_engine_path;
    float yolo_conf_thresh = 0.3f;
    float yolo_nms_thresh = 0.3f;
    float cam_hfov_deg = 65.0f;
    std::set<int> event_classes{0, 15, 16};

    // gRPC 전송 (USE_GRPC 빌드에서만 소비). 빈 문자열 = GrpcClientAgent::Params
    // 기본값 사용 → 기본값의 단일 출처는 agent 쪽에 남긴다.
    std::string grpc_server_address;
    std::string camera_id;
    // 전송 보안 (USE_GRPC). 검증 규칙의 단일 출처 = transmit::prepareTransmitSecurity.
    // 기본 TLS 켜짐: 평문은 로컬 목 서버/노트북 서버에서만 GRPC_TLS=0 으로 명시.
    bool        grpc_tls = true;
    std::string grpc_tls_ca_file = "/etc/ssl/certs/ca-certificates.crt";
    std::string grpc_tls_server_name;   // 개발용 검증 이름 override. 운영은 빈 값
    std::string device_secret_file;     // 기기 비밀번호 파일(0600). 값은 config 에 두지 않는다

    // ---- 이벤트/트래킹 튜닝 ----
    // nullopt = .env 미지정 → 소유자 Params 의 기본값 사용.
    // 기본값의 단일 출처는 graph/spatial 헤더에 남긴다(grpc 와 같은 원칙).
    // config 는 primitive 만 들고, graph/spatial 헤더를 include 하지 않는다.
    struct TrackerTuning {
        std::optional<float> iou_thresh;
        std::optional<float> max_missed_sec;   // TRACKER_MAX_MISSED_SEC (예전 프레임 수 키 TRACKER_MAX_MISSED 는 무시)
        std::optional<bool>  log_class_switch;       // .env 는 0/1. 측정 전용, 기본 꺼짐
        std::optional<int>   log_class_switch_max;   // 줄 로그 상한
        std::optional<bool>  log_boxes;              // TRACKER_LOG_BOXES 0/1. 측정 전용, 기본 꺼짐
        std::optional<int>   log_boxes_max;          // TRACKER_LOG_BOXES_MAX 줄 상한
        // 클래스 게이트 그룹. .env "0|15,16" (그룹은 '|', 그룹 안은 ','). 빈 값 = 게이트 끔
        std::optional<std::vector<std::set<int>>> class_groups;
    };
    struct GraphTuning {
        std::optional<float> loiter_radius_ratio;
        std::optional<float> loiter_dwell_sec;
        std::optional<float> settle_sec;
        std::optional<float> loiter_leave_sec;
        std::optional<float> loiter_merge_sec;   // F2 (0 = 끔)
        std::optional<float> occlusion_cover_min;   // GRAPH_OCCLUSION_COVER_MIN: 가림으로 끊긴 episode 이어받기의 덮임 비율 (0 = 끔)
        std::optional<bool>  move_require_2d;    // F1
        std::optional<float> move_2d_far_k;      // F1 반대 GRAPH_MOVE_2D_FAR_K (0 = 끔, 아니면 ≥ 1 — 0~1 사이는 1 로)
        std::optional<float> radius_box_k;       // ② 박스 크기 비례 2D 반경 (0 = 끔)
        std::optional<float> radius_max_ratio;   // ② R 상한 (× 프레임 폭)
        std::optional<bool>  radius_box_f1_only; // ② 적용 범위 GRAPH_RADIUS_BOX_SCOPE: all(false) | f1(true)
        // 가구 기준 위치 (PlaceParams). place_classes 는 COCO id 목록 — 관계 허용은 기본 표(tv·microwave 는 앞만), 표에 없는 id 는 둘 다
        std::optional<bool>  place_enabled;
        std::optional<std::set<int>> place_classes;
        std::optional<float> place_tau_front;
        std::optional<float> place_tau_behind;
        std::optional<float> place_min_conf;
        std::optional<float> place_persist_sec;
        std::optional<float> place_front_floor_zr_max;
        std::optional<float> place_seat_gap_min;
        std::optional<float> place_seat_zr_min;
        std::optional<float> place_unseen_release_sec;
        std::optional<float> place_on_max_bottom_frac;
        std::optional<float> place_seat_top_frac;
        std::optional<float> loiter_radius_rel;
        std::optional<float> transit_dist_rel;
        std::optional<float> transit_dist_ratio;
        std::optional<float> smooth_window_sec;
        std::optional<int>   smooth_min_samples;
        std::optional<int>   exit_margin_px;
        std::optional<bool>  exit_edges_lr;       // GRAPH_EXIT_EDGES: lr(true, 기본) | all(false)
        std::optional<float> fall_aspect_standing;
        std::optional<float> fall_aspect_fallen;
        std::optional<float> fall_window_sec;
        std::optional<float> fall_transition_min_sec;     // GRAPH_FALL_TRANSITION_MIN_SEC (0 = 끔)
        std::optional<float> lead_loiter_sec;     // EVENT_LEAD_LOITER_SEC
        std::optional<float> lead_fall_sec;       // EVENT_LEAD_FALL_SEC
        std::optional<float> lead_transit_depart_sec;   // EVENT_LEAD_TRANSIT_DEPART_SEC: Transit 시각 = 출발 − 이 값
        std::optional<float> transit_back_max_sec;      // EVENT_TRANSIT_BACK_MAX_SEC: 판정 − Transit 시각의 상한
        std::optional<float> fall_descent_min;
        std::optional<float> fall_z_consistency;
        std::optional<float> fall_transit_suppress_sec;   // GRAPH_FALL_TRANSIT_SUPPRESS_SEC (0 = 끔)
        std::optional<int>   scene_max_objects;   // 0 = present 끔
        std::optional<int>   scene_min_hits;
        std::optional<float> min_seen_sec;        // GRAPH_MIN_SEEN_SEC: 동반·주체 자격의 관측 누적 시간 (0 = 끔)
        std::optional<bool>  screen_suppress;     // GRAPH_SCREEN_SUPPRESS: 화면 속 주체 이벤트 억제 (0/1, 기본 1 = 켬, 0 = 동결본)
        std::optional<float> screen_enter_sec;    // GRAPH_SCREEN_ENTER_SEC: 연속 화면 판정의 관측 시간 (들어감)
        std::optional<float> screen_release_sec;  // GRAPH_SCREEN_RELEASE_SEC: 최근 2배 창의 화면 아님 관측 시간 (풀림)
        std::optional<float> screen_area_ratio;   // GRAPH_SCREEN_AREA_RATIO: 억제 판정의 tv 대비 넓이 상한 (0 = 없음)
        std::optional<std::set<int>> group_nms_classes;   // 빈 값 = 그룹 NMS 끔
        std::optional<float> group_nms_iou;
    };
    struct DepthSamplerTuning {
        std::optional<float> inner_ratio;
        std::optional<float> percentile;
        std::optional<int>   max_samples;
    };
    // Re-ID 발동 정책. 기본값 단일 출처 = SpatioTemporalGraph::ReIdPolicy.
    struct ReIdTuning {
        std::optional<int>   min_hits;
        std::optional<float> min_track_sec;        // warm-up: 트랙 관측 누적 시간(초) 이상부터 표본
        std::optional<int>   min_box_w;
        std::optional<int>   min_box_h;
        std::optional<bool>  skip_border;          // .env 는 0/1
        std::optional<int>   samples;
        std::optional<float> sample_interval_sec;
        std::optional<int>   max_per_frame;
        // 갤러리 매칭 (기본값 단일 출처 = SpatioTemporalGraph::ReIdPolicy)
        std::optional<float> match_thresh;
        std::optional<int>   match_top_k;
        std::optional<float> observe_margin;         // prototype 갱신 = score ≥ match_thresh + 이 값
        std::optional<float> overlap_ioa;            // 겹침 게이트 (0 = 끔)
        std::optional<float> overlap_covisible_sec;  // missed 트랙을 셀 최소 수명 겹침
        // 갤러리 저장소 (기본값 단일 출처 = InMemoryProfileGallery::Params)
        std::optional<int>   gallery_max_unknown;
        std::optional<int>   prototype_window;
    };

    // 전송/버퍼링. 기본값 단일 출처 = GrpcClientAgent::Params / EventForwarder::Params /
    // RedisEventStore::Params. config 는 transmit 헤더를 include 하지 않는다.
    struct TransmitTuning {
        std::optional<int> rpc_timeout_ms;      // GrpcClientAgent
        std::optional<int> backoff_base_ms;     // EventForwarder
        std::optional<int> backoff_max_ms;      // EventForwarder (= 복구 후 재개까지 최대 지연)
        // 큰 레코드 안전망(EventForwarder): 이 크기를 넘는 같은 레코드가 RESOURCE_EXHAUSTED 를 잇달아 N 번 받으면
        // dead-letter. EVENT_BIG_RECORD_BYTES(0 = 끔) / EVENT_BIG_RECORD_MAX_EXHAUSTED
        std::optional<int> big_record_bytes;
        std::optional<int> big_record_max_exhausted;
        // outbox 대기 수가 이 값 이상이면 새 UnknownDetected 를 장면 없이 넣는다. EVENT_SCENE_SKIP_PENDING (0 = 끔)
        std::optional<int> scene_skip_pending;
        // UNAUTHENTICATED 재시도 간격 — EventForwarder / ClipUploader 공용
        std::optional<int> auth_retry_base_ms;
        std::optional<int> auth_retry_max_ms;
        std::optional<int> redis_port;          // RedisEventStore
        std::optional<int> store_max_pending;
        std::optional<int> store_max_dead_letter;
    };

    TrackerTuning      tracker_tuning;
    GraphTuning        graph_tuning;
    DepthSamplerTuning sampler_tuning;
    ReIdTuning         reid_tuning;
    TransmitTuning     transmit_tuning;

    // ---- Re-ID (REQ-02) ----
    // enabled=false 거나 엔진 로드 실패 시 Re-ID 없이 동작(이벤트는 그대로).
    // 엔진은 GPU 아키텍처 종속 — MX450 엔진은 Jetson 에서 재빌드.
    bool        reid_enabled = true;
    std::string reid_engine_path;
    // 갤러리 파일 (YAML). 빈 값 = 영속화 안 함(재시작 시 초기화).
    std::string reid_gallery_file;

    // ---- UnknownDetected 얼굴 사진 (post-freeze F) ----
    // face_model 빈 값 = 끔(지금처럼 해석 순간 몸 crop 즉시). YuNet ONNX 경로(MIT, opencv_zoo 2023mar).
    std::string face_model;
    std::optional<float> face_good;      // FACE_GOOD_SCORE 0..1
    std::optional<float> face_wait_sec;  // FACE_WAIT_SEC 0..120
    std::optional<int>   face_every_n;   // FACE_EVERY_N 1..30

    // ---- 서버→엣지 프로필 동기화 (post-freeze G, USE_GRPC + Re-ID 일 때만) ----
    // 결과가 서버 상태에 좌우되면 안 되는 평가 재생은 PROFILE_SYNC_ENABLED=0.
    bool profile_sync_enabled = true;
    std::optional<int> profile_sync_sec;   // PROFILE_SYNC_SEC 2..3600 (기본 10, proto 권장)

    // ---- 이벤트 영속 버퍼 (USE_REDIS 빌드에서만 소비) ----
    // false 거나 Redis 에 못 붙으면 메모리 보관만(재시작/정전 시 소실), 전송은 그대로.
    bool        event_store_enabled = true;
    std::string redis_host;   // 빈 값 = RedisEventStore::Params 기본값
    
    static PipelineConfig from_env();
    // GStreamer 레지스트리에 이 엘리먼트가 있나 — config 는 GStreamer 에 의존하지 않으므로(identity_check 등
    // GStreamer 없이 링크하는 도구가 있음) GStreamer 를 쓰는 실행 파일(main)이 from_env 전에 넣는다.
    // 넣지 않으면 "없음"으로 본다. VIDEO_SOURCE=file 의 디코더 뒤 변환 선택에 쓴다.
    static void set_element_probe(bool (*probe)(const char* factory));
};

} // namespace edge::config