#include "config/pipeline_config.hpp"
#include "capture/frame_grabber.hpp"
#include "common/dotenv.hpp"
#include "common/bounded_queue.hpp"
#include "common/frame_join.hpp"
#include "common/worker.hpp"
#include "common/logger.hpp"
#include "common/frame_handle.hpp"
#include "preprocess/i_preprocessor.hpp"
#include "preprocess/preprocessor_factory.hpp"
#include "inference/inference_pipeline.hpp"
#include "inference/depth_inference_pipeline.hpp"
#include "inference/detection.hpp"
#include "spatial/depth_map_query.hpp"
#include "spatial/depth_sampler.hpp"
#include "graph/spatio_temporal_graph.hpp"
#include "identity/gallery_file.hpp"
#include "identity/in_memory_profile_gallery.hpp"
#include "clip/clip_packager.hpp"
#include "clip/clip_recorder.hpp"
#include "clip/clip_window.hpp"
#include "clip/clip_spool.hpp"
#include "clip/clip_uploader.hpp"
#include "clip/segment_muxer.hpp"
#include "clip/stay_packager.hpp"
#include "clip/stay_recorder.hpp"

#include <gst/gst.h>
#include <opencv2/opencv.hpp>
#include <utility>
#include <algorithm>
#include <atomic>
#include <csignal>
#include <chrono>
#include <ctime>
#include <thread>
#include <spdlog/spdlog.h>

#include "spatial/pinhole_projector.hpp"
#include "transmit/logging_transmitter.hpp"
#include "transmit/event_stamp.hpp"
#include "transmit/event_frames.hpp"
#include "inference/yunet_face_scorer.hpp"
#include "identity/profile_sync_apply.hpp"
#include "transmit/profile_sync_agent.hpp"
#ifdef USE_GRPC
#include "transmit/grpc_profile_source.hpp"
#endif
#ifdef USE_GRPC
#include "transmit/event_forwarder.hpp"
#include "transmit/event_mapper.hpp"
#include "transmit/grpc_client_agent.hpp"
#include "transmit/grpc_clip_sender.hpp"
#include "transmit/transmit_security.hpp"
#include "transmit/auth_gate.hpp"
#else
#include "clip/logging_clip_sender.hpp"
#endif
#ifdef USE_REDIS
#include "transmit/redis_event_store.hpp"
#endif
#ifdef USE_CUDA
#include "inference/cuda_reid_extractor.hpp"
#endif


// main.cpp는 진입점이라 using 허용
using namespace edge;

std::atomic<bool> g_running{true};
// 종료 중(루프를 나온 뒤 — 첫 신호든 파일 끝이든) 받은 SIGINT/SIGTERM = 종료 유예(클립 업로드 마무리)를 건너뜀.
// 그 뒤 신호는 기본 동작(즉시 종료)으로 — 종료 경로 어딘가가 멈춰도 사용자가 끝낼 수 있게(갤러리는 유예 전에 저장됨).
// signal() 은 async-signal-safe(POSIX), 원자 변수는 lock-free.
std::atomic<bool> g_skip_grace{false};
void on_signal(int) {
    if (!g_running.exchange(false)) {
        g_skip_grace.store(true);
        std::signal(SIGINT, SIG_DFL);
        std::signal(SIGTERM, SIG_DFL);
    }
}

namespace {
    // ============================================================
    // depth 워커의 출력 — orchestrator 트리거 단위.
    //
    // yolo 결과는 inference::InferenceOutput 를 그대로 재사용(depth_map 은
    // orchestrator 가 채우기 전까지 empty). depth 결과는 깊이 맵 + 식별자만
    // 필요하므로 별도 경량 struct.
    // ============================================================
    struct DepthResult {
        cv::Mat depth_map;
        // depth 전처리(518 letterbox)의 scale/pad. 박스 좌표(원본)를
        // depth_map(518) 에 정변환 샘플링하기 위해 orchestrator 가
        // InferenceOutput 으로 넘긴다.
        float scale = 1.0f;
        int pad_x = 0;
        int pad_y = 0;
        int frame_id = -1;
        std::uint64_t timestamp_ns = 0;
        // 입력 끊김 통지용 빈 항목: orchestrator 를 깨우기만 한다(내용 없음). 끊김 시각은 큐가 아니라
        // atomic 으로 전달 — depth_q 는 DropOldest(2)라 뒤따르는 in-flight 결과에 마커가 밀려날 수 있다.
        bool wake_only = false;
    };

    // ============================================================
    //  join staleness 게이트.
    //
    // depth 와 yolo 가 시간상 이만큼 이상 벌어지면 합성이 무의미하다고 보고
    // depth 를 버린다(yolo 단독 출력 = Selective Inference). 단위는 ns.
    // timestamp_ns 는 FrameHandle 의 캡처 시각(steady_clock)이라 소스 fps 와
    // 무관하게 "몇 ms 벌어졌나"를 잰다 → frame_id 절대값 임계보다 소스 독립적.
    //
    // 300ms = 30fps 기준 약 9프레임. depth(MX450 8qps) 한 사이클(~125ms)의
    // 2배 남짓이라, 정상 운영에선 거의 안 걸리고 yolo 가 비정상적으로
    // 앞서간 경우만 걸러낸다.
    // ============================================================
    constexpr std::uint64_t kMaxStalenessNs = 300ULL * 1000ULL * 1000ULL; //300ms

    // .env 값이 있으면 Params 필드를 덮는다. 덮었으면 true(오버라이드 개수 집계용).
   template <class T>
    bool override_if_set(T& dst, const std::optional<T>& src) {
        if (!src) return false;
        dst = *src;
        return true;
    }

    std::uint64_t steadyNowNs() {
        // FrameGrabber 의 timestamp_ns / 클립 패킷 PTS 와 같은 시계·단위
        return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
    }

    std::uint64_t secToNs(float s) { return static_cast<std::uint64_t>(static_cast<double>(s) * 1e9); }

    // 로그용 이벤트 이름: 타입과 phase(Loitering STARTED/ENDED, Transit SETTLED/EXITED).
    const char* eventLabel(const graph::Event& ev) {
        switch (ev.type) {
            case graph::EventType::Fall: return "Fall";
            case graph::EventType::UnknownDetected: return "UnknownDetected";
            case graph::EventType::Loitering:
                return std::get<graph::LoiteringData>(ev.payload).phase == graph::LoiterPhase::Started ? "Loitering STARTED"
                                                                                                    : "Loitering ENDED";
            case graph::EventType::Transit:
                return std::get<graph::TransitData>(ev.payload).end == graph::TransitEnd::Settled ? "Transit SETTLED"
                                                                                               : "Transit EXITED";
        }
        return "?";
    }

    // CLIP_EVENT_TYPES 이름(config) → 이벤트 종류. config 가 graph 헤더를 모르게 이름으로 받는다.
    bool clipWanted(const std::set<std::string>& names, graph::EventType t) {
        switch (t) {
        case graph::EventType::Fall:            return names.count("fall") > 0;
        case graph::EventType::Loitering:       return names.count("loitering") > 0;
        case graph::EventType::Transit:         return names.count("transit") > 0;
        case graph::EventType::UnknownDetected: return names.count("unknown") > 0;
        }
        return false;
    }

    // 이벤트에 프레임 싣기(클립 대표 이미지 + UnknownDetected 장면): transmit/event_frames.hpp 의 attachEventFrames.
    // 축소·JPEG 규칙이 그 헤더 한곳에 있어 대표 이미지와 scene_jpeg 가 같은 축소·같은 품질이 된다.
    // UnknownDetected 장면 계측(종료 totals 한 줄). orchestrator(no_frame·frame_failed)와 전송 워커가 함께 쓴다(atomic).
    transmit::SceneCounters g_scene_counters;

    void attachFrames(graph::Event& ev, const cv::Mat& current, std::uint64_t current_ts_ns, bool clip_on,
                      const config::PipelineConfig& cfg) {
        transmit::attachEventFrames(ev, current, current_ts_ns, clip_on && clipWanted(cfg.clip_event_types, ev.type),
                                    cfg.clip.width, cfg.clip.height, &g_scene_counters);
    }
}

int main() {
    common::load_dotenv();
    common::init_logger();

    // 파일 입력의 디코더 뒤 변환(Jetson nvvidconv)을 고르려면 레지스트리 조회가 필요 → from_env 전에 초기화
    gst_init(nullptr, nullptr);
    config::PipelineConfig::set_element_probe([](const char* name) {
        GstElementFactory* f = gst_element_factory_find(name);
        if (!f) return false;
        gst_object_unref(f);
        return true;
    });
    auto cfg = config::PipelineConfig::from_env();

#ifdef USE_GRPC
    // 전송 보안 설정 검증은 엔진 로드보다 먼저 — 설정 오류(비밀번호 파일 권한, CA 없음)를 수십 초
    // 기다리지 않고 바로 알린다. 실패하면 시작 거부: 인증 없이/검증 없이 나가는 경로를 만들지 않는다.
    transmit::SecurityInput sec_in;
    sec_in.tls = cfg.grpc_tls;
    sec_in.ca_file = cfg.grpc_tls_ca_file;
    sec_in.server_name_override = cfg.grpc_tls_server_name;
    sec_in.secret_file = cfg.device_secret_file;
    sec_in.camera_id = cfg.camera_id;
    sec_in.server_address = cfg.grpc_server_address;
    const transmit::SecuritySetup sec = transmit::prepareTransmitSecurity(sec_in);
    for (const auto& a : sec.alerts) spdlog::error("grpc security: {}", a);
    for (const auto& w : sec.warnings) spdlog::warn("grpc security: {}", w);
    if (!sec.ok) {
        spdlog::error("grpc security: {}", sec.error);
        return 1;
    }
    spdlog::info("grpc security: {}", sec.summary);
    if (cfg.grpc_tls && transmit::clockLooksUnsynced(std::time(nullptr), transmit::buildDateUtc()))
        spdlog::error("grpc security: system clock is earlier than this build's date -> TLS certificate "
                      "checks will fail until the clock is synced (check: timedatectl)");
#endif

    std::signal(SIGINT, on_signal);
    // SIGTERM(IDE 의 Stop, systemd stop, kill)도 정상 종료 경로로 → 갤러리 저장이 실행된다.
    std::signal(SIGTERM, on_signal);

    // ----------------------------------------------
    // 1. Preprocessor 생성 + init
    // ----------------------------------------------
    auto pp_yolo = preprocess::PreprocessorFactory::create(cfg.preprocessor_backend);
    auto pp_depth = preprocess::PreprocessorFactory::create(cfg.preprocessor_backend);
    if (!pp_yolo || !pp_depth) {
        spdlog::error("Failed to create preprocessor backend '{}'",
                      cfg.preprocessor_backend);
        return 1;
    }

    preprocess::PreprocessTarget yolo_target;
    yolo_target.size = 640;
    yolo_target.mean[0] = 0.0f;
    yolo_target.mean[1] = 0.0f;
    yolo_target.mean[2] = 0.0f;
    yolo_target.std[0] = 255.0f;
    yolo_target.std[1] = 255.0f;
    yolo_target.std[2] = 255.0f;

    preprocess::PreprocessTarget depth_target;
    depth_target.size = 518;
    depth_target.mean[0] = 123.675f;
    depth_target.mean[1] = 116.28f;
    depth_target.mean[2] = 103.53f;
    depth_target.std[0] = 58.395f;
    depth_target.std[1] = 57.12f;
    depth_target.std[2] = 57.375f;

    if (!pp_yolo->init(yolo_target)) {
        spdlog::error("YOLO preprocessor init failed");
        return 1;
    }
    if (!pp_depth->init(depth_target)) {
        spdlog::error("Depth preprocessor init failed");
        return 1;
    }
    spdlog::info("Preprocessors ready: {} (yolo=640, depth=518)", pp_yolo->name());


    // ----------------------------------------------
    // 1.5. InferencePipeline 생성 (engine 로드)
    // ----------------------------------------------
    std::unique_ptr<inference::InferencePipeline> yolo_pipeline;
    try {
        yolo_pipeline = std::make_unique<inference::InferencePipeline>(
            cfg.yolo_engine_path,
            cfg.yolo_conf_thresh,
            cfg.yolo_nms_thresh);
    }
    catch (const std::exception& e) {
        spdlog::error("Failed to create inference pipeline: {}", e.what());
        return 1;
    }
    spdlog::info("Inference pipeline ready");

    //
    // ----------------------------------------------
    // 1.6. DepthInferencePipeline 생성
    // ----------------------------------------------
    std::unique_ptr<inference::DepthInferencePipeline> depth_pipeline;
    try {
        depth_pipeline = std::make_unique<inference::DepthInferencePipeline>(cfg.depth_engine_path);
    }
    catch (const std::exception& e) {
        spdlog::error("Failed to create depth inference pipeline: {}", e.what());
        return 1;
    }
    spdlog::info("Depth inference pipeline ready");

    // ----------------------------------------------
    // 1.7. Projector 생성
    // ----------------------------------------------
    std::unique_ptr<spatial::IProjector> projector =
        std::make_unique<spatial::PinholeProjector>(
            spatial::PinholeProjector::fromHFov(
                cfg.cam_hfov_deg, cfg.width, cfg.height));
    spdlog::info("Projector ready (HFOV={} deg, {}x{})",
                 cfg.cam_hfov_deg, cfg.width, cfg.height);

    // ----------------------------------------------
    // 1.8. SpatioTemporalGraph + depth sampler 파라미터
    // ----------------------------------------------
    graph::SpatioTemporalGraph::Params graph_params;
    graph_params.event_classes = cfg.event_classes;
    spatial::BoxDepthParams depth_params;
    identity::InMemoryProfileGallery::Params gallery_params;
    int overridden = 0;
    {
        const auto& t = cfg.tracker_tuning;
        overridden += override_if_set(graph_params.tracker.iou_thresh, t.iou_thresh);
        overridden += override_if_set(graph_params.tracker.max_missed_sec, t.max_missed_sec);
        overridden += override_if_set(graph_params.tracker.log_class_switch, t.log_class_switch);
        overridden += override_if_set(graph_params.tracker.log_class_switch_max, t.log_class_switch_max);
        overridden += override_if_set(graph_params.tracker.log_boxes, t.log_boxes);
        overridden += override_if_set(graph_params.tracker.log_boxes_max, t.log_boxes_max);
        overridden += override_if_set(graph_params.tracker.class_groups, t.class_groups);

        const auto& g = cfg.graph_tuning;
        overridden += override_if_set(graph_params.loiter_radius_ratio,  g.loiter_radius_ratio);
        overridden += override_if_set(graph_params.loiter_dwell_sec,     g.loiter_dwell_sec);
        overridden += override_if_set(graph_params.settle_sec,           g.settle_sec);
        overridden += override_if_set(graph_params.loiter_leave_sec,     g.loiter_leave_sec);
        overridden += override_if_set(graph_params.loiter_merge_sec,     g.loiter_merge_sec);
        overridden += override_if_set(graph_params.occlusion_cover_min,  g.occlusion_cover_min);
        overridden += override_if_set(graph_params.move_require_2d,      g.move_require_2d);
        overridden += override_if_set(graph_params.move_2d_far_k,        g.move_2d_far_k);
        overridden += override_if_set(graph_params.radius_box_k,         g.radius_box_k);
        overridden += override_if_set(graph_params.radius_max_ratio,     g.radius_max_ratio);
        overridden += override_if_set(graph_params.radius_box_f1_only,   g.radius_box_f1_only);
        overridden += override_if_set(graph_params.place.enabled,        g.place_enabled);
        overridden += override_if_set(graph_params.place.tau_front,      g.place_tau_front);
        overridden += override_if_set(graph_params.place.tau_behind,     g.place_tau_behind);
        overridden += override_if_set(graph_params.place.min_conf,       g.place_min_conf);
        overridden += override_if_set(graph_params.place.persist_sec,    g.place_persist_sec);
        overridden += override_if_set(graph_params.place.front_floor_zr_max, g.place_front_floor_zr_max);
        overridden += override_if_set(graph_params.place.seat_gap_min,       g.place_seat_gap_min);
        overridden += override_if_set(graph_params.place.seat_zr_min,        g.place_seat_zr_min);
        overridden += override_if_set(graph_params.place.unseen_release_sec, g.place_unseen_release_sec);
        overridden += override_if_set(graph_params.place.on_max_bottom_frac, g.place_on_max_bottom_frac);
        if (g.place_seat_top_frac) {   // 반려동물이 의자·벤치 좌석 위에 있을 때의 아래끝 한계
            graph_params.place.on_max_bottom_frac_by_class[56] = *g.place_seat_top_frac;
            graph_params.place.on_max_bottom_frac_by_class[13] = *g.place_seat_top_frac;
            ++overridden;
        }
        if (g.place_classes) {   // 목록만 바꾼다: 기본 표에 있는 id 는 그 허용 관계, 없는 id 는 위·앞 둘 다
            const auto defaults = graph_params.place.classes;
            graph_params.place.classes.clear();
            for (const int c : *g.place_classes) {
                // 주체 클래스(사람·고양이·개 + event_classes)와 COCO 범위 밖은 가구가 아니다.
                // EVENT_CLASSES 가 비면(= 전체 허용) event_classes 로는 거를 수 없어 기본 주체 클래스로도 거른다.
                if (c < 0 || c > 79 || graph_params.event_classes.count(c) ||
                    graph_params.place.subject_classes.count(c)) {
                    spdlog::warn("config: PLACE_CLASSES {} ignored ({})", c,
                                 c < 0 || c > 79 ? "not a COCO id 0-79" : "an event (subject) class");
                    continue;
                }
                const auto it = defaults.find(c);
                graph_params.place.classes[c] = it != defaults.end() ? it->second : 3;
            }
            ++overridden;
        }
        overridden += override_if_set(graph_params.loiter_radius_rel,    g.loiter_radius_rel);
        overridden += override_if_set(graph_params.transit_dist_rel,     g.transit_dist_rel);
        overridden += override_if_set(graph_params.transit_dist_ratio,   g.transit_dist_ratio);
        overridden += override_if_set(graph_params.smooth_window_sec,    g.smooth_window_sec);
        overridden += override_if_set(graph_params.smooth_min_samples,   g.smooth_min_samples);
        overridden += override_if_set(graph_params.exit_margin_px,       g.exit_margin_px);
        overridden += override_if_set(graph_params.exit_edges_lr,        g.exit_edges_lr);
        overridden += override_if_set(graph_params.fall_aspect_standing, g.fall_aspect_standing);
        overridden += override_if_set(graph_params.fall_aspect_fallen,   g.fall_aspect_fallen);
        overridden += override_if_set(graph_params.fall_window_sec,      g.fall_window_sec);
        overridden += override_if_set(graph_params.fall_transition_min_sec, g.fall_transition_min_sec);
        overridden += override_if_set(graph_params.lead_loiter_sec,      g.lead_loiter_sec);
        overridden += override_if_set(graph_params.lead_fall_sec,        g.lead_fall_sec);
        overridden += override_if_set(graph_params.lead_transit_depart_sec, g.lead_transit_depart_sec);
        overridden += override_if_set(graph_params.transit_back_max_sec, g.transit_back_max_sec);
        overridden += override_if_set(graph_params.fall_descent_min,     g.fall_descent_min);
        overridden += override_if_set(graph_params.fall_z_consistency,   g.fall_z_consistency);
        overridden += override_if_set(graph_params.fall_transit_suppress_sec, g.fall_transit_suppress_sec);
        overridden += override_if_set(graph_params.scene_max_objects,    g.scene_max_objects);
        overridden += override_if_set(graph_params.scene_min_hits,       g.scene_min_hits);
        overridden += override_if_set(graph_params.min_seen_sec,         g.min_seen_sec);
        overridden += override_if_set(graph_params.screen_suppress,      g.screen_suppress);
        overridden += override_if_set(graph_params.screen_enter_sec,     g.screen_enter_sec);
        overridden += override_if_set(graph_params.screen_release_sec,   g.screen_release_sec);
        overridden += override_if_set(graph_params.screen_area_ratio,    g.screen_area_ratio);
        overridden += override_if_set(graph_params.group_nms_classes,    g.group_nms_classes);
        overridden += override_if_set(graph_params.group_nms_iou,        g.group_nms_iou);

        const auto& s = cfg.sampler_tuning;
        overridden += override_if_set(depth_params.inner_ratio, s.inner_ratio);
        overridden += override_if_set(depth_params.percentile,  s.percentile);
        overridden += override_if_set(depth_params.max_samples, s.max_samples);

        const auto& r = cfg.reid_tuning;
        auto& rp = graph_params.reid;
        overridden += override_if_set(rp.min_hits,            r.min_hits);
        overridden += override_if_set(rp.min_track_sec,       r.min_track_sec);
        overridden += override_if_set(rp.min_box_w,           r.min_box_w);
        overridden += override_if_set(rp.min_box_h,           r.min_box_h);
        overridden += override_if_set(rp.skip_border,         r.skip_border);
        overridden += override_if_set(rp.samples,             r.samples);
        overridden += override_if_set(rp.sample_interval_sec, r.sample_interval_sec);
        overridden += override_if_set(rp.max_per_frame,       r.max_per_frame);
        overridden += override_if_set(rp.match_thresh,        r.match_thresh);
        overridden += override_if_set(rp.match_top_k,         r.match_top_k);
        overridden += override_if_set(rp.observe_margin,      r.observe_margin);
        overridden += override_if_set(rp.overlap_ioa,         r.overlap_ioa);
        overridden += override_if_set(rp.overlap_covisible_sec, r.overlap_covisible_sec);
        if (r.gallery_max_unknown) {   // optional<int> -> size_t 라 override_if_set 대신 직접
            gallery_params.max_unknown = static_cast<std::size_t>(*r.gallery_max_unknown);
            ++overridden;
        }
        overridden += override_if_set(gallery_params.prototype_window, r.prototype_window);
    }

    // 실효값(기본값 + 오버라이드 결과)을 기록 → 측정 로그만 보고 어떤 임계로
    // 돌렸는지 재현 가능해야 한다(W10-B/C).
    spdlog::info("tuning: {} param(s) overridden from env", overridden);
    spdlog::info("tracker: iou_thresh={}, max_missed={}s",
                 graph_params.tracker.iou_thresh, graph_params.tracker.max_missed_sec);
    spdlog::info("graph settle: radius_ratio={}, dwell={}s, settle={}s, leave={}s, merge={}s, occlusion_cover_min={}, "
                 "move_2d={}, move_2d_far_k={}, "
                 "radius_rel={}, transit_rel={}, transit_ratio={}, smooth={}s/{}, exit_margin={}px, exit_edges={}, "
                 "radius_box_k={}, radius_max_ratio={}, radius_box_scope={}",
                 graph_params.loiter_radius_ratio, graph_params.loiter_dwell_sec,
                 graph_params.settle_sec, graph_params.loiter_leave_sec,
                 graph_params.loiter_merge_sec, graph_params.occlusion_cover_min,
                 graph_params.move_require_2d, graph_params.move_2d_far_k,
                 graph_params.loiter_radius_rel,
                 graph_params.transit_dist_rel, graph_params.transit_dist_ratio,
                 graph_params.smooth_window_sec, graph_params.smooth_min_samples,
                 graph_params.exit_margin_px, graph_params.exit_edges_lr ? "lr" : "all", graph_params.radius_box_k,
                 graph_params.radius_max_ratio,
                 graph_params.radius_box_f1_only ? "f1" : "all");
    spdlog::info("graph fall: standing>={}, fallen<={}, window={}s, transition>={}s (upright -> first fallen; 0 = off), "
                 "descent>={}, z_cons<={}, no Transit for {}s after a Fall (until up again; 0 = off)",
                 graph_params.fall_aspect_standing, graph_params.fall_aspect_fallen,
                 graph_params.fall_window_sec, graph_params.fall_transition_min_sec, graph_params.fall_descent_min,
                 graph_params.fall_z_consistency, graph_params.fall_transit_suppress_sec);
    // 전이 최소 시간 ≥ window 면 직립 표본이 window 를 벗어나기 전에 조건을 채우기 어렵다 → Fall 이 사실상 나가지 않는다
    // (정확히 같은 값이면 window 경계의 한 표본으로 나갈 수는 있다).
    if (graph_params.fall_transition_min_sec >= graph_params.fall_window_sec)
        spdlog::warn("GRAPH_FALL_TRANSITION_MIN_SEC={} >= GRAPH_FALL_WINDOW_SEC={}: practically no Fall can be judged "
                     "(the upright sample leaves the window first). Lower it or set 0 to turn the check off.",
                     graph_params.fall_transition_min_sec, graph_params.fall_window_sec);
    const float stamp_back_loiter = graph_params.loiter_dwell_sec + graph_params.lead_loiter_sec;
    const float stamp_back_fall = graph_params.fall_window_sec + graph_params.lead_fall_sec;
    spdlog::info("event time: Loitering STARTED = judged - {:.1f}s, Fall = judged - {:.1f}s, Transit = departure (last "
                 "in-radius observation at the origin) - {:.1f}s, not earlier than judged/last seen - {:.1f}s "
                 "(leads loiter={}s fall={}s transit_depart={}s; clip [that - PRE, judged + POST])",
                 stamp_back_loiter, stamp_back_fall, graph_params.lead_transit_depart_sec,
                 graph_params.transit_back_max_sec, graph_params.lead_loiter_sec, graph_params.lead_fall_sec,
                 graph_params.lead_transit_depart_sec);
    // 발생 시각이 판정보다 이르다(위). 서버는 로컬 id(unknown-N)를 "이벤트 시각 + 5 s 이전의
    // 최신 감지"로 푼다(server LocalIdResolution.AS_OF_TOLERANCE_SECONDS). 판정 때 이미 해석된 id 라도 dwell 이 그 여유를
    // 넘으면 감지가 이벤트 시각 + 5 s 뒤일 수 있어 이름이 안 풀린다.
    if (const float back = std::max(stamp_back_loiter, stamp_back_fall); back > 4.0f)
        spdlog::warn("event time: an event is stamped {:.1f}s before it is judged (> 4 s) -> the server's 5 s as-of "
                     "tolerance may not resolve unknown-N names on it", back);
    // Transit 은 고정 간격이 아니라 출발 시각이다: 판정 − 시각이 상한까지 갈 수 있다(12/3 재생 중앙값 2.4 s, 최대 5.2 s [계산]).
    // 상한이 5 s 를 넘으면 그런 Transit 의 unknown-N 은 감지가 출발 + 5 s 보다 늦을 때 이름이 안 풀릴 수 있다 — 기본값(6 s)에서도
    // 해당하므로 warn 이 아니라 info 로 남긴다.
    // 상한이 lead 보다 작으면 lead 가 온전히 적용되지 못한다: 시각은 판정 − 상한에서 잘려, 출발이 방금이어도 출발 − lead 가 안 된다.
    if (graph_params.transit_back_max_sec < graph_params.lead_transit_depart_sec)
        spdlog::warn("event time: EVENT_TRANSIT_BACK_MAX_SEC ({:.1f}s) < EVENT_LEAD_TRANSIT_DEPART_SEC ({:.1f}s) -> a Transit is "
                     "never stamped more than {:.1f}s before it is judged, so the departure lead is cut short",
                     graph_params.transit_back_max_sec, graph_params.lead_transit_depart_sec,
                     graph_params.transit_back_max_sec);
    if (graph_params.transit_back_max_sec > 5.0f)
        spdlog::info("event time: a Transit can be stamped up to {:.1f}s before it is judged (EVENT_TRANSIT_BACK_MAX_SEC) "
                     "-> beyond the server's 5 s as-of tolerance an unknown-N detected later than that may stay unresolved "
                     "on a long, slow move", graph_params.transit_back_max_sec);
    spdlog::info("depth sampler: inner_ratio={}, percentile={}, max_samples={}",
                 depth_params.inner_ratio, depth_params.percentile, depth_params.max_samples);

    // ----------------------------------------------
    // 1.85. Re-ID 추출기 (REQ-02) — graph 에 비소유 포인터로 주입
    // ----------------------------------------------
    // 실패 정책: 엔진 누락/로드 실패/USE_CUDA 없음 → warn 후 Re-ID 없이 계속.
    // Re-ID 는 부가 기능이라 이벤트 감지(핵심)를 막지 않는다. 런타임 CUDA 오류는
    // graph 가 잡아서 끈다(R3a). 선언 순서상 stgraph 보다 먼저 → 나중에 파괴(수명 보장).
    std::unique_ptr<graph::IReIdExtractor> reid_extractor;
    if (cfg.reid_enabled) {
#ifdef USE_CUDA
        try {
            reid_extractor = std::make_unique<inference::CudaReIdExtractor>(cfg.reid_engine_path);
        }
        catch (const std::exception& e) {
            spdlog::warn("Re-ID disabled: extractor init failed ({}). "
                         "Build the engine on this device: tools/model_export/build_reid_engine.sh",
                         e.what());
        }
#else
        spdlog::warn("REID_ENABLED=1 but built without USE_CUDA -> Re-ID disabled");
#endif
    }
    {
        const auto& rp = graph_params.reid;
        spdlog::info("reid policy: min_hits={}, min_track={}s, min_box={}x{}, skip_border={}, samples={}, "
                     "interval={}s, max_per_frame={}, match_thresh={}, observe_margin={}, overlap_ioa={}, "
                     "overlap_covisible={}s",
                     rp.min_hits, rp.min_track_sec, rp.min_box_w, rp.min_box_h, rp.skip_border, rp.samples,
                     rp.sample_interval_sec, rp.max_per_frame, rp.match_thresh, rp.observe_margin,
                     rp.overlap_ioa, rp.overlap_covisible_sec);
    }

    // 정체성 갤러리. Unknown id = 64비트 무작위(unknown-<16 hex>) → 재시작·재설치·카메라가 달라도 겹치지
    // 않는다(예전 unknown-N 순번과 그것을 지키던 .seq 파일은 없어짐). 이후: 서버 동기화로 교체 (IProfileGallery 뒤).
    identity::InMemoryProfileGallery gallery(gallery_params);
    spdlog::info("gallery: unknown ids are random 64-bit (unknown-<16 hex>)");

    // 파일 로드. 실패(깨진 파일/형식 불일치)면 빈 갤러리로 돌되 종료 시 저장하지 않는다
    // → 사람이 고치던 파일이나 다른 버전 파일을 빈 갤러리로 덮어써 날리는 사고 방지.
    bool gallery_save_enabled = !cfg.reid_gallery_file.empty();
    if (gallery_save_enabled) {
        const auto lr = identity::loadGallery(cfg.reid_gallery_file, gallery);
        if (!lr.ok) {
            gallery_save_enabled = false;
            spdlog::error("gallery: load failed ({}): {} -> starting empty, will NOT save on exit",
                          cfg.reid_gallery_file, lr.error);
        } else if (lr.file_found) {
            spdlog::info("gallery: loaded {} profile(s) ({} known) from {}", lr.profiles, lr.known,
                         cfg.reid_gallery_file);
        } else {
            spdlog::info("gallery: {} not found -> new gallery (saved on exit)",
                         cfg.reid_gallery_file);
        }
    }
    spdlog::info("gallery params: max_unknown={}, prototype_window={}",
                 gallery.params().max_unknown, gallery.params().prototype_window);

    graph::SpatioTemporalGraph stgraph(
        cfg.width, cfg.height, graph_params, reid_extractor.get(), &gallery);
    // UnknownDetected 얼굴 사진 (post-freeze F). FACE_MODEL 이 없거나 Re-ID 가 꺼져 있으면 끔(지금처럼 즉시 몸 crop).
    std::unique_ptr<graph::IFaceScorer> face_scorer;
    if (!cfg.face_model.empty() && reid_extractor) {
        try {
            inference::YuNetFaceScorer::Params fp;
            fp.model_path = cfg.face_model;
            face_scorer = std::make_unique<inference::YuNetFaceScorer>(fp);
        } catch (const std::exception& e) {
            spdlog::error("face: cannot load {} ({}) -> face photo OFF", cfg.face_model, e.what());
        }
    }
    {
        graph::SpatioTemporalGraph::FacePhotoPolicy fpol;
        if (cfg.face_good) fpol.good = *cfg.face_good;
        if (cfg.face_wait_sec) fpol.wait_sec = *cfg.face_wait_sec;
        if (cfg.face_every_n) fpol.every_n = *cfg.face_every_n;
        stgraph.setFaceScorer(face_scorer.get(), fpol);
    }
    // 박스 로그의 좌표계(분석 스크립트가 경계 판정에 씀)
    if (stgraph.tracker().boxLogEnabled())
        spdlog::info("trkbox: on frame={}x{} max_lines={} (measurement only, event classes only)", cfg.width,
                     cfg.height, graph_params.tracker.log_boxes_max);

    // Re-ID 계측 로그 (orchestrator 주기 / 종료 totals 공용).
    // 주기 로그는 orchestrator 스레드 안, totals 는 orchestrator.stop() 후 → 경합 없음.
    auto log_reid = [&stgraph](const char* tag) {
        const auto& st = stgraph.reidStats();
        if (st.calls == 0 && !st.disabled_by_error && !stgraph.reidEnabled()) return;
        spdlog::info("{}: reid calls={}, ok={}, failed={}, completed={}, "
                     "mean={:.2f}ms, max={:.2f}ms, max_in_frame={}, enabled={}{} | "
                     "identity known={}, seen_before={}, new_unknown={}, overlap_skipped={}, observe_skipped={}",
                     tag, st.calls, st.ok, st.failed, st.completed,
                     st.calls ? st.total_ms / static_cast<double>(st.calls) : 0.0,
                     st.max_ms, st.max_in_frame, stgraph.reidEnabled(),
                     st.disabled_by_error ? " (disabled by error)" : "",
                     st.matched_known, st.matched_unknown, st.new_unknown, st.overlap_skipped,
                     st.observe_skipped);
    };
    spdlog::info("SpatioTemporalGraph ready ({}x{}, loiter_classes={})",
                 cfg.width, cfg.height,
                 cfg.event_classes.empty() ? std::string("all")
                                           : std::to_string(cfg.event_classes.size()));

    // ----------------------------------------------
    // 1.9. Transmit (이벤트 전송 — DIP 인터페이스 뒤로)
    // ----------------------------------------------
    // USE_GRPC: GrpcClientAgent(1회 전송 + 결과 분류) 를 EventForwarder(5.5)가 감싸
    //   보관·재시도·순서를 맡는다. 서버가 죽어도 drop 하지 않고 복구까지 보관.
    // 그 외: LoggingTransmitter(이벤트를 로그로만).
    // event_id 접두사. 메타데이터와 클립이 같은 값을 써야 서버에서 결합된다.
    const std::string camera_id = cfg.camera_id.empty() ? std::string("cam-01") : cfg.camera_id;
    // 서버→엣지 프로필 동기화(post-freeze G). 폴링은 자기 스레드, 적용(갤러리·graph)은 orchestrator 스레드에서 프레임 사이에
    // (갤러리·graph 는 thread-safe 아님). 바뀌면 바로 저장 — 삭제된 사람의 생체 벡터가 파일에서도 사라져야 삭제가 끝난다.
    std::unique_ptr<transmit::ProfileSyncAgent> profile_sync;
    identity::SyncApplyState sync_state;
    constexpr std::size_t kReIdDim = 512;   // OSNet x1_0 출력 — 빈 갤러리에서 서버 임베딩 후퇴 경로가 받을 차원
    bool sync_save_pending = false;   // 저장 실패 → 다음 drain 에서 다시(변경이 없어도)
    auto apply_profile_sync = [&]() {
        if (!profile_sync) return;
        const auto batches = profile_sync->drain();
        if (batches.empty() && !sync_save_pending) return;
        bool changed = sync_save_pending;
        int upserts = 0, unmatched = 0, from_subs = 0, from_embedding = 0, bad_vectors = 0, rebuilt = 0;
        int rebuild_skipped = 0, pair_removes = 0;
        std::size_t remaps = 0, removed = 0;
        for (const auto& batch : batches) {
            const auto r = identity::applyProfileChanges(gallery, batch, sync_state, kReIdDim);
            if (r.resync) {   // 역행: 남은 페이지는 어긋난 since 기준 → 버리고 since=0(전체 목록)부터
                profile_sync->requestResync();
                break;
            }
            identity::applyGraphOps(stgraph, r);   // 적용된 순서대로(다시 만들기 쌍: forget(p) 뒤 remap(u → p))
            changed = changed || r.changed;
            upserts += r.upserts;
            unmatched += r.unmatched;
            from_subs += r.created_from_subs;
            from_embedding += r.created_from_embedding;
            bad_vectors += r.bad_vectors;
            rebuilt += r.rebuilt;
            rebuild_skipped += r.rebuild_skipped;
            pair_removes += r.pair_removes_ignored;
            remaps += r.remaps.size();
            removed += r.removed.size();
        }
        if (!changed || !gallery_save_enabled) return;
        // 페이지 여러 개(reset)도 저장은 drain 1회에 한 번(fsync+rename 은 수 ms~)
        std::string err;
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = identity::saveGallery(cfg.reid_gallery_file, gallery, &err);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        sync_save_pending = !ok;
        if (ok)
            spdlog::info("profile sync: applied {} page(s) -> version {} (upserts={} remaps={} removed={} rebuilt={} "
                         "rebuild_skipped={} pair_removes_ignored={} unmatched={} from_subs={} from_embedding={} "
                         "bad_vectors={}), gallery saved in {:.1f} ms{}", batches.size(), gallery.syncVersion(), upserts,
                         remaps, removed, rebuilt, rebuild_skipped, pair_removes, unmatched, from_subs, from_embedding,
                         bad_vectors, ms, err.empty() ? "" : " (dir fsync failed: " + err + ")");
        else
            spdlog::error("profile sync: gallery save failed ({}) -> removed profiles may come back after a restart; "
                          "retrying with the next frame", err);
    };
#ifdef USE_GRPC
    const auto& xt = cfg.transmit_tuning;
    transmit::GrpcClientAgent::Params gp;
    if (!cfg.grpc_server_address.empty()) gp.server_address = cfg.grpc_server_address;
    if (xt.rpc_timeout_ms) gp.rpc_timeout = std::chrono::milliseconds(*xt.rpc_timeout_ms);
    gp.security = sec.channel;
    gp.credential = sec.credential;
    const std::string sync_address = gp.server_address;
    transmit::GrpcClientAgent grpc_agent(std::move(gp));
    // 갤러리 로드가 실패해 저장을 끈 실행에서는 동기화도 하지 않는다(저장 못 하는 갤러리를 바꾸지 않음)
    const bool gallery_ok = cfg.reid_gallery_file.empty() || gallery_save_enabled;
    if (cfg.profile_sync_enabled && reid_extractor && gallery_ok) {
        transmit::GrpcProfileChangesSource::Params sp;
        sp.server_address = sync_address;
        sp.security = sec.channel;
        sp.credential = sec.credential;
        transmit::ProfileSyncAgent::Params ap;
        ap.camera_id = camera_id;
        // 저장된 camera 가 다르면(다른 카메라의 갤러리 파일) 처음부터 — 적용 쪽이 그 서버 프로필을 지운다
        ap.start_version = gallery.syncCamera() == camera_id ? gallery.syncVersion() : 0;
        if (cfg.profile_sync_sec) ap.period = std::chrono::seconds(*cfg.profile_sync_sec);
        profile_sync = std::make_unique<transmit::ProfileSyncAgent>(
            ap, std::make_unique<transmit::GrpcProfileChangesSource>(std::move(sp)));
        profile_sync->start();
    } else {
        spdlog::info("profile sync: OFF ({})", !cfg.profile_sync_enabled ? "PROFILE_SYNC_ENABLED=0"
                                               : !reid_extractor       ? "Re-ID off"
                                                                       : "gallery load failed");
    }

    // 기기 인증 거부 상태 — 이벤트 전송 워커와 클립 업로더가 공유(한쪽 거부 = 양쪽 보류, 한쪽 수용 = 양쪽 해제).
    // 선언 위치 = 두 워커보다 먼저 → 나중에 소멸.
    transmit::AuthGate::Params agp;
    if (xt.auth_retry_base_ms) agp.base = std::chrono::milliseconds(*xt.auth_retry_base_ms);
    if (xt.auth_retry_max_ms)  agp.max  = std::chrono::milliseconds(*xt.auth_retry_max_ms);
    transmit::AuthGate auth_gate(agp);

    // 영속 저장소. nullptr = 메모리 보관만(프로세스 종료 시 소실).
    // Redis 가 지금 꺼져 있어도 객체는 만든다 — 연결 실패면 store 가 warn 후 주기적으로
    // 재연결하고, 그동안 forwarder 는 메모리로 보관하다가 복구되면 옮긴다(장애 격리).
    // 선언 위치(5.5 의 forwarder 보다 앞) = 소멸 순서: forwarder 가 먼저 끝난다.
    std::unique_ptr<transmit::IEventStore> event_store_owner;
    std::int64_t store_max_pending = 0;   // 저장소의 대기 상한(0 = 저장소 없음) — 아래 장면 보호 기준과 견준다
#ifdef USE_REDIS
    if (cfg.event_store_enabled) {
        transmit::RedisEventStore::Params rp;
        if (!cfg.redis_host.empty())   rp.host = cfg.redis_host;
        if (xt.redis_port)             rp.port = *xt.redis_port;
        if (xt.store_max_pending)      rp.max_pending = *xt.store_max_pending;
        if (xt.store_max_dead_letter)  rp.max_dead_letter = *xt.store_max_dead_letter;
        rp.key_prefix = "edge:" + camera_id;   // 카메라별 키 (같은 Redis 를 공유해도 안 섞임)
        store_max_pending = rp.max_pending;
        event_store_owner = std::make_unique<transmit::RedisEventStore>(std::move(rp));
    } else {
        spdlog::info("event store: disabled (EVENT_STORE_ENABLED=0) -> memory only");
    }
#else
    spdlog::info("event store: built without USE_REDIS -> memory only "
                 "(events held in memory are lost on restart)");
#endif
    transmit::IEventStore* event_store = event_store_owner.get();
#else
    std::unique_ptr<transmit::ITransmitter> transmitter;
    if (!cfg.grpc_server_address.empty())
        spdlog::warn("GRPC_SERVER_ADDRESS='{}' is set but built without USE_GRPC "
                     "-> LoggingTransmitter (events are NOT sent)",
                     cfg.grpc_server_address);
    transmitter = std::make_unique<transmit::LoggingTransmitter>();
#endif

    // ----------------------------------------------
    // 1.95. 이벤트 클립 (REQ-01: 감지 → 메타데이터 + 클립 업로드)
    // ----------------------------------------------
    // 인코딩 패킷 → ClipRecorder(링 + 이벤트별 세션) → ClipPackager(faststart MP4 + 메타 → 디스크 스풀)
    //   → ClipUploader(스풀 → StreamVideoClip). 메타데이터 경로와 스레드·채널·보관소가 모두 따로라
    //   클립(~1 MB) 전송이 느리거나 막혀도 메타데이터 전송은 그대로 간다.
    // 선언 순서 = 소멸 역순: 뒤의 것이 앞의 것을 참조(recorder→packager→uploader/spool→sender).
    std::unique_ptr<clip::IClipSender> clip_sender;
    std::unique_ptr<clip::ClipSpool> clip_spool;
    std::unique_ptr<clip::ClipUploader> clip_uploader;
    std::unique_ptr<clip::ClipPackager> clip_packager;
    std::unique_ptr<clip::ClipRecorder> clip_recorder;
    // 체류 전체 영상(CLIP_STAY_ENABLED): 같은 링에서 카메라 연속 녹화 조각을 만들어 따로 보낸다.
    // StayRecorder(run·조각·체류) → StayPackager(TS/fMP4 mux → 조각 스풀) → ClipUploader(조각 스풀 → StreamVideoClip).
    // sender(채널)·스풀·업로더·packager 가 이벤트 클립과 따로라, 조각이 밀려도 Fall·STARTED 클립은 기다리지 않는다.
    // 인증 상태(AuthGate)만 함께 쓴다. 선언 순서 = 소멸 역순(stay_recorder 가 clip_recorder 의 링을 읽는다).
    std::unique_ptr<clip::IClipSender> stay_sender;
    std::unique_ptr<clip::ClipSpool> stay_spool;
    std::unique_ptr<clip::ClipUploader> stay_uploader;
    std::unique_ptr<clip::StayPackager> stay_packager;
    std::unique_ptr<clip::StayRecorder> stay_recorder;
    // 이벤트 종류별 클립 창(clip_window.hpp). 기본값은 ClipWindowConfig, .env 로 덮는다.
    //  - Loitering STARTED 의 PRE (post-freeze V5): STARTED 시각 = 머물기 시작 − 0.5 s 라 공통 PRE 8 s 면 클립 앞 약 8.5 s 가
    //    걸어오는 장면, 머무는 장면은 끝 약 5 s 뿐이었다(12/3 촬영본 재생, 사용자 지적 "체류와 이동이 섞임").
    //    3 s → 클립 = 머물기 약 3.5 s 전 ~ 판정 + POST. 어디서 왔는지는 같은 도착의 Transit SETTLED 클립이 보여 준다.
    //  - Fall 의 POST (사용자 결정 12-04): 5 s — 넘어진 뒤 상황까지. PRE 는 공통 8 s.
    //  - Loitering STARTED 의 POST (사용자 결정 12-04): 4 s — 클립이 판정 + 4 s 에 끝난다.
    //  - Transit·Loitering ENDED 는 공통 PRE/POST 그대로.
    clip::ClipWindowConfig clip_windows;
    // 클립 분기가 실제로 떴는가(grabber.start 후 확정). x264enc 없음 → fallback 파이프라인이면 false
    // → 새 클립 요청 안 함(스풀에 남은 이전 클립 업로드는 계속).
    std::atomic<bool> clip_live{false};
    if (cfg.clip.enabled) {
        const auto& ct = cfg.clip_tuning;
#ifdef USE_GRPC
        transmit::GrpcClipSender::Params csp;
        if (!cfg.grpc_server_address.empty()) csp.server_address = cfg.grpc_server_address;
        if (ct.rpc_timeout_ms) csp.stream_timeout = std::chrono::milliseconds(*ct.rpc_timeout_ms);
        if (ct.stall_timeout_ms) csp.stall_timeout = std::chrono::milliseconds(*ct.stall_timeout_ms);
        if (ct.finish_timeout_ms) csp.finish_timeout = std::chrono::milliseconds(*ct.finish_timeout_ms);
        csp.security = sec.channel;
        csp.credential = sec.credential;
        clip_sender = std::make_unique<transmit::GrpcClipSender>(std::move(csp));
#else
        clip_sender = std::make_unique<clip::LoggingClipSender>();
#endif
        constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
        clip::ClipSpool::Params sp;
        sp.root = cfg.clip_spool_dir;
        if (ct.spool_max_gb)      sp.max_bytes      = static_cast<std::uint64_t>(*ct.spool_max_gb * kGiB);
        if (ct.spool_min_free_gb) sp.min_free_bytes = static_cast<std::uint64_t>(*ct.spool_min_free_gb * kGiB);
        if (ct.dead_max)          sp.max_dead       = static_cast<std::size_t>(*ct.dead_max);
        const auto spool_max = sp.max_bytes, spool_free = sp.min_free_bytes;
        clip_spool = std::make_unique<clip::ClipSpool>(std::move(sp));

        clip::ClipUploader::Params up;
#ifdef USE_GRPC
        up.auth_gate = &auth_gate;
#endif
        clip_uploader = std::make_unique<clip::ClipUploader>(up, *clip_spool, *clip_sender);

        clip::ClipPackager::Params kp;
        kp.camera_id = camera_id;
        kp.width = cfg.clip.width;
        kp.height = cfg.clip.height;
        kp.fps = cfg.clip.fps;
        clip_packager = std::make_unique<clip::ClipPackager>(
            std::move(kp), *clip_spool, *clip_sender, [u = clip_uploader.get()] { u->notify(); });

        clip::ClipRecorder::Params rp;
        clip_windows.pre_sec = ct.pre_sec.value_or(static_cast<float>(rp.pre_ns / 1e9));
        clip_windows.post_sec = ct.post_sec.value_or(static_cast<float>(rp.post_ns / 1e9));
        if (ct.pre_loiter_sec) clip_windows.pre_loiter_started_sec = *ct.pre_loiter_sec;
        if (ct.post_fall_sec) clip_windows.post_fall_sec = *ct.post_fall_sec;
        if (ct.post_loiter_started_sec) clip_windows.post_loiter_started_sec = *ct.post_loiter_started_sec;
        if (ct.pre_sec)  rp.pre_ns  = secToNs(*ct.pre_sec);
        if (ct.post_sec) rp.post_ns = secToNs(*ct.post_sec);
        if (ct.merge) rp.merge = *ct.merge;
        if (ct.merge_tol_ms) rp.merge_tol_ns = static_cast<std::uint64_t>(*ct.merge_tol_ms) * 1'000'000ULL;
        if (ct.merge_max_span_sec) rp.merge_max_span_ns = secToNs(*ct.merge_max_span_sec);
        if (rp.merge && rp.merge_max_span_ns < rp.merge_tol_ns)
            spdlog::warn("clip merge: CLIP_MERGE_MAX_SPAN_SEC ({:.1f}s) is below CLIP_MERGE_TOL_MS ({:.1f}s) -> the span "
                         "is the effective tolerance", rp.merge_max_span_ns / 1e9, rp.merge_tol_ns / 1e9);
        // 링 window = 가장 긴 PRE + 가장 긴 POST(종류별 값 포함) + GOP 1 s + 늦은 이벤트 여유 (clip_window.hpp).
        clip::ClipRingInputs ri;
        ri.max_missed_sec = graph_params.tracker.max_missed_sec;
        ri.loiter_merge_sec = graph_params.loiter_merge_sec;
        ri.loiter_leave_sec = graph_params.loiter_leave_sec;
        ri.loiter_back_sec = graph_params.loiter_dwell_sec + graph_params.lead_loiter_sec;
        ri.fall_back_sec = graph_params.fall_window_sec + graph_params.lead_fall_sec;
        // Transit 시각 = 출발 − lead, 판정보다 최대 transit_back_max 이르다 → 링은 그 상한만큼 거슬러 올라간다
        ri.transit_back_sec = std::max(graph_params.transit_back_max_sec, 0.0f);
        // 얼굴 사진 대기(F): UnknownDetected 가 클립 대상이면 해석 순간보다 최대 FACE_WAIT_SEC(+ 트랙 소멸 판정) 늦게
        // 수용된다 → 그만큼 더 거슬러 올라간다(안 하면 30 s 대기 뒤 "older than ring window -> no clip", 리뷰 F-1).
        const bool face_clip = !cfg.face_model.empty() && cfg.reid_enabled && clipWanted(cfg.clip_event_types,
                                                                                         graph::EventType::UnknownDetected);
        ri.face_late_sec = face_clip ? static_cast<double>(cfg.face_wait_sec.value_or(30.0f)) +
                                           graph_params.tracker.max_missed_sec + 1.0
                                     : 0.0;
        rp.ring.window_ns = clip::clipSecToNs(clip::clipRingWindowSec(clip_windows, ri));
        // 바이트 상한 = 설정 비트레이트로 window 를 채우는 양의 2배(키프레임/장면 변화 여유), 최소 16 MiB.
        const double ring_bytes = cfg.clip.bitrate_kbps * 1000.0 / 8.0 * (rp.ring.window_ns / 1e9) * 2.0;
        // 상한 256 MiB: 극단 설정(머무름 병합·트랙 유지 시간을 수백 초로)에서 메모리를 GB 단위로 잡지 않게.
        // 넘으면 오래된 패킷부터 밀려나 늦은 이벤트 클립이 잘릴 수 있다(truncated 로 표시됨).
        constexpr double kRingCapBytes = 256.0 * 1024 * 1024;
        if (ring_bytes > kRingCapBytes)
            spdlog::warn("clip ring: {:.0f} s window would need {:.0f} MB -> capped at 256 MB (late clips may be "
                         "truncated; check GRAPH_LOITER_MERGE_SEC / TRACKER_MAX_MISSED_SEC / GRAPH_LOITER_DWELL_SEC / "
                         "EVENT_LEAD_*_SEC / CLIP_PRE_*_SEC / CLIP_POST_*_SEC)",
                         rp.ring.window_ns / 1e9, ring_bytes / (1024.0 * 1024.0));
        rp.ring.max_bytes = std::max<std::size_t>(16u << 20,
                                                  static_cast<std::size_t>(std::min(ring_bytes, kRingCapBytes)));
        spdlog::info("clip upload: pre={:.1f}s (loitering started {:.1f}s) post={:.1f}s (fall {:.1f}s, loitering started "
                     "{:.1f}s) ring={:.1f}s/{} MB, spool max={:.1f} GB min_free={:.1f} GB, merge={}, shutdown grace={:.1f}s",
                     rp.pre_ns / 1e9, clip_windows.pre_loiter_started_sec, rp.post_ns / 1e9, clip_windows.post_fall_sec,
                     clip_windows.post_loiter_started_sec, rp.ring.window_ns / 1e9, rp.ring.max_bytes >> 20,
                     spool_max / kGiB, spool_free / kGiB,
                     rp.merge ? fmt::format("on (tol {:.1f}s to the nearest, span <= {:.1f}s, max +{})",
                                            rp.merge_tol_ns / 1e9, rp.merge_max_span_ns / 1e9, rp.merge_max_extra)
                              : std::string("off"),
                     cfg.clip_shutdown_grace_ms / 1000.0);
        clip_recorder = std::make_unique<clip::ClipRecorder>(
            rp, [k = clip_packager.get()](clip::RawClip&& c) { k->submit(std::move(c)); });
        if (cfg.clip_stay.enabled && clipWanted(cfg.clip_event_types, graph::EventType::Loitering)) {
            const auto& cs = cfg.clip_stay;
#ifdef USE_GRPC
            transmit::GrpcClipSender::Params ssp;   // 이벤트 클립과 같은 설정, 자기 채널
            if (!cfg.grpc_server_address.empty()) ssp.server_address = cfg.grpc_server_address;
            if (ct.rpc_timeout_ms) ssp.stream_timeout = std::chrono::milliseconds(*ct.rpc_timeout_ms);
            if (ct.stall_timeout_ms) ssp.stall_timeout = std::chrono::milliseconds(*ct.stall_timeout_ms);
            if (ct.finish_timeout_ms) ssp.finish_timeout = std::chrono::milliseconds(*ct.finish_timeout_ms);
            ssp.security = sec.channel;
            ssp.credential = sec.credential;
            stay_sender = std::make_unique<transmit::GrpcClipSender>(std::move(ssp));
#else
            stay_sender = std::make_unique<clip::LoggingClipSender>();
#endif
            clip::ClipSpool::Params ssp2;
            // 이벤트 클립 스풀 아래 하위 디렉터리(부모 = 방금 만든 0700 스풀 root). 스풀 경로가 비면 메모리만(그대로).
            ssp2.root = cfg.clip_spool_dir.empty() ? std::string() : cfg.clip_spool_dir + "/stay";
            ssp2.max_bytes = cs.spool_max_bytes();
            ssp2.min_free_bytes = spool_free;   // 파일시스템 여유 하한은 같은 값(CLIP_SPOOL_MIN_FREE_GB)
            ssp2.max_dead = 20;                 // 거부된 조각은 조금만 남긴다(진단용 — 조각 하나가 약 1.6 MB)
            ssp2.fifo = true;                   // 오래된 조각부터 보내고, 차면 오래된 조각부터 버린다
            stay_spool = std::make_unique<clip::ClipSpool>(std::move(ssp2));
            // 같은 AuthGate. 앞을 막는 조각 dead-letter 는 조각 업로더만 켠다(이벤트 클립 스풀은 새 것이 먼저라 막히지 않는다).
            // 서버 도달 증거는 공유 AuthGate 의 accept — USE_GRPC 가 아니면 게이트가 따로라 증거가 없어 동작하지 않는다.
            clip::ClipUploader::Params sup = up;
            sup.stuck_max_transient = cs.stuck_max_transient;
            stay_uploader = std::make_unique<clip::ClipUploader>(sup, *stay_spool, *stay_sender);

            clip::StayPackager::Params skp;
            skp.camera_id = camera_id;
            skp.width = cfg.clip.width;
            skp.height = cfg.clip.height;
            skp.fps = cfg.clip.fps;
            skp.format = clip::parseSegmentFormat(cs.format).value_or(clip::SegmentFormat::Ts);
            stay_packager = std::make_unique<clip::StayPackager>(
                std::move(skp), *stay_spool, *stay_sender, [u = stay_uploader.get()] { u->notify(); });

            clip::StayRecorder::Params srp;
            srp.pre_ns = clip::clipSecToNs(clip_windows.pre_loiter_started_sec);   // 체류 시작 앞 = STARTED 클립의 PRE
            srp.post_ns = rp.post_ns;                                              // 체류 끝 뒤 = 공통 POST(ENDED 클립의 POST)
            srp.segment_ns = secToNs(cs.segment_sec);
            srp.max_stay_ns = secToNs(cs.max_sec);
            stay_recorder = std::make_unique<clip::StayRecorder>(
                srp, [r = clip_recorder.get()](std::uint64_t target_ns) { return r->ringFrom(target_ns); },
                [k = stay_packager.get()](clip::RawSegment&& sg) { k->submit(std::move(sg)); });
            spdlog::info("clip stay: recording while a stay is open -> {} segments of {:.0f}s (pre={:.1f}s post={:.1f}s, "
                         "per-stay max={:.0f}s, at most {} stays per segment), spool={} max={:.2f} GB (oldest first), "
                         "ENDED of a covered stay sends no clip",
                         cs.format, cs.segment_sec, srp.pre_ns / 1e9, srp.post_ns / 1e9, cs.max_sec,
                         clip::kMaxSegmentEpisodes, cfg.clip_spool_dir.empty() ? std::string("(memory)") : cfg.clip_spool_dir + "/stay",
                         cs.spool_max_gb);
        }
    } else {
        spdlog::info("clip: disabled (CLIP_ENABLED=0) -> events are sent without clips");
    }

    // 이벤트가 전송 계층에 수용되어 event_id 가 확정된 순간 → 그 이벤트의 클립 세션을 연다
    // (메타데이터와 같은 id·같은 wall 시각 → 서버에서 결합). 전송 워커 스레드에서 불린다.
    // JPEG 인코딩(360p, 수 ms)은 여기서 — orchestrator(depth 페이스)는 축소만 하고 넘긴다.
    // scene_memo: 매퍼(encode)가 방금 만든 UnknownDetected 장면 JPEG — 같은 이벤트의 수용 훅이 대표 이미지로 다시 쓴다
    // (transmit::SceneJpegMemo: 인코더가 clear → store, 훅이 takeFor. 둘 다 전송 워커 스레드).
    transmit::SceneJpegMemo scene_memo;
    bool clip_track_warned = false;
    auto on_event_accepted = [&](const graph::Event& ev, const transmit::EventStamp& st) {
        // 클립 대상이 아니어도 먼저 꺼내 비운다 — 이미지 bytes 를 이벤트 한 건보다 오래 들고 있지 않는다.
        std::string scene_jpeg = scene_memo.takeFor(ev.keyframe);
        if (!clip_recorder || !clip_live.load() || !clipWanted(cfg.clip_event_types, ev.type)) return;
        // 체류 전체 영상: 조각으로 덮인 체류의 ENDED 는 클립을 요청하지 않는다 — 대표로도, 다른 클립의 extra 로도 실리지 않는다
        // (재생은 조각으로, proto ClipHeader.episode_ids 주석). 덮이지 않은 체류(상한에 걸림·녹화를 열지 못함)는 원래대로.
        const graph::LoiteringData* stay =
            stay_recorder && ev.type == graph::EventType::Loitering ? &std::get<graph::LoiteringData>(ev.payload) : nullptr;
        if (stay && stay->episode_seq == 0) stay = nullptr;   // episode 번호 없는 이벤트는 조각과 연결할 수 없다
        if (stay && stay->phase == graph::LoiterPhase::Ended &&
            stay_recorder->onStayEnded(transmit::episodeId(st.instance_id, stay->episode_seq), ev.timestamp_ns)) {
            spdlog::debug("clip: {} (loitering ended) is covered by recording segments -> no clip", st.event_id);
            return;
        }
        clip::ClipRequest req;
        req.event_id = st.event_id;
        req.event_ts_ns = ev.timestamp_ns;
        req.judged_ts_ns = ev.judgedNs();   // 클립 = [발생 − PRE, 판정 + POST]
        req.event_wall_ms = st.wall_time_unix_ms;
        req.track_id = ev.track_id;   // 병합: 다른 트랙끼리는 사진(keyframe)이 한쪽에만 있을 때만 합친다
        // 그래프가 내는 클립 대상 이벤트는 항상 트래커 id(≥ 0)를 갖는다. 음수면 "다른 트랙은 따로" 규칙이 조용히
        // 꺼진다(ClipRecorder 는 모르는 트랙을 같은 트랙처럼 다룬다) → 그런 이벤트 경로가 생기면 드러나게 1 회 알린다.
        if (ev.track_id < 0 && !clip_track_warned) {   // 전송 워커 스레드에서만 읽고 쓴다
            clip_track_warned = true;
            spdlog::warn("clip: event {} (type {}) has no track id ({}) -> the different-track merge rule cannot apply "
                         "to it (reported once)", st.event_id, static_cast<int>(ev.type), ev.track_id);
        }
        // UnknownDetected: 대표 이미지와 장면이 같은 축소본이다 → 방금 매퍼가 만든 scene JPEG 을 다시 쓴다(인코딩 1회).
        // 같은 버퍼가 아니거나 장면 JPEG 이 없으면(장면 인코딩 실패·outbox 밀림으로 뺌·다른 종류 이벤트) 직접 인코딩한다.
        if (!scene_jpeg.empty())
            req.keyframe_jpeg = std::move(scene_jpeg);
        else
            req.keyframe_jpeg = transmit::encodeFrameJpeg(ev.keyframe, "clip keyframe");
        const bool loiter_started = ev.type == graph::EventType::Loitering &&
                                    std::get<graph::LoiteringData>(ev.payload).phase == graph::LoiterPhase::Started;
        // 종류별 창: Loitering STARTED 는 PRE 가 짧고 POST 가 길다, Fall 은 POST 가 길다 (그 밖은 공통값)
        const clip::ClipWindow win = clip::clipWindowFor(
            clip_windows, ev.type == graph::EventType::Fall ? clip::ClipKind::Fall
                              : loiter_started ? clip::ClipKind::LoiterStarted : clip::ClipKind::Other);
        req.pre_ns = win.pre_ns;
        req.post_ns = win.post_ns;
        // 병합 때 대표 고르기(keyframe 있는 쪽이 먼저): 넘어짐 > 체류 시작 > 이동 > 그 밖
        req.priority = ev.type == graph::EventType::Fall ? 3 : loiter_started ? 2
                     : ev.type == graph::EventType::Transit ? 1 : 0;
        clip_recorder->request(std::move(req));
        // STARTED 클립은 그대로 보내고, 그 체류의 녹화를 연다(열린 run 이 있으면 합류).
        // 시각 기준 = 이 STARTED 의 스탬프 한 쌍(steady ↔ wall) — run 을 열면 그 run 의 조각 시각이 여기서 환산된다.
        if (stay && loiter_started) {
            clip::StayRecorder::StayStart ss;
            ss.episode_id = transmit::episodeId(st.instance_id, stay->episode_seq);
            ss.instance_id = st.instance_id;
            ss.start_ns = stay->episode_start_ns ? stay->episode_start_ns : ev.timestamp_ns;
            ss.stamp_ts_ns = ev.timestamp_ns;
            ss.stamp_wall_ms = st.wall_time_unix_ms;
            stay_recorder->onStayStarted(ss);
        }
    };

    auto log_clip = [&](const char* tag) {
        if (!clip_recorder) return;
        const auto r = clip_recorder->stats();
        const auto k = clip_packager->stats();
        const auto s = clip_spool->stats();
        const auto u = clip_uploader->stats();
        spdlog::info("{}: clip requested={}, completed={}, truncated={}, no_data={}, busy={}, open={}, merged={}, dup={}, "
                     "ring={:.1f}s/{} KB | packaged={} (raw={}, verify_failed={}), mux max={:.0f}ms | spool pending={} "
                     "({:.1f} MB, memory={}, dead={}, evicted={}, disk={}) | uploaded={} ({:.1f} MB), "
                     "transient={}, unsupported={}, unauthorized={}, dead={}, last_lag={:.2f}s",
                     tag, r.requested, r.completed, r.truncated, r.no_data, r.rejected_busy, r.open, r.merged, r.duplicate,
                     r.ring_span_sec, r.ring_bytes / 1024, k.packaged, k.raw_fallback, k.verify_failed,
                     k.max_mux_ms,
                     s.pending, s.pending_bytes / 1e6, s.memory, s.dead, s.evicted, s.disk_ok ? "ok" : "DOWN",
                     u.sent, u.sent_bytes / 1e6, u.transient, u.unsupported, u.unauthorized, u.dead,
                     u.last_lag_ms / 1000.0);
        if (!stay_recorder) return;
        const auto sr = stay_recorder->stats();
        const auto sk = stay_packager->stats();
        const auto ss = stay_spool->stats();
        const auto su = stay_uploader->stats();
        spdlog::info("{}: clip stay runs={} (open={}), segments={} (run_end={}, interrupted={}), stays covered={} "
                     "(open={}, capped={}, not covered={}), ended covered={} / own clip={}, ids dropped={} | "
                     "packaged={} ({:.1f} MB, mux_failed={}, verify_failed={}, queue_dropped={}), mux max={:.0f}ms | "
                     "spool pending={} ({:.1f} MB, memory={}, dead={}, evicted={}, disk={}) | uploaded={} ({:.1f} MB), "
                     "transient={}, unsupported={}, unauthorized={}, dead={} | init_changed={}",
                     tag, sr.runs, sr.run_open ? 1 : 0, sr.segments, sr.run_end, sr.interrupted, sr.stays_covered,
                     sr.open_stays, sr.stays_capped, sr.stays_rejected, sr.ended_covered, sr.ended_uncovered,
                     sr.episode_ids_dropped, sk.packaged, sk.bytes / 1e6, sk.mux_failed, sk.verify_failed, sk.queue_dropped,
                     sk.max_mux_ms, ss.pending, ss.pending_bytes / 1e6, ss.memory, ss.dead, ss.evicted,
                     ss.disk_ok ? "ok" : "DOWN", su.sent, su.sent_bytes / 1e6, su.transient, su.unsupported,
                     su.unauthorized, su.dead, sk.init_changed);
    };

    // ----------------------------------------------
    // 2. 큐
    // ----------------------------------------------
    // frame_queue: capture -> preprocess
    common::BoundedQueue<common::FrameHandle> yolo_frame_queue(
        2,
        common::BoundedQueue<common::FrameHandle>::DropPolicy::DropOldest);

    common::BoundedQueue<common::FrameHandle> depth_frame_queue(
        2,
        common::BoundedQueue<common::FrameHandle>::DropPolicy::DropOldest);

    // 추론 결과 큐 (워커 -> orchestrator)
    //   yolo_q: depth 가 느린 구성에서는 yolo 결과가 여러 개 쌓인다. orchestrator 가
    //           depth 페이스로 소비하며 depth 보다 과거 시각의 것은 버리거나 가장 가까운 후보로 쓴다
    //           (common/frame_join.hpp). 크기 4 + DropOldest = 못 따라가면 오래된 yolo 자동 폐기.
    //   depth_q: orchestrator 트리거. 버리면 그 트리거가 사라지므로 작게(2)
    //            두되 DropOldest 로 최신 우선.
    common::BoundedQueue<inference::InferenceOutput> yolo_q(
        4,
        common::BoundedQueue<inference::InferenceOutput>::DropPolicy::DropOldest);
    common::BoundedQueue<DepthResult> depth_q(
        2,
        common::BoundedQueue<DepthResult>::DropPolicy::DropOldest);
    // 동기화 페이지가 오면 orchestrator 를 깨운다 — 입력이 끊겨 프레임이 없어도 삭제가 미뤄지지 않게(리뷰 G5-3).
    // 드물다(서버 변경 때만). 이 guard 는 depth_q 보다 뒤에 선언 → 먼저 소멸해 콜백을 끊는다(어떤 반환 경로든).
    struct SyncWakeGuard {
        transmit::ProfileSyncAgent* a;
        ~SyncWakeGuard() { if (a) a->stop(); }   // join 까지 → 복사해 둔 콜백도 끝난 뒤(정상 경로는 이미 stop)
    } sync_wake_guard{profile_sync.get()};
    if (profile_sync)
        profile_sync->setOnQueued([&depth_q] {
            DepthResult wake;
            wake.wake_only = true;
            depth_q.push(std::move(wake));
        });

    // detection_queue: inference -> display
    common::BoundedQueue<inference::InferenceOutput> detection_queue(
        2,
        common::BoundedQueue<inference::InferenceOutput>::DropPolicy::DropOldest);

    // event_queue: orchestrator -> transmit worker
    //   loitering 이벤트는 희소(분당 수 건)라 평상시엔 거의 안 참. 크게(256)
    //   잡아 지속적 네트워크 지연 시 백프레셔가 orchestrator(depth 페이스)로
    //   역류하지 않게 한다 — 전송 분리의 목적(성능 NFR 15fps 보호).
    //   전송 워커(EventForwarder)는 서버 상태와 무관하게 이 큐를 바로 비워 보관소로 옮긴다(Redis outbox,
    //   Redis 가 없으면 메모리) → 서버 단절만으로는 이 큐가 차지 않는다. 단절 중 보관·유실 상한은 보관소 쪽이다
    //   (EVENT_STORE_MAX_PENDING, 메모리 보관은 이 큐의 capacity 와 같은 수).
    //   DropOldest 는 전송 워커 자체가 밀릴 때(수용 = 직렬화·JPEG 인코딩·Redis 쓰기)의 안전판 — .dropped() 로 계측.
    common::BoundedQueue<graph::Event> event_queue(
        256,
        common::BoundedQueue<graph::Event>::DropPolicy::DropOldest);

    // ----------------------------------------------
    // 3. YOLO worker — preprocess + inference 한 워커가 독점 소유
    // ----------------------------------------------
    // 인스턴스 분리로 pp_yolo / yolo_pipeline 의 내부 stream 도 분리.
    // depth_worker 와 다른 스레드 + 다른 stream → GPU 작업 자연 병렬화.
    //
    // 텐서 수명: pp.tensor 는 pp_yolo 내부 버퍼, 같은 워커가 다음
    // process() 부르기 전에 yolo_pipeline->run() 이 sync 까지 끝낸다.
    // 같은 워커 안의 순차 실행이라 안전. W2-F 의 "즉시 소비" 제약은
    // 이 fan-out 으로 인스턴스 분리되면서 사실상 소멸.
    int yolo_inferred = 0;
    auto t0 = std::chrono::steady_clock::now();
    common::Worker<common::FrameHandle> yolo_worker(
        "yolo", yolo_frame_queue,
        [&](common::FrameHandle fh) {
            preprocess::PreprocessorOutput pp;
            if (!pp_yolo->process(fh, pp)) {
                spdlog::warn("yolo preprocess failed for frame_id={}", fh.frame_id);
                return;
            }
            auto detections = yolo_pipeline->run(
                pp.tensor,
                pp.scale, pp.pad_x, pp.pad_y,
                pp.original_frame.cols, pp.original_frame.rows);

            inference::InferenceOutput inf_out;
            inf_out.frame = pp.original_frame; // ref-count
            inf_out.detections = std::move(detections);
            inf_out.frame_id = pp.frame_id; // yolo frame_id 기준
            inf_out.timestamp_ns = pp.timestamp_ns;
            yolo_q.push(std::move(inf_out));

            if (++yolo_inferred % 30 == 0) {
                auto now = std::chrono::steady_clock::now();
                double sec = std::chrono::duration<double>(now - t0).count();
                spdlog::info("yolo: inferred={}, fps={:.2f}, "
                             "yolo_frame_q={}, drop_yolo_frame={}, "
                             "yolo_q={}, drop_yolo_q={}",
                             yolo_inferred, yolo_inferred / sec,
                             yolo_frame_queue.size(), yolo_frame_queue.dropped(),
                             yolo_q.size(), yolo_q.dropped());
            }
        });

    // ----------------------------------------------
    // 4. Depth worker — preprocess + inference 한 워커가 독점 소유
    // ----------------------------------------------
    int depth_inferred = 0;
    common::Worker<common::FrameHandle> depth_worker(
        "depth", depth_frame_queue,
        [&](common::FrameHandle fh) {
            preprocess::PreprocessorOutput pp;
            if (!pp_depth->process(fh, pp)) {
                spdlog::warn("depth preprocess failed for frame_id={}", fh.frame_id);
                return;
            }
            DepthResult dr;
            dr.depth_map = depth_pipeline->run(pp.tensor); // 이미 clone 된 Mat
            dr.scale = pp.scale;
            dr.pad_x = pp.pad_x;
            dr.pad_y = pp.pad_y;
            dr.frame_id = pp.frame_id;
            dr.timestamp_ns = pp.timestamp_ns;
            depth_q.push(std::move(dr));

            if (++depth_inferred % 10 == 0) {
                spdlog::info("depth: inferred={}, "
                             "depth_frame_q={}, drop_depth_frame={}, depth_q={}",
                             depth_inferred,
                             depth_frame_queue.size(),
                             depth_frame_queue.dropped(),
                             depth_q.size());
            }
        });

    // ----------------------------------------------
    // 5. Orchestrator — depth 트리거 join (같은 프레임 = 같은 캡처 시각)
    // ----------------------------------------------
    // Worker<DepthResult> 라 depth_q.pop() 이 트리거(blocking). 핸들러 안에서 common::joinDepth 가 yolo_q 에서
    // 짝을 고른다 — 규칙은 common/frame_join.hpp (시험: tools/join_check):
    //   - 같은 프레임(캡처 시각이 같음)의 yolo 가 있으면 그것과 짝(exact).
    //   - yolo_q 가 비었으면 같은 프레임의 yolo 를 JOIN_WAIT_MS 까지 기다린다. Jetson 에서는 depth 결과가 같은
    //     프레임의 yolo 결과보다 먼저 와서, 기다리지 않으면 늘 한 프레임 전 yolo 와 짝이 됐다(best_diff=33ms).
    //   - 같은 프레임이 오지 않으면(yolo_q 에서 밀려남·한도 초과) 시각이 가장 가까운 yolo 로(nearest).
    //     depth 가 yolo 보다 느린 구성(노트북)은 yolo_q 에 이미 미래 프레임이 있어 기다리지 않는다.
    //   - 고른 yolo 와 depth 의 시각 차가 staleness(300 ms) 초과면 depth 를 붙이지 않고 yolo 단독으로
    //     (Selective Inference). 후보가 없으면 이 depth 는 버린다(miss).
    //
    // 1:1 보장: depth 결과 1개당 yolo 1개 소비 → 같은 depth 재사용 없음.
    int joined = 0;
    common::JoinStats join_stats;   // orchestrator 스레드 전용 (종료 후 main 이 읽음)
    common::JoinParams join_params;
    join_params.wait = std::chrono::milliseconds(cfg.join_wait_ms);
    join_params.max_staleness_ns = kMaxStalenessNs;
    struct YoloSource {
        common::BoundedQueue<inference::InferenceOutput>& q;
        std::optional<std::uint64_t> frontTs() {
            return q.front_apply([](const inference::InferenceOutput& o) { return o.timestamp_ns; });
        }
        std::optional<inference::InferenceOutput> pop() { return q.try_pop(); }
        // false = 더 기다릴 것이 없다: 종료 중(g_running 이 내려감)이거나 큐가 닫힘 → 남은 depth 가 한도까지 기다리지 않는다
        bool waitNonEmpty(std::chrono::nanoseconds d) {
            if (!g_running.load()) return false;
            q.wait_nonempty_for(d);
            return g_running.load() && !q.is_shutdown();
        }
    } yolo_src{yolo_q};
    // 입력 끊김 컷 (SRS REQ-01 예외). 메인 루프가 끊김 시각(steady)을 쓰고, orchestrator 가 다음 처리 때
    // 적용한다(graph 는 orchestrator 스레드 전용이라 메인이 직접 부를 수 없다).
    //  - 적용: stgraph.endObservation() → 열린 Loitering episode 를 Ended 로 닫고 트랙을 비움
    //  - 컷 이전 캡처 결과는 버림: 끊김 시점에 추론 중이던 프레임이 뒤늦게 도착해 지운 트랙을
    //    옛 시각으로 되살리면 안 된다(재시작 후 첫 트랙이 5 s 전 위치에서 시작하는 셈).
    std::atomic<std::uint64_t> input_cut_ns{0};
    std::uint64_t applied_cut_ns = 0;   // orchestrator 스레드 전용
    std::uint64_t dropped_pre_cut = 0;  // orchestrator 스레드 전용 (종료 후 main 이 읽음)
    common::Worker<DepthResult> orchestrator(
        "orchestrator", depth_q,
        [&](DepthResult depth) {
            apply_profile_sync();   // 프레임 사이: 받은 서버 변경을 갤러리·graph 에 (없으면 원자 플래그 확인뿐)
            if (const auto cut = input_cut_ns.load(); cut > applied_cut_ns) {
                applied_cut_ns = cut;
                // yolo_q 의 컷 이전 결과도 비운다 (아래 join 이 옛 yolo 를 집지 않게).
                // 한계: peek 과 try_pop 사이에 큐가 밀리면(가득 찬 순간의 push) 컷 이후 결과 하나를 꺼내 버릴 수 있다.
                // 입력이 끊긴 직후라 yolo 가 새 결과를 거의 내지 않는 구간이고, 잃어도 프레임 하나다.
                while (auto f = yolo_q.peek()) {
                    if (f->timestamp_ns > cut) break;
                    yolo_q.try_pop();
                    ++dropped_pre_cut;
                }
                auto ended = stgraph.endObservation();
                spdlog::info("graph: input lost -> closed {} loitering episode(s), tracks cleared",
                             ended.size());
                // 프레임이 없으니 keyframe 없음(비어도 됨), frame_width/height 도 0(모름). 클립은 수용 훅에서
                // 요청 → 링의 끊기기 직전 구간. 예외: 얼굴 대기 UnknownDetected 는 graph 가 고른 사진 프레임을 싣고
                // frame_width/height 도 그 프레임 크기다. 장면(scene)도 그 사진 프레임이다(attachEventFrames).
                for (auto& ev : ended) {
                    attachFrames(ev, cv::Mat(), 0, clip_recorder && clip_live.load(), cfg);
                    event_queue.push(std::move(ev));
                }
            }
            if (depth.wake_only) return;
            if (depth.timestamp_ns <= applied_cut_ns) { ++dropped_pre_cut; return; }

            auto jr = common::joinDepth<inference::InferenceOutput>(
                depth.timestamp_ns, yolo_src, join_params,
                [](const inference::InferenceOutput& o) { return o.timestamp_ns; }, steadyNowNs);
            if (jr.kind == common::JoinKind::Miss) {
                join_stats.add(jr);   // yolo_q 가 비어 있었다(기다렸어도 오지 않음)
                return;
            }
            std::optional<inference::InferenceOutput>& best = jr.yolo;
            if (best->timestamp_ns <= applied_cut_ns) {
                // 컷 뒤에 도착한 끊김 이전 yolo(추론 중이던 것)뿐 → 짝 없음과 같다
                join_stats.addUnused(jr);   // 기다린 시간·버린 수는 센다(짝 종류에는 넣지 않는다)
                ++dropped_pre_cut;
                return;
            }
            join_stats.add(jr);
            const std::uint64_t best_diff =
                static_cast<std::uint64_t>(jr.diff_ns < 0 ? -jr.diff_ns : jr.diff_ns);
            const int frame_delta = best->frame_id - depth.frame_id;   // 로그용(0 = 같은 프레임, 음수 = yolo 가 과거)

            if (!jr.stale) {
                best->depth_map = std::move(depth.depth_map); // join
                best->depth_scale = depth.scale;
                best->depth_pad_x = depth.pad_x;
                best->depth_pad_y = depth.pad_y;

                for (auto& det : best->detections) {
                    det.depth = spatial::sampleBoxDepth(
                        best->depth_map, det.box,
                        best->depth_scale, best->depth_pad_x, best->depth_pad_y,
                        depth_params);

                    if (det.depth > 0.0f) {
                        const float u = det.box.x + det.box.width * 0.5f;
                        const float v = det.box.y + det.box.height * 0.5f;
                        det.position = projector->backproject(u, v, det.depth);
                        det.has_position = true;
                    }
                }
            }
            // stale(가장 가까운 것도 너무 멈)이면 depth 없이 간다 — join_stats.stale 로 센다

            // 트랙 식별 + Re-ID + 시간축 이벤트 (depth 유무 무관, 2D box 기반)
            // best->frame: 원본 BGR (박스 좌표계와 같음). display 의 drawDetections 는
            // detection_queue push 이후라, Re-ID crop 은 그리기 전 원본을 본다.
            // graph 의 2D 반경·Transit 거리·경계 판정은 cfg.width/height 기준. 실제 프레임 크기가 다르면 (소스 해상도
            // 설정 불일치) 비율이 어긋나므로 처음 한 번 알린다.
            if (static bool size_checked = false; !size_checked && !best->frame.empty()) {
                size_checked = true;
                if (best->frame.cols != cfg.width || best->frame.rows != cfg.height)
                    spdlog::warn("graph: frame is {}x{} but configured {}x{} -> 2D radius/transit/border use the "
                                 "configured size", best->frame.cols, best->frame.rows, cfg.width, cfg.height);
            }
            // 가구 기준 위치의 같은 프레임 깊이 비교용 질의. depth 와 짝지어진 프레임만(stale 이면 없음 → 앞 판정 보류).
            std::optional<spatial::DepthMapQuery> depth_query;
            if (!best->depth_map.empty())
                depth_query.emplace(best->depth_map, best->depth_scale, best->depth_pad_x, best->depth_pad_y,
                                    depth_params);
            auto events = stgraph.update(best->detections, best->timestamp_ns, best->frame,
                                         depth_query ? &*depth_query : nullptr);
            // 클립 대상 이벤트에만 대표 프레임(클립 해상도로 축소, 별도 버퍼)을 싣는다. 이벤트는 희소해
            // 축소 비용(수 ms)이 depth 페이스에 영향 없고, event_queue 에 원본 해상도 프레임을 쌓지 않는다.
            const bool clip_frames = clip_recorder && clip_live.load();
            for (auto& ev : events) {
                // 판정 프레임의 원본 크기. YOLO 박스는 이 Mat 의 cols/rows 로 역변환·clamp 됐고(yolo worker
                // 의 orig_width/height), 대표 프레임도 이 Mat 을 축소한 것 → 서버 crop 비율의 분모.
                // 얼굴 대기 UnknownDetected: graph 가 고른 사진 프레임(crop·box 와 같은 프레임)을 쓴다 — 지금 프레임 아님.
                // 대표 프레임은 이벤트 시각의 프레임일 때만. 늦게 판정된 이벤트(트랙 소멸 뒤 ENDED·ExitedFrame,
                // F2 보류 ENDED)는 시각·박스가 지난 관측이라 지금 프레임은 주체가 없는 엉뚱한 그림 → 싣지 않는다
                // (endObservation 과 같음). 서버는 keyframe 이 없으면 person crop·frame 벡터를 건너뛰고,
                // 클립 자체는 [이벤트 시각 − PRE, 판정 + POST] 로 정상 잘린다.
                // 판정 시각으로 본다: Fall·STARTED·Settled 는 발생 시각이 판정보다 이르지만(lead) 이 프레임에서 판정됐다.
                // UnknownDetected 는 클립 대상이 아니어도 같은 축소본을 장면(scene_jpeg)으로 싣는다.
                attachFrames(ev, best->frame, best->timestamp_ns, clip_frames, cfg);
                // 진단: 발행한 이벤트의 타입·phase·track 한 줄(서버 표·클립 로그와 대조용). 신원은 종류만 적는다.
                spdlog::info("event: {} trk={} identity={} event time {:.2f}s before judged", eventLabel(ev), ev.track_id,
                             ev.profile_id.empty() ? "unresolved" : ev.profile_known ? "known" : "unknown",
                             (static_cast<double>(ev.judgedNs()) - static_cast<double>(ev.timestamp_ns)) / 1e9);
                event_queue.push(std::move(ev));
            }

            detection_queue.push(std::move(*best));

            if (++joined % 30 == 0) {
                // 앞쪽 키(joined…detection_q)는 tools/monitor·tools/frag_stats 가 읽는다 → 순서·이름을 바꾸지 말고 뒤에 덧붙인다.
                // dt·dframe = 이 줄의 짝 하나(yolo − depth, 음수 = yolo 가 과거 프레임), exact/older/newer·wait_* = 누계.
                spdlog::info("orchestrator: joined={}, miss={}, stale={}, "
                             "best_diff={}ms, yolo_q={}, depth_q={}, detection_q={}, "
                             "dt={}ms, dframe={}, exact={}, older={}, newer={}, waited={}, wait_timeout={}, "
                             "wait_mean={:.1f}ms, wait_max={:.1f}ms",
                             joined, join_stats.miss, join_stats.stale,
                             best_diff / 1000000ULL,
                             yolo_q.size(), depth_q.size(), detection_queue.size(),
                             jr.diff_ns / 1000000LL, frame_delta, join_stats.exact, join_stats.older,
                             join_stats.newer, join_stats.waited, join_stats.timeouts, join_stats.waitMeanMs(),
                             join_stats.wait_max_ns / 1e6);
                log_reid("orchestrator");
            }
        });

    // ----------------------------------------------
    // 5.5. Transmit worker — event_queue 를 소비해 전송
    // ----------------------------------------------
    // 이 스레드가 네트워크 지연을 흡수하므로 orchestrator 는 event_queue.push 만
    // 하고 즉시 다음 depth 로 넘어간다.
#ifdef USE_GRPC
    // EventForwarder: 수용(스탬프+직렬화+보관) 과 배출(FIFO 1건씩 전송) 을 한 스레드에서.
    // memory_capacity 를 event_queue 와 같게 → 서버 단절 시 메모리 보관 상한이 기존과 동일.
    transmit::EventForwarder::Params fp;
    fp.camera_id = camera_id;
    fp.memory_capacity = event_queue.capacity();
    if (xt.backoff_base_ms) fp.backoff_base = std::chrono::milliseconds(*xt.backoff_base_ms);
    if (xt.backoff_max_ms)  fp.backoff_max  = std::chrono::milliseconds(*xt.backoff_max_ms);
    if (xt.big_record_bytes) fp.big_record_bytes = static_cast<std::size_t>(*xt.big_record_bytes);
    if (xt.big_record_max_exhausted) fp.big_record_max_exhausted = *xt.big_record_max_exhausted;
    spdlog::info("transmit: big-record safety net: > {} bytes and RESOURCE_EXHAUSTED {} times in a row -> dead-letter "
                 "(0 bytes = off)", fp.big_record_bytes, fp.big_record_max_exhausted);
    fp.auth_gate = &auth_gate;
    // TLS 에서는 인증서 오류도 단절과 같은 UNAVAILABLE → 오래 이어지면 점검 항목을 남긴다.
    if (cfg.grpc_tls)
        fp.unavailable_hint = "if the network is up, check TLS: system clock (timedatectl), CA bundle "
                              "GRPC_TLS_CA_FILE, server certificate/name for GRPC_SERVER_ADDRESS (gRPC's own "
                              "'Handshake failed' lines in this log give the reason)";
    // outbox 가 밀리면(EVENT_SCENE_SKIP_PENDING 이상) 새 UnknownDetected 는 장면 없이 넣는다. 인코더는 전송 워커
    // 스레드에서 불리므로 저장소(단일 스레드 전제)의 pendingCount 를 여기서 읽어도 된다.
    transmit::SceneBacklogGuard::Params sgp;
    if (xt.scene_skip_pending) sgp.skip_pending = *xt.scene_skip_pending;
    transmit::SceneBacklogGuard scene_guard(sgp);
    spdlog::info("transmit: UnknownDetected is stored without scene_jpeg while the outbox holds >= {} events (0 = off)",
                 sgp.skip_pending);
    // 대기 수는 저장소 상한을 넘지 못한다 → 기준이 그보다 크면 보호가 한 번도 걸리지 않는다(설정 실수)
    if (sgp.skip_pending > 0 && store_max_pending > 0 && sgp.skip_pending > store_max_pending)
        spdlog::warn("transmit: EVENT_SCENE_SKIP_PENDING={} is above EVENT_STORE_MAX_PENDING={} -> the outbox never "
                     "reaches it, so scene_jpeg is never left out (lower it to use the protection)",
                     sgp.skip_pending, store_max_pending);
    transmit::EventForwarder transmit_worker(
        fp, event_queue, grpc_agent, event_store,
        [camera_id, event_store, &scene_memo, &scene_guard](const graph::Event& ev, const transmit::EventStamp& st) {
            scene_memo.clear();   // 앞 이벤트 것이 남아 있지 않게(훅이 불리지 않은 경우 포함)
            const auto* u = std::get_if<graph::UnknownData>(&ev.payload);
            if (!u || u->scene.empty()) return transmit::encode(ev, camera_id, st);
            if (scene_guard.shouldSkip(event_store ? event_store->pendingCount() : -1)) {
                ++g_scene_counters.backlog_skipped;
                return transmit::encode(ev, camera_id, st, nullptr, false);
            }
            std::string scene_jpeg;
            std::string rec = transmit::encode(ev, camera_id, st, &scene_jpeg);
            ++(scene_jpeg.empty() ? g_scene_counters.encode_failed : g_scene_counters.with_scene);
            scene_memo.store(u->scene, std::move(scene_jpeg));   // 직렬화가 끝난 뒤에만 기억한다
            return rec;
        });
    transmit_worker.setAcceptHook(on_event_accepted);
    // dead-letter(서버 거부 등 다시 보내지 않을 레코드)에는 장면 사진을 남기지 않는다
    transmit_worker.setDeadLetterFilter(transmit::stripSceneForDeadLetter);
#else
    // Worker<graph::Event>: event_queue.pop() 이 트리거(blocking). 핸들러는
    // transmitter->send(ev) 한 번.
    // 스탬프는 클립(event_id 로 결합)을 위해 OFF 빌드에서도 찍는다 — header-only, proto 무관.
    int transmitted = 0;
    transmit::EventStamper stamper(camera_id);
    common::Worker<graph::Event> transmit_worker(
        "transmit", event_queue,
        [&](graph::Event ev) {
            const transmit::EventStamp st = stamper.stamp(ev.timestamp_ns, ev.judgedNs());
            transmitter->send(ev);
            on_event_accepted(ev, st);

            if (++transmitted % 10 == 0) {
                spdlog::info("transmit: sent={}, event_q={}, drop_event_q={}",
                             transmitted, event_queue.size(), event_queue.dropped());
            }
        });
#endif

    // ----------------------------------------------
    // 6. display worker — 시각화는 ENABLE_VISUALIZATION 빌드에서만
    // ----------------------------------------------
    int displayed = 0;
    common::Worker<inference::InferenceOutput> display_worker(
        "display", detection_queue,
        [&](inference::InferenceOutput inf_out) {
#ifdef ENABLE_VISUALIZATION
            inference::drawDetections(inf_out.frame, inf_out.detections);
            cv::imshow("detections", inf_out.frame);

            if (!inf_out.depth_map.empty()) {
                cv::Mat depth_u8, depth_color;
                cv::normalize(inf_out.depth_map, depth_u8, 0, 255, cv::NORM_MINMAX, CV_8UC1);
                cv::applyColorMap(depth_u8, depth_color, cv::COLORMAP_INFERNO);
                cv::imshow("depth", depth_color);
            }

            cv::waitKey(1);
#endif
            if (++displayed % 30 == 0) {
                spdlog::info("display: frame_id={}, detections={}",
                             inf_out.frame_id, inf_out.detections.size());
            }
        });

    // ----------------------------------------------
    // 7. Capture
    // ----------------------------------------------
    capture::FrameGrabber grabber(cfg.pipeline_str, cfg.pipeline_str_fallback);
    grabber.set_callback([&](const common::FrameHandle& fh) {
        yolo_frame_queue.push(fh);
        depth_frame_queue.push(fh);
    });

    // 클립 분기 패킷. GStreamer streaming thread 에서 호출 → 집계 + 링/세션에 넣고 즉시 반환
    // (recorder 는 포인터 공유만, mux 는 packager 스레드). 로그는 메인 루프에서 주기적으로.
    struct ClipCounters {
        std::atomic<std::uint64_t> packets{0}, bytes{0}, keyframes{0};
        std::atomic<std::uint64_t> last_key_ns{0}, gop_sum_ns{0}, gop_n{0};
    } clip_ctr;
    grabber.set_packet_callback([&](capture::EncodedPacket&& pkt) {
        ++clip_ctr.packets;
        clip_ctr.bytes += pkt.data.size();
        if (pkt.keyframe) {
            ++clip_ctr.keyframes;
            const auto prev = clip_ctr.last_key_ns.exchange(pkt.pts_steady_ns);
            if (prev != 0 && pkt.pts_steady_ns > prev) {
                clip_ctr.gop_sum_ns += pkt.pts_steady_ns - prev;
                ++clip_ctr.gop_n;
            }
        }
        if (!clip_recorder) return;
        // 링·이벤트 세션·체류 녹화가 같은 패킷 하나를 나눠 쓴다(복사 없음). 링이 먼저: 체류 녹화가 run 을 열 때 링에서
        // 가져간 패킷이 뒤이어 onPacket 으로 다시 와도 PTS 로 걸러진다(반대 순서면 그 사이 패킷 하나가 빠질 수 있다).
        clip::PacketPtr sp = std::make_shared<const capture::EncodedPacket>(std::move(pkt));
        clip_recorder->onPacket(sp);
        if (stay_recorder) stay_recorder->onPacket(sp);
    });

    // ----------------------------------------------
    // 8. 시작
    // ----------------------------------------------
    display_worker.start();
    if (clip_uploader) clip_uploader->start();
    if (clip_packager) clip_packager->start();
    if (stay_uploader) stay_uploader->start();
    if (stay_packager) stay_packager->start();
    transmit_worker.start();
    orchestrator.start();
    yolo_worker.start();
    depth_worker.start();
    // 입력 감시 (SRS REQ-01 예외: 영상 입력이 끊기면 에러 로그 + 5 s 단위 재시작).
    //   Up       : 프레임이 오는 중. poll 이 Error/Eos/Stalled 면 → 끊김(error 로그 1회) → Down
    //   Down     : 다음 시도 시각까지 대기
    //   Starting : start() 성공, 첫 프레임 대기. 프레임이 오면 Up(복구 로그), poll 이 실패를 보면
    //              그 시도 실패(warn) → Down. PLAYING 은 비동기라 장치 오류가 start() 반환 뒤 bus 로 온다.
    // 시도 간격은 "시도 시각 + restart_sec" — 실패 원인 판정(stall)에 걸린 시간과 무관하게 5 s 단위.
    // 기동 시 첫 start 실패도 같은 경로: 부팅 직후 카메라 열거가 늦는 경우를 살린다. 설정 오류
    // (PIPELINE_STR 오타)는 같은 원인의 warn 이 5 s 마다 반복되어 드러난다.
    enum class InputState { Up, Down, Starting };
    using SteadyClock = std::chrono::steady_clock;
    const auto stall_ns = secToNs(cfg.input.stall_sec);
    const auto restart_every = std::chrono::duration_cast<SteadyClock::duration>(
        std::chrono::duration<double>(cfg.input.restart_sec));
    InputState input_state = InputState::Starting;
    SteadyClock::time_point input_lost_at = SteadyClock::now();
    SteadyClock::time_point next_attempt_at = SteadyClock::now() + restart_every;
    int attempts = 0;                       // 이번 끊김 이후 시도 횟수 (첫 기동 포함)
    std::uint64_t input_losses = 0, input_restarts = 0;
    bool first_start = true;
    const auto statusName = [](capture::FrameGrabber::InputStatus s) {
        using S = capture::FrameGrabber::InputStatus;
        return s == S::Error ? "error" : s == S::Eos ? "eos" : s == S::Stalled ? "stalled" : "ok";
    };
    // 시도 실패 로그. 기동 직후 첫 실패는 error(입력 없음의 첫 보고), 이후 재시도 실패는 warn.
    const auto logAttemptFailed = [&](const std::string& why) {
        const double wait = std::max(0.0, std::chrono::duration<double>(
                                              next_attempt_at - SteadyClock::now()).count());
        spdlog::log(first_start && attempts == 1 ? spdlog::level::err : spdlog::level::warn,
                    "input: start attempt {} failed{} -> retry in {:.1f}s", attempts, why, wait);
    };
    // 시도 1회. start() 즉시 실패면 Down 으로 두고 다음 시각을 잡는다.
    const auto attemptStart = [&] {
        ++attempts;
        next_attempt_at = SteadyClock::now() + restart_every;
        // 새 파이프라인 = 새 인코더 → 이전 패킷과 섞지 않는다 (끊김 때 닫힌 Ended 의 클립은 그 사이 요청됨)
        // 체류 녹화도 여기서 끊는다(열린 조각 = INTERRUPTED). 끊김 때 닫힌 체류의 ENDED 는 이미 수용됐거나 곧 수용된다.
        if (stay_recorder && !first_start) stay_recorder->onInputRestart();
        if (clip_recorder && !first_start) clip_recorder->onInputRestart();
        if (grabber.start()) {
            input_state = InputState::Starting;
        } else {
            input_state = InputState::Down;
            logAttemptFailed("");   // 원인은 grabber 가 error 로 남김(parse / PLAYING 실패)
        }
    };
    attemptStart();

    spdlog::info("running.. Ctrl+C to quit");
    // 클립 분기 계측: 실효 비트레이트·패킷 크기·키프레임 간격(= 클립 자르기 정밀도)과
    // 추론 프레임 / 클립 패킷의 "나이"(PTS 대비 도착 지연). frame 나이 = 이벤트 시각과
    // 클립 시각의 정렬 오차. x264 CPU 비용은 이 로그를 켠 채 top/tegrastats 로 본다.
    constexpr auto kClipLogEvery = std::chrono::seconds(5);
    auto clip_log_at = std::chrono::steady_clock::now() + kClipLogEvery;
    std::uint64_t last_bytes = 0, last_packets = 0;
    constexpr auto kClipStatsEvery = std::chrono::seconds(30);
    auto clip_stats_at = std::chrono::steady_clock::now() + kClipStatsEvery;
    while (g_running.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));

        // ---- 입력 감시 ----
        if (input_state == InputState::Down) {
            if (SteadyClock::now() >= next_attempt_at) attemptStart();
        } else {
            const auto chk = grabber.poll(stall_ns);
            using S = capture::FrameGrabber::InputStatus;
            if (chk.status == S::Eos && cfg.input_is_file && input_state == InputState::Up) {
                // 파일 끝 = 입력 완료. 재생을 반복하면 같은 장면이 새 event_id 로 중복된다.
                spdlog::info("input: end of file -> shutting down");
                break;
            }
            if (chk.status != S::Ok) {
                grabber.stop();
                if (input_state == InputState::Up) {
                    ++input_losses;
                    input_lost_at = SteadyClock::now();
                    attempts = 0;
                    next_attempt_at = input_lost_at + restart_every;
                    spdlog::error("input lost ({}): {} -> restarting pipeline every {:.0f}s",
                                  statusName(chk.status), chk.detail, cfg.input.restart_sec);
                    // 열린 episode 닫기 — grabber.stop() 뒤라 이 시각 이후 캡처는 없다.
                    // 빈 항목은 깨우기용: 밀려 버려져도 그 자리를 차지한 항목이 orchestrator 를 깨운다.
                    input_cut_ns.store(steadyNowNs());
                    DepthResult wake;
                    wake.wake_only = true;
                    depth_q.push(std::move(wake));
                } else {   // Starting: 이번 시도가 실패
                    logAttemptFailed(std::string(" (") + statusName(chk.status) + "): " + chk.detail);
                }
                input_state = InputState::Down;
            } else if (input_state == InputState::Starting && grabber.has_frame_since_start()) {
                input_state = InputState::Up;
                // 실행 중 파이프라인 기준으로 갱신(기본 실패 → fallback 이면 클립 분기 없음)
                clip_live = grabber.has_clip_branch();
                if (first_start) {
                    first_start = false;
                    if (attempts > 1)
                        spdlog::info("input: up after {} attempt(s)", attempts);
                    if (clip_recorder && !clip_live)
                        spdlog::warn("clip: no clip branch in the running pipeline -> no new clips "
                                     "(clips left in the spool are still uploaded)");
                } else {
                    ++input_restarts;
                    spdlog::info("input: restored after {} attempt(s), down {:.1f}s",
                                 attempts, std::chrono::duration<double>(
                                     SteadyClock::now() - input_lost_at).count());
                }
                attempts = 0;
            }
        }

        if (clip_recorder) {
            // 입력이 끊겨 POST 를 채울 패킷이 안 오는 세션을 있는 만큼으로 마감(stall_timeout).
            clip_recorder->tick(steadyNowNs());
            if (stay_recorder) stay_recorder->tick(steadyNowNs());   // 끝 시각의 패킷이 오지 않는 run 마감
            if (std::chrono::steady_clock::now() >= clip_stats_at) {
                clip_stats_at += kClipStatsEvery;
                log_clip("clip pipeline");
            }
        }
        if (grabber.has_clip_branch() && std::chrono::steady_clock::now() >= clip_log_at) {
            clip_log_at += kClipLogEvery;
            const auto bytes = clip_ctr.bytes.load(), packets = clip_ctr.packets.load();
            const auto gop_n = clip_ctr.gop_n.exchange(0), gop_sum = clip_ctr.gop_sum_ns.exchange(0);
            const auto age = grabber.take_age_stats();
            const double secs = std::chrono::duration<double>(kClipLogEvery).count();
            spdlog::info("clip: {:.0f} kbps, {:.1f} pkt/s, avg {:.1f} KB/pkt, gop={:.2f}s, "
                         "keyframes={}, age frame={:.1f}ms packet={:.1f}ms",
                         (bytes - last_bytes) * 8 / secs / 1000.0,
                         (packets - last_packets) / secs,
                         packets > last_packets
                             ? (bytes - last_bytes) / 1024.0 / (packets - last_packets) : 0.0,
                         gop_n ? gop_sum / 1e9 / gop_n : 0.0, clip_ctr.keyframes.load(),
                         age.frame_ms, age.packet_ms);
            last_bytes = bytes;
            last_packets = packets;
        }
    }

    // ----------------------------------------------
    // 8. 종료
    // ----------------------------------------------
    spdlog::info("shutting down");
    grabber.stop();
    yolo_worker.stop();
    depth_worker.stop();
    // 루프를 나왔다(신호든 파일 끝이든) → 이제 오는 신호는 "종료 중" 신호: 클립 유예를 건너뛰고, 그다음은 기본 동작.
    g_running.store(false);
    orchestrator.stop();
    // 동기화: 폴링을 멈추고 이미 받은 변경을 적용·저장(종료 직전에 온 삭제도 파일에 반영). 못 받은 것은 다음 실행이
    // 저장된 version 부터 다시 받는다.
    if (profile_sync) {
        profile_sync->stop();
        apply_profile_sync();
        const auto ps = profile_sync->stats();
        spdlog::info("profile sync summary: fetches={} ok={} transient={} (resource_exhausted={}) unauth={} "
                     "unimplemented={} errors={} pages={} version={}", ps.fetches, ps.ok, ps.transient,
                     ps.resource_exhausted, ps.unauth, ps.unimplemented, ps.errors, ps.pages_queued,
                     profile_sync->sinceVersion());
    }
    {
        const auto& ps = stgraph.placeStats();
        spdlog::info("graph place summary: judged={} pairs={} (on={} in_front={} behind={} screen={}) "
                     "judge time mean={:.1f}us max={:.1f}us",
                     ps.judged, ps.pairs, ps.on, ps.in_front, ps.behind, ps.screen,
                     ps.judged ? ps.total_us / static_cast<double>(ps.judged) : 0.0, ps.max_us);
    }
    if (graph_params.screen_suppress) {   // 끄면 줄도 없다(동결본과 같은 로그)
        const auto& sc = stgraph.screenStats();
        spdlog::info("graph screen summary: tracks entered={} left={} held(loitering_started={} transit_settled={}) "
                     "dropped(transit_exited={}) falls sent while on a screen={} reid samples skipped={}",
                     sc.entered, sc.left, sc.loiter_held, sc.transit_held, sc.exited_dropped, sc.fall_on_screen,
                     sc.reid_skipped);
    }
    // 측정 요약 (TRACKER_LOG_CLASS_SWITCH=1). orchestrator 가 멈춘 뒤라 graph/tracker 를 만지는 스레드가 없다.
    if (stgraph.tracker().classSwitchLogEnabled()) {
        const auto& tr = stgraph.tracker();
        const auto& cs = tr.classSwitchStats();
        auto pairs = [](const auto& m) {
            std::string s;
            for (const auto& kv : m)
                s += fmt::format("{}{}->{}:{}", s.empty() ? "" : " ", kv.first.first, kv.first.second, kv.second);
            return s.empty() ? std::string("-") : s;
        };
        spdlog::info("tracker summary: frames={} tracks={} class_switches={} [{}]",
                     cs.frames, tr.createdTracks(), cs.switches, pairs(cs.switch_by_class));
        spdlog::info("tracker summary: cross-class overlap(IoU>={}) frames={} pairs={} [{}]",
                     graph::ObjectTracker::kDupIou, cs.dup_frames, cs.dup_pairs, pairs(cs.dup_by_class));
        spdlog::info("tracker summary: class gate={} group NMS dropped={}",
                     tr.classGateEnabled() ? "on" : "off", stgraph.groupNmsDropped());
    }
    // 관측 종료: 아직 열린 Loitering episode 를 닫는다(파일 끝, Ctrl+C 공통). orchestrator 가 멈춘 뒤라
    // graph 를 만지는 스레드가 없다. transmit 은 종료 시 큐에 남은 이벤트를 전부 수용(Redis + 클립 요청)
    // 하고 멈추므로 아래 stop 전에 넣는다. 끊김 중 종료면 이미 닫혀 빈 결과.
    {
        auto ended = stgraph.endObservation();
        if (!ended.empty())
            spdlog::info("graph: shutdown -> closed {} loitering episode(s) / waiting face photo(s)", ended.size());
        for (auto& ev : ended) {
            attachFrames(ev, cv::Mat(), 0, clip_recorder && clip_live.load(), cfg);
            event_queue.push(std::move(ev));
        }
        {
            // F1·F2·A 효과 (파편화 비교용). endObservation 뒤에 낸다: 종료 때 닫힌 보류(lost, occlusion cut)까지 세어야
            // occlusion holds = carried over + expired + refused + cut 이 맞는다.
            const auto& ss = stgraph.settleStats();
            spdlog::info("graph fall summary: rejected as too fast={} per upright sample (transition < {}s)", ss.fall_too_fast,
                         graph_params.fall_transition_min_sec);
            spdlog::info("graph settle summary: episodes merged={} ended(elsewhere={} expired={} lost={}) "
                         "z-only moves ignored={} far 2D moves={} far 2D leaves={} (single far frames ignored={}) "
                         "transits rejected by 2D={} suppressed after a Fall={} "
                         "occlusion holds={} (carried over={} expired={} refused={} cut={})",
                         ss.merged, ss.ended_elsewhere, ss.ended_expired, ss.ended_lost, ss.z_only_moves,
                         ss.far_2d_moves, ss.far_2d_leaves, ss.far_2d_single, ss.transit_2d_rejected,
                         ss.transit_after_fall, ss.occlusion_held, ss.occlusion_carried, ss.occlusion_expired,
                         ss.occlusion_refused, ss.occlusion_cut);
        }
        if (face_scorer) {
            const auto& fs = stgraph.faceStats();
            spdlog::info("graph face summary: scored={} faces={} immediate={} sent(good={} wait_limit={} track_end={} "
                         "cut={} overflow={}) no_face={} score time mean={:.1f}ms max={:.1f}ms{}",
                         fs.scored, fs.faces, fs.immediate, fs.sent_good, fs.sent_timeout, fs.sent_lost, fs.sent_cut,
                         fs.sent_overflow, fs.sent_no_face, fs.scored ? fs.total_ms / static_cast<double>(fs.scored) : 0.0,
                         fs.max_ms, fs.disabled_by_error ? " (disabled by error)" : "");
        }
    }
    transmit_worker.stop();
    // 클립: transmit 이 남은 이벤트를 수용(= 클립 요청)한 뒤에 → 열린 세션 마감(truncated) → 파일로 만들어
    // 스풀에(drain) → 업로드 중단(진행 중 전송 취소, 그 클립은 스풀에 남음) → 메모리 보관분을 디스크로.
    // 다음 실행이 스풀에서 이어 보낸다.
    // 체류 녹화: 위에서 닫힌 체류의 ENDED 가 수용된 뒤 → 열린 조각을 닫는다(끝 + POST 까지 못 받았으면 INTERRUPTED).
    if (stay_recorder) stay_recorder->flush();
    if (clip_recorder) clip_recorder->flush();
    if (clip_packager) clip_packager->stop();
    if (stay_packager) stay_packager->stop();
    // 갤러리는 클립 유예 전에 저장한다 — 유예가 서비스 관리자의 강제 종료(SIGKILL)나 연타한 Ctrl+C 에 걸려도 남게
    // (프로필 동기화 적용은 위 orchestrator.stop 뒤에 끝났고, 이후 갤러리를 바꾸는 곳이 없다).
    // orchestrator.stop() 이후라 갤러리를 만지는 스레드가 없다 → 경합 없이 저장.
    if (gallery_save_enabled) {
        std::string err;
        if (identity::saveGallery(cfg.reid_gallery_file, gallery, &err)) {
            spdlog::info("gallery: saved {} profile(s) to {}", gallery.size(), cfg.reid_gallery_file);
            if (!err.empty())   // 교체는 됐지만 디렉터리 fsync 실패
                spdlog::warn("gallery: {} -> a power cut may restore the previous file", err);
        } else
            spdlog::error("gallery: save failed: {}", err);
    }
    // 유예(J3): 남은 클립을 마저 보낼 시간. 스풀이 비거나, 시간이 지나거나, 두 번째 신호, 서버 미도달이면 바로 다음으로.
    // 못 보낸 것은 stop() 이 끊고 디스크 스풀에 남긴다(다음 실행이 보냄). 상한 60 s(config) — 서비스 관리자의 강제 종료
    // 한도(systemd TimeoutStopSec 기본 90 s, docker stop 기본 10 s)보다 짧게 설정할 것(.env.example).
    // 조각 업로더는 그동안 같이 보내고 있다(자기 스레드·채널). 이벤트 클립을 기다린 뒤 유예의 남은 시간만 조각에 쓴다
    // → 종료가 유예 한도를 넘지 않는다.
    std::chrono::milliseconds grace_left{0};
    if (clip_uploader && cfg.clip_shutdown_grace_ms > 0 && !g_skip_grace.load()) {
        const std::chrono::milliseconds grace(cfg.clip_shutdown_grace_ms);
        const auto dr = clip_uploader->drain(grace, &g_skip_grace);
        grace_left = grace > dr.waited ? grace - dr.waited : std::chrono::milliseconds{0};
    }
    if (stay_uploader && grace_left.count() > 0 && !g_skip_grace.load()) stay_uploader->drain(grace_left, &g_skip_grace);
    if (clip_uploader) clip_uploader->stop();
    if (stay_uploader) stay_uploader->stop();
    if (clip_spool) {
        if (const auto n = clip_spool->persistMemory())
            spdlog::info("clip spool: {} clip(s) moved from memory to disk at shutdown", n);
    }
    if (stay_spool) {
        if (const auto n = stay_spool->persistMemory())
            spdlog::info("clip stay spool: {} segment(s) moved from memory to disk at shutdown", n);
    }
    display_worker.stop();
#ifdef USE_GRPC
    const auto transmitted = transmit_worker.stats().sent;
#endif

    spdlog::info("totals: yolo_inferred={}, depth_inferred={}, "
                 "joined={}, miss={}, stale={}, displayed={}, transmitted={}",
                 yolo_inferred, depth_inferred,
                 joined, join_stats.miss, join_stats.stale, displayed, transmitted);
    spdlog::info("totals: join exact={}, older={}, newer={} (wait limit {} ms: waited={}, wait_timeout={}, "
                 "wait_mean={:.1f}ms, wait_max={:.1f}ms), yolo results discarded by the join={}",
                 join_stats.exact, join_stats.older, join_stats.newer, cfg.join_wait_ms, join_stats.waited,
                 join_stats.timeouts, join_stats.waitMeanMs(), join_stats.wait_max_ns / 1e6, join_stats.discarded);
    spdlog::info("drops: yolo_frame={}, depth_frame={}, "
                 "yolo_q={}, depth_q={}, detection={}, event={}",
                 yolo_frame_queue.dropped(), depth_frame_queue.dropped(),
                 yolo_q.dropped(), depth_q.dropped(), detection_queue.dropped(),
                 event_queue.dropped());
    log_reid("totals");
    log_clip("totals");
    spdlog::info("totals: unknown scene_jpeg attached={}, missing: no_frame={}, frame_failed={}, encode_failed={}, "
                 "backlog_skipped={}",
                 g_scene_counters.with_scene.load(), g_scene_counters.no_frame.load(),
                 g_scene_counters.frame_failed.load(), g_scene_counters.encode_failed.load(),
                 g_scene_counters.backlog_skipped.load());
    spdlog::info("input: losses={}, restored={}, dropped_pre_cut={}{}", input_losses, input_restarts,
                 dropped_pre_cut,
                 input_state == InputState::Up ? "" : " (input was down at shutdown)");
    spdlog::info("gallery: profiles={} (dim={})", gallery.size(), gallery.dim());
    return 0;
}