#include "config/pipeline_config.hpp"
#include <cstdlib>
#include <sstream>
#include <string>
#include <spdlog/spdlog.h>

namespace edge::config {

namespace {  // file-local helpers

std::string get_env(const char* key, const std::string& fallback)
{
    const char* v = std::getenv(key);
    return (v && *v)?std::string(v):fallback;
}

int get_env_int(const char* key, int fallback)
{
    const char* v = std::getenv(key);
    if (!v || !*v) return fallback;
    try{return std::stoi(v);} catch (...){ return fallback;}
}

float get_env_float(const char* key, float fallback) {
    const char* v = std::getenv(key);
    if (!v || !*v) return fallback;
    try{return std::stof(v);} catch (...){ return fallback;}
}

    // 튜닝 키 전용 엄격 파싱 (W10-A).
    //   미설정/빈 값      → nullopt, 로그 없음 (= 기본값 의도)
    //   숫자 아님/잔여문자 → warn + nullopt ("0.1x", "abc" 거부)
    //   범위 밖/NaN        → warn + nullopt
    // 기존 get_env_float 은 실패를 조용히 삼키고 "0.1x" 를 0.1 로 받는다.
    // 기존 키의 동작을 바꾸지 않기 위해 별도 함수로 둔다.
    std::optional<float> get_env_opt_float(const char* key, float lo, float hi) {
    const char* v = std::getenv(key);
    if (!v || !*v) return std::nullopt;
    float f = 0.0f;
    try {
        std::size_t pos = 0;
        f = std::stof(v, &pos);
        if (pos != std::strlen(v)) throw std::invalid_argument("trailing chars");
    } catch (...) {
        spdlog::warn("{}='{}' is not a number -> default", key, v);
        return std::nullopt;
    }
    if (!(f >= lo && f <= hi)) {   // NaN 은 비교가 전부 false → 여기서 걸림
        spdlog::warn("{}={} out of range [{}, {}] -> default", key, f, lo, hi);
        return std::nullopt;
    }
    return f;
}

    std::optional<int> get_env_opt_int(const char* key, int lo, int hi) {
    const char* v = std::getenv(key);
    if (!v || !*v) return std::nullopt;
    int n = 0;
    try {
        std::size_t pos = 0;
        n = std::stoi(v, &pos);
        if (pos != std::strlen(v)) throw std::invalid_argument("trailing chars");
    } catch (...) {
        spdlog::warn("{}='{}' is not an integer -> default", key, v);
        return std::nullopt;
    }
    if (n < lo || n > hi) {
        spdlog::warn("{}={} out of range [{}, {}] -> default", key, n, lo, hi);
        return std::nullopt;
    }
    return n;
}

std::set<int> parse_int_csv(const std::string& s) {
    std::set<int> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        auto b = tok.find_first_not_of(" \t");
        if (b == std::string::npos) continue;
        auto e = tok.find_last_not_of(" \t");
        tok = tok.substr(b, e - b + 1);
        try { out.insert(std::stoi(tok)); } catch (...) {}
    }
    return out;
}

// source 엘리먼트만 골라주는 함수
std::string source_for(const std::string& kind) {
    if (kind == "webcam_linux") {
        return "v4l2src device=/dev/video0";
    }
    if (kind == "webcam_mac") {
        return "avfvideosrc device-index=0";
    }
    if (kind == "webcam_windows") {
        return "ksvideosrc device-index=0";
    }
    if (kind == "csi") {
        // Jetson CSI 카메라. NVMM 메모리 사용
        return "nvarguscamerasrc sensor-id=0";
    }
    if (kind == "usb_jetson") {
        return "v4l2src device=/dev/video0";
    }
    if (kind == "test") {
        // 환경변수로 패턴 선택 (기본값: ball)
        const char* pat = std::getenv("TEST_PATTERN");
        std::string pattern = (pat && *pat) ? pat : "ball";
        return "videotestsrc is-live=true pattern=" + pattern;
    }
    if (kind == "file") {
        const char* path = std::getenv("VIDEO_FILE");
        if (!path || !*path) {
            spdlog::error("VIDEO_FILE 환경변수 필요. videotestsrc로 fallback");
            return "videotestsrc is-live=true";  // fallback
        }
        return std::string("filesrc location=") + path + " ! decodebin";
    }

    spdlog::warn("unknown VIDEO_SOURCE='{}', falling back to videotestsrc", kind);
    return "videotestsrc is-live=true";
}

// caps + 변환 + appsink 공통 꼬리
std::string tail_for(const std::string& kind, int w, int h, int fps) {
    std::ostringstream oss;

    if (kind == "csi") {
        // Jetson 전용: NVMM 유지하면서 nvvidconv로 변환
        oss << " ! video/x-raw(memory:NVMM),width=" << w
            << ",height=" << h
            << ",framerate=" << fps << "/1,format=NV12"
            << " ! nvvidconv"
            << " ! video/x-raw,format=BGRx"
            << " ! videoconvert"
            << " ! video/x-raw,format=BGR";
    } else {
        // 일반 source (CPU 메모리)
        oss << " ! videoconvert"
            << " ! videoscale"
            << " ! video/x-raw,format=BGR,width=" << w
            << ",height=" << h;
    }

    // 공통 appsink 설정
    oss << " ! appsink name=sink"
        << " emit-signals=true"
        << " sync=" << (kind == "file" ? "true" : "false")
        << " max-buffers=2"
        << " drop=true";

    return oss.str();
}

}  // namespace anonymous

PipelineConfig PipelineConfig::from_env() {
    PipelineConfig cfg;
    cfg.width  = get_env_int("FRAME_WIDTH",  1280);
    cfg.height = get_env_int("FRAME_HEIGHT", 720);
    cfg.fps    = get_env_int("FRAME_FPS",    30);
    cfg.yolo_engine_path = get_env("YOLO_ENGINE_PATH", "models/yolov11n.fp16.engine");
    cfg.preprocessor_backend = get_env("PREPROCESSOR_BACKEND", "cpu");
    cfg.yolo_conf_thresh = get_env_float("YOLO_CONF_THRESH", 0.3f);
    cfg.yolo_nms_thresh = get_env_float("YOLO_NMS_THRESH", 0.3f);
    cfg.cam_hfov_deg = get_env_float("CAM_HFOV_DEG", 65.0f);
    if (const char* ev = std::getenv("EVENT_CLASSES"))
        cfg.event_classes = parse_int_csv(ev);
    spdlog::info("loiter event_classes: {} ids (empty=all)", cfg.event_classes.size());
    spdlog::info("camera HFOV: {} deg (intrinsic 근사용)", cfg.cam_hfov_deg);
    spdlog::info("YOLO thresholds: conf={}, nms={}",
             cfg.yolo_conf_thresh, cfg.yolo_nms_thresh);
    spdlog::info("preprocessor backend: {}", cfg.preprocessor_backend);

    cfg.grpc_server_address = get_env("GRPC_SERVER_ADDRESS", "");
    cfg.camera_id           = get_env("CAMERA_ID", "");
    spdlog::info("grpc: server_address={}, camera_id={}",
                 cfg.grpc_server_address.empty() ? std::string("(agent default)")
                                                 : cfg.grpc_server_address,
                 cfg.camera_id.empty() ? std::string("(agent default)")
                                       : cfg.camera_id);

    cfg.depth_engine_path = get_env("DEPTH_ENGINE_PATH",
                                    "models/depth_anything_v2_vits.fp16.engine");

    // ---- 튜닝 키 (W10-A). PIPELINE_STR early-return 보다 앞에서 파싱 ----
    // 키 = <소유자 접두사> + 필드명 대문자. 범위는 "명백한 오입력" 차단용이고,
    // 임계 간 관계(transit > loiter 등)는 SpatioTemporalGraph 생성자가 검사한다.
    auto& t = cfg.tracker_tuning;
    t.iou_thresh = get_env_opt_float("TRACKER_IOU_THRESH", 0.01f, 1.0f);
    t.max_missed = get_env_opt_int  ("TRACKER_MAX_MISSED", 0, 1000);

    auto& g = cfg.graph_tuning;
    g.loiter_radius_ratio  = get_env_opt_float("GRAPH_LOITER_RADIUS_RATIO",  0.001f, 1.0f);
    g.loiter_dwell_sec     = get_env_opt_float("GRAPH_LOITER_DWELL_SEC",     0.1f,  600.0f);
    g.settle_sec           = get_env_opt_float("GRAPH_SETTLE_SEC",           0.1f,  600.0f);
    g.loiter_leave_sec     = get_env_opt_float("GRAPH_LOITER_LEAVE_SEC",     0.0f,  60.0f);
    g.loiter_radius_rel    = get_env_opt_float("GRAPH_LOITER_RADIUS_REL",    0.001f, 10.0f);
    g.transit_dist_rel     = get_env_opt_float("GRAPH_TRANSIT_DIST_REL",     0.001f, 10.0f);
    g.transit_dist_ratio   = get_env_opt_float("GRAPH_TRANSIT_DIST_RATIO",   0.001f, 1.0f);
    g.smooth_window_sec    = get_env_opt_float("GRAPH_SMOOTH_WINDOW_SEC",    0.05f, 10.0f);
    g.smooth_min_samples   = get_env_opt_int  ("GRAPH_SMOOTH_MIN_SAMPLES",   1, 64);
    g.exit_margin_px       = get_env_opt_int  ("GRAPH_EXIT_MARGIN_PX",       0, 500);
    g.fall_aspect_standing = get_env_opt_float("GRAPH_FALL_ASPECT_STANDING", 0.1f, 10.0f);
    g.fall_aspect_fallen   = get_env_opt_float("GRAPH_FALL_ASPECT_FALLEN",   0.1f, 10.0f);
    g.fall_window_sec      = get_env_opt_float("GRAPH_FALL_WINDOW_SEC",      0.1f, 10.0f);
    g.fall_descent_min     = get_env_opt_float("GRAPH_FALL_DESCENT_MIN",     0.0f, 1.0f);
    g.fall_z_consistency   = get_env_opt_float("GRAPH_FALL_Z_CONSISTENCY",   0.0f, 10.0f);

    auto& s = cfg.sampler_tuning;
    s.inner_ratio = get_env_opt_float("DEPTH_SAMPLER_INNER_RATIO", 0.0f, 1.0f);
    s.percentile  = get_env_opt_float("DEPTH_SAMPLER_PERCENTILE",  0.0f, 1.0f);
    s.max_samples = get_env_opt_int  ("DEPTH_SAMPLER_MAX_SAMPLES", 1, 1 << 20);

    // ---- Re-ID  ----
    // REID_ENABLED 는 0/1 엄격 파싱. 잘못된 값이면 warn 후 기본값(켜짐).
    if (const auto en = get_env_opt_int("REID_ENABLED", 0, 1)) cfg.reid_enabled = (*en == 1);
    cfg.reid_engine_path = get_env("REID_ENGINE_PATH", "models/osnet_x1_0.fp16.engine");
    auto& r = cfg.reid_tuning;
    r.min_hits            = get_env_opt_int  ("REID_MIN_HITS",            1, 1000);
    r.min_box_w           = get_env_opt_int  ("REID_MIN_BOX_W",           1, 4096);
    r.min_box_h           = get_env_opt_int  ("REID_MIN_BOX_H",           1, 4096);
    if (const auto sb = get_env_opt_int("REID_SKIP_BORDER", 0, 1)) r.skip_border = (*sb == 1);
    r.samples             = get_env_opt_int  ("REID_SAMPLES",             1, 32);
    r.sample_interval_sec = get_env_opt_float("REID_SAMPLE_INTERVAL_SEC", 0.0f, 60.0f);
    // 0 = 정책상 끔과 같음(graph 가 warn). 상한 16: 한 프레임에 그 이상은 사이클 붕괴.
    r.max_per_frame       = get_env_opt_int  ("REID_MAX_PER_FRAME",       0, 16);
    r.match_thresh        = get_env_opt_float("REID_MATCH_THRESH",        0.0f, 1.0f);
    r.match_top_k         = get_env_opt_int  ("REID_MATCH_TOP_K",         1, 50);
    r.gallery_max_unknown = get_env_opt_int  ("REID_GALLERY_MAX_UNKNOWN", 1, 100000);
    r.prototype_window    = get_env_opt_int  ("REID_PROTOTYPE_WINDOW",    1, 1000);
    cfg.reid_gallery_file = get_env("REID_GALLERY_FILE", "");
    spdlog::info("reid: enabled={}, engine={}, gallery_file={}", cfg.reid_enabled,
                 cfg.reid_engine_path,
                 cfg.reid_gallery_file.empty() ? std::string("(none)") : cfg.reid_gallery_file);

    // ---- 전송 / 이벤트 버퍼 ----
    // 범위는 명백한 오입력 차단용. backoff base ≤ max 는 EventForwarder 가 보정한다.
    auto& x = cfg.transmit_tuning;
    x.rpc_timeout_ms        = get_env_opt_int("GRPC_RPC_TIMEOUT_MS",         100, 60000);
    x.backoff_base_ms       = get_env_opt_int("TRANSMIT_BACKOFF_BASE_MS",     10, 60000);
    x.backoff_max_ms        = get_env_opt_int("TRANSMIT_BACKOFF_MAX_MS",     100, 600000);
    if (const auto en = get_env_opt_int("EVENT_STORE_ENABLED", 0, 1))
        cfg.event_store_enabled = (*en == 1);
    cfg.redis_host          = get_env("REDIS_HOST", "");
    x.redis_port            = get_env_opt_int("REDIS_PORT",                    1, 65535);
    x.store_max_pending     = get_env_opt_int("EVENT_STORE_MAX_PENDING",       1, 10000000);
    x.store_max_dead_letter = get_env_opt_int("EVENT_STORE_MAX_DEAD_LETTER",   1, 1000000);
    spdlog::info("event store: enabled={}, redis_host={}, redis_port={}", cfg.event_store_enabled,
                 cfg.redis_host.empty() ? std::string("(store default)") : cfg.redis_host,
                 x.redis_port ? std::to_string(*x.redis_port) : std::string("(store default)"));

    // 1순위: 통째로 덮어쓰기
    std::string full = get_env("PIPELINE_STR", "");
    if (!full.empty()) {
        cfg.pipeline_str = full;
        spdlog::info("using PIPELINE_STR override");
        return cfg;
    }

    // 2순위: VIDEO_SOURCE로 조립
    std::string kind = get_env("VIDEO_SOURCE", "test");
    cfg.pipeline_str = source_for(kind) + tail_for(kind, cfg.width, cfg.height, cfg.fps);

    spdlog::info("pipeline: {}", cfg.pipeline_str);
    return cfg;
}

} // namespace edge::config