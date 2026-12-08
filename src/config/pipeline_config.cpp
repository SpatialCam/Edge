#include "config/pipeline_config.hpp"
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <sstream>
#include <string>
#include <spdlog/spdlog.h>

namespace edge::config {

namespace {  // file-local helpers

bool (*g_element_probe)(const char*) = nullptr;   // PipelineConfig::set_element_probe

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

// CLIP_EVENT_TYPES: 쉼표 구분 이름, 대소문자 무시. 모르는 이름은 warn 후 무시.
std::set<std::string> parse_event_type_csv(const char* key, const std::string& s) {
    static const std::set<std::string> kKnown{"fall", "loitering", "transit", "unknown"};
    std::set<std::string> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        const auto b = tok.find_first_not_of(" \t");
        if (b == std::string::npos) continue;
        const auto e = tok.find_last_not_of(" \t");
        std::string name = tok.substr(b, e - b + 1);
        for (auto& ch : name) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if (kKnown.count(name)) out.insert(name);
        else spdlog::warn("{}: unknown event type '{}' ignored (fall, loitering, transit, unknown)", key, name);
    }
    return out;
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

// 소스 출력이 NVMM 인가: tee 를 NVMM 에 두고 두 분기가 각자 nvvidconv(VIC)로 변환한다.
bool on_nvmm(const std::string& kind) {
    return kind == "csi" || kind == "usb_mjpeg";
}

// v4l2 소스 장치. UVC 카메라는 노드를 2개 만들기도 한다(캡처 + 메타데이터) → 캡처 노드를 지정.
std::string v4l2_device() {
    return get_env("VIDEO_DEVICE", "/dev/video0");
}

// source 엘리먼트만 골라주는 함수
std::string source_for(const std::string& kind, int w, int h, int fps) {
    if (kind == "webcam_linux") {
        return "v4l2src device=" + v4l2_device();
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
        return "v4l2src device=" + v4l2_device();
    }
    if (kind == "usb_mjpeg") {
        // Jetson + MJPEG 전용 UVC 카메라. 카메라 모드는 압축 caps 로 고른다(해상도·fps 를 카메라가
        // 지원해야 함 — 아니면 not-negotiated → 입력 재시작 warn 반복). 디코드는 HW(nvv4l2decoder),
        // 출력은 NVMM. 실측(Orin Nano, 720p30): CPU 디코드(jpegdec) 대비 CPU 절반, nvjpegdec 는 디코드 실패.
        // jpegparse: 디코더가 프레임 경계·caps 를 확실히 받도록.
        // identity name=mjpeg_guard: FrameGrabber 가 여기 sink 패드에 probe 를 걸어 SOF 없음/크기≠caps
        // 프레임을 버린다. 카메라가 시작 1~2장을 이전 모드(1080p)나 깨진 JPEG 로 보내면 디코더가 잘못된
        // 표면 크기로 고정돼 NVMM 이 샌다 [실측-Jetson A7C II]. jpegparse 앞이어야 한다 — 뒤면
        // jpegparse 가 1080p SOF 를 보고 caps 를 바꿔 내보낸다(재협상). caps 고정(안 B)은 1080p 1장에
        // not-negotiated → 재시작 루프라 기각, jpegdec(안 C)는 CPU 2배라 기각.
        std::ostringstream oss;
        oss << "v4l2src device=" << v4l2_device()
            << " ! image/jpeg,width=" << w << ",height=" << h << ",framerate=" << fps << "/1"
            << " ! identity name=mjpeg_guard silent=true"
            << " ! jpegparse ! nvv4l2decoder mjpeg=1";
        return oss.str();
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
        // Jetson: decodebin 이 HW 디코더(nvv4l2decoder)를 골라 NVMM 으로 내보내는데, 바로 videoconvert 가 붙으면
        // not-negotiated → 입력 재시작만 반복(프레임 0) [실측-Jetson]. nvvidconv 가 있으면 시스템 메모리 BGRx 로
        // 내린 뒤 공통(CPU) 꼬리로 — HW 디코더 경로는 Jetson 실측 통과(dog1, H.264). SW 디코더가 골라지는 코덱에서도
        // nvvidconv 가 시스템 메모리 입력을 받아 동작할 것으로 보지만 [미실측]: 협상이 실패하면
        // VIDEO_FILE_CONVERT=none 으로 끄거나 PIPELINE_STR 을 쓴다. VIDEO_FILE_CONVERT=auto(기본)|nvvidconv|none.
        std::string conv = get_env("VIDEO_FILE_CONVERT", "auto");
        for (auto& ch : conv) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if (conv != "auto" && conv != "nvvidconv" && conv != "none")
            spdlog::warn("VIDEO_FILE_CONVERT='{}' unknown (auto|nvvidconv|none) -> auto", conv);
        const bool nv = conv == "nvvidconv" ||
                        (conv != "none" && g_element_probe != nullptr && g_element_probe("nvvidconv"));
        spdlog::info("file input: decodebin{}", nv ? " ! nvvidconv (NVMM -> system memory)" : " (CPU path)");
        return std::string("filesrc location=") + path + " ! decodebin" +
               (nv ? " ! nvvidconv ! video/x-raw,format=BGRx,width=" + std::to_string(w) + ",height=" +
                         std::to_string(h)
                   : "");
    }

    spdlog::warn("unknown VIDEO_SOURCE='{}', falling back to videotestsrc", kind);
    return "videotestsrc is-live=true";
}

// csi 만: tee 앞에 두는 NVMM caps. 두 분기가 같은 NVMM 버퍼를 받아 각자 nvvidconv(VIC)로
// 변환한다 → 클립 축소도 CPU 가 아니라 VIC 에서. 그 외 소스는 빈 문자열.
// usb_mjpeg 는 NVMM 이지만 head 없음: 크기·fps 는 이미 image/jpeg caps 가 정했고, 디코더 출력은
// 카메라의 JPEG 서브샘플링을 따른다(실측 Y42B = 4:2:2) → 여기서 NV12 로 고정하면 협상 실패.
std::string head_for(const std::string& kind, int w, int h, int fps) {
    if (kind != "csi") return "";
    std::ostringstream oss;
    oss << " ! video/x-raw(memory:NVMM),width=" << w
        << ",height=" << h
        << ",framerate=" << fps << "/1,format=NV12";
    return oss.str();
}

// 추론 분기: 변환 + appsink "sink" (클립 유무와 무관하게 기존과 같은 문자열)
std::string infer_branch_for(const std::string& kind, int w, int h) {
    std::ostringstream oss;

    if (on_nvmm(kind)) {
        // Jetson 전용: NVMM 유지하면서 nvvidconv로 변환
        oss << " ! nvvidconv"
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

// 클립 분기: fps 제한 + 축소 + I420 → x264 → Annex-B AU → appsink "clipsink".
std::string clip_branch_for(const std::string& kind, const PipelineConfig::ClipEncode& c) {
    std::ostringstream oss;
    // 인코더 앞 raw 단계에서 버린다(leaky). 인코딩 뒤 패킷을 버리면 다음 키프레임까지
    // 디코딩이 깨지지만, 인코더 입력 프레임이 빠지면 GOP 는 온전하다(프레임 간격만 벌어짐).
    oss << " t. ! queue max-size-buffers=4 max-size-bytes=0 max-size-time=0 leaky=downstream";
    if (on_nvmm(kind)) {
        // VIC 로 축소·변환 후 system memory 로 (x264 는 NVMM 을 못 읽음 — pitch-linear CPU 메모리 필요)
        oss << " ! nvvidconv"
            << " ! video/x-raw,format=I420,width=" << c.width << ",height=" << c.height
            << " ! videorate drop-only=true max-rate=" << c.fps;
    } else {
        // fps 를 먼저 줄여 뒤 단계(축소/변환)가 버릴 프레임까지 처리하지 않게
        oss << " ! videorate drop-only=true max-rate=" << c.fps
            << " ! videoscale ! videoconvert"
            << " ! video/x-raw,format=I420,width=" << c.width << ",height=" << c.height;
    }
    // zerolatency: lookahead/B-frame 끔 → 프레임 단위 지연. key-int-max=fps → GOP ≈ 1 s.
    // config-interval=-1: SPS/PPS 를 매 IDR 앞에 → 어느 키프레임에서 잘라도 단독 디코딩 가능.
    oss << " ! x264enc tune=zerolatency speed-preset=ultrafast bframes=0"
        << " key-int-max=" << c.fps
        << " bitrate=" << c.bitrate_kbps
        << " threads=" << c.threads
        << " byte-stream=true"
        << " ! h264parse config-interval=-1"
        << " ! video/x-h264,stream-format=byte-stream,alignment=au"
        // drop=false: 링 콜백이 늦으면 여기서 막혀 위의 leaky queue 가 raw 를 버린다(패킷 유실 없음)
        << " ! appsink name=clipsink emit-signals=true sync=false max-buffers=60 drop=false";
    return oss.str();
}

// caps + 변환 + appsink 공통 꼬리. clip == nullptr 이면 기존(클립 분기 없음)과 같은 문자열.
std::string tail_for(const std::string& kind, int w, int h, int fps,
                     const PipelineConfig::ClipEncode* clip) {
    const std::string head = head_for(kind, w, h, fps);
    if (!clip) return head + infer_branch_for(kind, w, h);
    // tee 앞 framerate 고정: 소스 fps 가 유동적이면(videotestsrc, v4l2 웹캠) 클립 분기 videorate 가
    // caps 협상에 참여해 소스 자체를 클립 fps(15)로 고정시킨다 → 추론까지 15 fps 로 떨어짐(실측).
    // csi 는 head 에 이미 고정, usb_mjpeg 는 image/jpeg caps 에 고정(게다가 NVMM 이라 system-memory
    // caps 를 끼우면 협상 실패), file 은 파일이 정함(강제하면 25 fps 파일 등에서 협상 실패).
    const std::string pin = (on_nvmm(kind) || kind == "file")
        ? std::string() : " ! video/x-raw,framerate=" + std::to_string(fps) + "/1";
    // 추론 분기 queue 는 non-leaky: 파일 소스(sync=true)는 appsink 가 블로킹해 재생 속도를
    // 맞추는데, leaky 면 디코딩이 실시간보다 빨라져 클립 분기에 과속 프레임이 들어간다.
    return head + pin + " ! tee name=t"
                + " t. ! queue max-size-buffers=2 max-size-bytes=0 max-size-time=0"
                + infer_branch_for(kind, w, h)
                + clip_branch_for(kind, *clip);
}

}  // namespace anonymous

PipelineConfig PipelineConfig::from_env() {
    PipelineConfig cfg;
    cfg.width  = get_env_int("FRAME_WIDTH",  1280);
    cfg.height = get_env_int("FRAME_HEIGHT", 720);
    // 0 이하는 caps(width=…,height=…)에 그대로 들어가 파이프라인이 열리지 않는다 → 둘 다 기본값으로(한쪽만 바꾸면 비율이 깨진다).
    if (cfg.width <= 0 || cfg.height <= 0) {
        spdlog::warn("FRAME_WIDTH={} FRAME_HEIGHT={} must be positive -> default 1280x720", cfg.width, cfg.height);
        cfg.width = 1280;
        cfg.height = 720;
    }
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
    // GRPC_TLS 는 0/1 엄격 파싱. 잘못된 값이면 warn 후 기본값(켜짐) — 오타로 평문이 되지 않게.
    if (const auto tls = get_env_opt_int("GRPC_TLS", 0, 1)) cfg.grpc_tls = (*tls == 1);
    cfg.grpc_tls_ca_file     = get_env("GRPC_TLS_CA_FILE", cfg.grpc_tls_ca_file);
    cfg.grpc_tls_server_name = get_env("GRPC_TLS_SERVER_NAME", "");
    cfg.device_secret_file   = get_env("DEVICE_SECRET_FILE", "");

    cfg.depth_engine_path = get_env("DEPTH_ENGINE_PATH",
                                    "models/depth_anything_v2_vits.fp16.engine");

    // ---- 튜닝 키 (W10-A). PIPELINE_STR early-return 보다 앞에서 파싱 ----
    // 키 = <소유자 접두사> + 필드명 대문자. 범위는 "명백한 오입력" 차단용이고,
    // 임계 간 관계(transit > loiter 등)는 SpatioTemporalGraph 생성자가 검사한다.
    auto& t = cfg.tracker_tuning;
    t.iou_thresh = get_env_opt_float("TRACKER_IOU_THRESH", 0.01f, 1.0f);
    t.max_missed_sec = get_env_opt_float("TRACKER_MAX_MISSED_SEC", 0.1f, 60.0f);
    // 예전 프레임 수 키: 처리율마다 다른 시간이 되어 시간 기준으로 바뀜. 남아 있는 .env 를 위해 알리고 무시한다.
    if (const char* mm = std::getenv("TRACKER_MAX_MISSED"); mm && *mm)
        spdlog::warn("TRACKER_MAX_MISSED={} is ignored: track timeout is now in seconds (TRACKER_MAX_MISSED_SEC)", mm);
    if (const auto lc = get_env_opt_int("TRACKER_LOG_CLASS_SWITCH", 0, 1)) t.log_class_switch = (*lc == 1);
    t.log_class_switch_max = get_env_opt_int("TRACKER_LOG_CLASS_SWITCH_MAX", 0, 1000000);
    if (const auto lb = get_env_opt_int("TRACKER_LOG_BOXES", 0, 1)) t.log_boxes = (*lb == 1);
    t.log_boxes_max = get_env_opt_int("TRACKER_LOG_BOXES_MAX", 0, 10000000);
    if (const char* cg = std::getenv("TRACKER_CLASS_GROUPS")) {
        std::vector<std::set<int>> groups;
        std::stringstream gs(cg);
        std::string part;
        while (std::getline(gs, part, '|')) {
            auto ids = parse_int_csv(part);
            if (!ids.empty()) groups.push_back(std::move(ids));
        }
        spdlog::info("tracker class gate: {} group(s) from TRACKER_CLASS_GROUPS{}", groups.size(),
                     groups.empty() ? " -> gate OFF (class-blind matching)" : "");
        t.class_groups = std::move(groups);
    }

    auto& g = cfg.graph_tuning;
    g.loiter_radius_ratio  = get_env_opt_float("GRAPH_LOITER_RADIUS_RATIO",  0.001f, 1.0f);
    g.loiter_dwell_sec     = get_env_opt_float("GRAPH_LOITER_DWELL_SEC",     0.1f,  600.0f);
    g.settle_sec           = get_env_opt_float("GRAPH_SETTLE_SEC",           0.1f,  600.0f);
    g.loiter_leave_sec     = get_env_opt_float("GRAPH_LOITER_LEAVE_SEC",     0.0f,  60.0f);
    g.loiter_merge_sec     = get_env_opt_float("GRAPH_LOITER_MERGE_SEC",     0.0f,  60.0f);
    // 가림으로 끊긴 Loitering episode 이어받기: 소멸한 트랙의 마지막 박스가 다른 사람 박스에 이 비율 이상 덮였으면 ENDED 를
    // 보류(GRAPH_LOITER_MERGE_SEC)하고 새 트랙의 정착을 기다린다. 0 = 끔. 범위 밖은 warn 후 기본값(0.3).
    g.occlusion_cover_min  = get_env_opt_float("GRAPH_OCCLUSION_COVER_MIN",  0.0f,  1.0f);
    if (const auto m2 = get_env_opt_int("GRAPH_MOVE_REQUIRE_2D", 0, 1)) g.move_require_2d = (*m2 == 1);
    g.move_2d_far_k        = get_env_opt_float("GRAPH_MOVE_2D_FAR_K",        0.0f,  10.0f);
    // 0 = 끔, 아니면 1 이상. 0 과 1 사이면 "먼 이동" 기준이 2D 반경보다 작아져 F1(2D 반경 안 = 이동 아님)과 어긋난다 → 1 로.
    if (g.move_2d_far_k && *g.move_2d_far_k > 0.0f && *g.move_2d_far_k < 1.0f) {
        spdlog::warn("GRAPH_MOVE_2D_FAR_K={} is between 0 and 1 (0 = off, otherwise >= 1) -> 1", *g.move_2d_far_k);
        g.move_2d_far_k = 1.0f;
    }
    g.radius_box_k         = get_env_opt_float("GRAPH_RADIUS_BOX_K",         0.0f,  1.0f);
    g.radius_max_ratio     = get_env_opt_float("GRAPH_RADIUS_MAX_RATIO",     0.001f, 1.0f);
    if (const char* sc = std::getenv("GRAPH_RADIUS_BOX_SCOPE"); sc && *sc) {
        const std::string s(sc);
        if (s == "all") g.radius_box_f1_only = false;
        else if (s == "f1") g.radius_box_f1_only = true;
        else spdlog::warn("GRAPH_RADIUS_BOX_SCOPE='{}' is not all|f1 -> ignored (default all)", s);
    }
    if (const auto pe = get_env_opt_int("PLACE_ENABLED", 0, 1)) g.place_enabled = (*pe == 1);
    if (const char* pc = std::getenv("PLACE_CLASSES"); pc && *pc) g.place_classes = parse_int_csv(pc);
    g.place_tau_front      = get_env_opt_float("PLACE_TAU_FRONT",            0.01f, 10.0f);
    g.place_tau_behind     = get_env_opt_float("PLACE_TAU_BEHIND",           0.01f, 100.0f);
    g.place_min_conf       = get_env_opt_float("PLACE_MIN_CONF",             0.0f,  1.0f);
    g.place_persist_sec    = get_env_opt_float("PLACE_PERSIST_SEC",          0.0f,  60.0f);
    g.place_front_floor_zr_max = get_env_opt_float("PLACE_FRONT_FLOOR_ZR_MAX", 0.01f, 10.0f);
    g.place_seat_gap_min       = get_env_opt_float("PLACE_SEAT_GAP_MIN",       -1.0f, 0.0f);
    g.place_seat_zr_min        = get_env_opt_float("PLACE_SEAT_ZR_MIN",        0.01f, 10.0f);
    g.place_unseen_release_sec = get_env_opt_float("PLACE_UNSEEN_RELEASE_SEC", 1.0f,  3600.0f);
    g.place_on_max_bottom_frac = get_env_opt_float("PLACE_ON_MAX_BOTTOM_FRAC", 0.0f,  1.0f);
    g.place_seat_top_frac      = get_env_opt_float("PLACE_SEAT_TOP_FRAC",      0.0f,  1.0f);
    g.loiter_radius_rel    = get_env_opt_float("GRAPH_LOITER_RADIUS_REL",    0.001f, 10.0f);
    g.transit_dist_rel     = get_env_opt_float("GRAPH_TRANSIT_DIST_REL",     0.001f, 10.0f);
    g.transit_dist_ratio   = get_env_opt_float("GRAPH_TRANSIT_DIST_RATIO",   0.001f, 1.0f);
    g.smooth_window_sec    = get_env_opt_float("GRAPH_SMOOTH_WINDOW_SEC",    0.05f, 10.0f);
    g.smooth_min_samples   = get_env_opt_int  ("GRAPH_SMOOTH_MIN_SAMPLES",   1, 64);
    g.exit_margin_px       = get_env_opt_int  ("GRAPH_EXIT_MARGIN_PX",       0, 500);
    // ExitedFrame 으로 치는 변: lr(기본) = 좌·우만, all = 네 변(예전 동작). 모르는 값은 warn 후 기본값.
    if (const char* ee = std::getenv("GRAPH_EXIT_EDGES"); ee && *ee) {
        std::string s(ee);   // 대소문자 무시 (LR, All)
        std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (s == "lr") g.exit_edges_lr = true;
        else if (s == "all") g.exit_edges_lr = false;
        else spdlog::warn("GRAPH_EXIT_EDGES='{}' is not lr|all -> ignored (default lr)", ee);
    }
    g.fall_aspect_standing = get_env_opt_float("GRAPH_FALL_ASPECT_STANDING", 0.1f, 10.0f);
    g.fall_aspect_fallen   = get_env_opt_float("GRAPH_FALL_ASPECT_FALLEN",   0.1f, 10.0f);
    g.fall_window_sec      = get_env_opt_float("GRAPH_FALL_WINDOW_SEC",      0.1f, 10.0f);
    // 직립 → 넘어짐 전이가 이 시간보다 빠르면 박스 흔들림으로 보고 Fall 을 내지 않는다. 0 = 끔. 범위 밖은 warn 후 기본값(0.15).
    // window 이상이면 Fall 이 나갈 수 없다 — 두 값을 다 아는 main.cpp 가 시작 때 경고한다.
    g.fall_transition_min_sec = get_env_opt_float("GRAPH_FALL_TRANSITION_MIN_SEC", 0.0f, 10.0f);
    g.lead_loiter_sec      = get_env_opt_float("EVENT_LEAD_LOITER_SEC",      0.0f, 3.0f);
    g.lead_fall_sec        = get_env_opt_float("EVENT_LEAD_FALL_SEC",        0.0f, 3.0f);
    // Transit 시각 = 출발(출발 구간의 마지막 반경 내 관측) − DEPART lead, 판정 − BACK_MAX 보다 이르지 않게.
    // 범위 밖은 warn 후 기본값(0.5 s / 6 s).
    g.lead_transit_depart_sec = get_env_opt_float("EVENT_LEAD_TRANSIT_DEPART_SEC", 0.0f, 3.0f);
    g.transit_back_max_sec    = get_env_opt_float("EVENT_TRANSIT_BACK_MAX_SEC",    0.0f, 30.0f);
    // 예전 키: "판정(도착 + settle·마지막 관측)에서 몇 초 앞"이라는 뜻이었다. 기준이 출발로 바뀌어 값을 옮길 수 없다
    // (1.5·2.0 을 출발 lead 로 쓰면 마커가 출발보다 1.5–2 s 앞으로 간다) → 알리고 무시한다(TRACKER_MAX_MISSED 와 같은 처리).
    if (const char* old = std::getenv("EVENT_LEAD_TRANSIT_SEC"); old && *old)
        spdlog::warn("EVENT_LEAD_TRANSIT_SEC={} is ignored: Transit is now stamped at its departure "
                     "(EVENT_LEAD_TRANSIT_DEPART_SEC, default 0.5 s before the last in-radius observation; "
                     "EVENT_TRANSIT_BACK_MAX_SEC caps judged - time, default 5 s). Remove the old key.", old);
    g.fall_descent_min     = get_env_opt_float("GRAPH_FALL_DESCENT_MIN",     0.0f, 1.0f);
    g.fall_z_consistency   = get_env_opt_float("GRAPH_FALL_Z_CONSISTENCY",   0.0f, 10.0f);
    // Fall 뒤 이 시간 안(그리고 일어서기 전)에는 그 트랙의 Transit 을 내지 않는다. 0 = 끔. 범위 밖은 warn 후 기본값.
    g.fall_transit_suppress_sec = get_env_opt_float("GRAPH_FALL_TRANSIT_SUPPRESS_SEC", 0.0f, 60.0f);
    g.scene_max_objects    = get_env_opt_int  ("GRAPH_SCENE_MAX_OBJECTS",    0, 256);
    g.scene_min_hits       = get_env_opt_int  ("GRAPH_SCENE_MIN_HITS",       1, 1000);
    // 잠깐 보인 트랙 제외(동반·Loitering/Transit 주체): 관측 누적 시간 ≥ 값 또는 정체성 해석. 0 = 끔. 범위 밖은 warn 후 기본값.
    g.min_seen_sec         = get_env_opt_float("GRAPH_MIN_SEEN_SEC",         0.0f, 60.0f);
    // 화면 속 주체(tv 박스 안의 사람·동물)의 이벤트 억제. 없으면 켬(기본), 0 = 끔(동결본과 같은 동작). 범위 밖은 warn 후 기본값.
    if (const auto sp = get_env_opt_int("GRAPH_SCREEN_SUPPRESS", 0, 1)) g.screen_suppress = (*sp == 1);
    g.screen_enter_sec     = get_env_opt_float("GRAPH_SCREEN_ENTER_SEC",     0.0f, 10.0f);
    g.screen_release_sec   = get_env_opt_float("GRAPH_SCREEN_RELEASE_SEC",   0.0f, 60.0f);
    // 억제 판정의 넓이 상한(tv 넓이 대비). 0 = 없음(기본 — 클로즈업도 억제), 0.5 = place 의 screen 과 같음. place 결과와 무관.
    g.screen_area_ratio    = get_env_opt_float("GRAPH_SCREEN_AREA_RATIO",    0.0f, 1.0f);
    if (const char* gn = std::getenv("GRAPH_GROUP_NMS_CLASSES")) g.group_nms_classes = parse_int_csv(gn);
    g.group_nms_iou        = get_env_opt_float("GRAPH_GROUP_NMS_IOU",        0.05f, 1.0f);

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
    r.min_track_sec       = get_env_opt_float("REID_MIN_TRACK_SEC",       0.0f, 60.0f);   // 0 = 끔
    r.min_box_w           = get_env_opt_int  ("REID_MIN_BOX_W",           1, 4096);
    r.min_box_h           = get_env_opt_int  ("REID_MIN_BOX_H",           1, 4096);
    if (const auto sb = get_env_opt_int("REID_SKIP_BORDER", 0, 1)) r.skip_border = (*sb == 1);
    r.samples             = get_env_opt_int  ("REID_SAMPLES",             1, 32);
    r.sample_interval_sec = get_env_opt_float("REID_SAMPLE_INTERVAL_SEC", 0.0f, 60.0f);
    // 0 = 정책상 끔과 같음(graph 가 warn). 상한 16: 한 프레임에 그 이상은 사이클 붕괴.
    r.max_per_frame       = get_env_opt_int  ("REID_MAX_PER_FRAME",       0, 16);
    r.match_thresh        = get_env_opt_float("REID_MATCH_THRESH",        0.0f, 1.0f);
    r.match_top_k         = get_env_opt_int  ("REID_MATCH_TOP_K",         1, 50);
    r.observe_margin      = get_env_opt_float("REID_OBSERVE_MARGIN",      0.0f, 1.0f);
    r.overlap_ioa         = get_env_opt_float("REID_OVERLAP_IOA",         0.0f, 1.0f);   // 0 = 끔
    // 유효 범위는 [0, 1): 게이트는 IoA > 값 인데 IoA 는 1 을 넘지 못해 1.0 은 절대 막지 않는다 → 켠 줄 알게 두지 않고 무시
    if (r.overlap_ioa && *r.overlap_ioa >= 1.0f) {
        spdlog::warn("REID_OVERLAP_IOA={} can never gate (IoA > 1 is impossible), valid range is [0, 1) -> default",
                     *r.overlap_ioa);
        r.overlap_ioa.reset();
    }
    r.overlap_covisible_sec = get_env_opt_float("REID_OVERLAP_COVISIBLE_SEC", 0.0f, 60.0f);
    r.gallery_max_unknown = get_env_opt_int  ("REID_GALLERY_MAX_UNKNOWN", 1, 100000);
    r.prototype_window    = get_env_opt_int  ("REID_PROTOTYPE_WINDOW",    1, 1000);
    cfg.reid_gallery_file = get_env("REID_GALLERY_FILE", "");
    cfg.face_model    = get_env("FACE_MODEL", "");
    cfg.face_good     = get_env_opt_float("FACE_GOOD_SCORE", 0.0f, 1.0f);
    cfg.face_wait_sec = get_env_opt_float("FACE_WAIT_SEC", 0.0f, 120.0f);
    cfg.face_every_n  = get_env_opt_int  ("FACE_EVERY_N", 1, 30);
    if (const auto ps = get_env_opt_int("PROFILE_SYNC_ENABLED", 0, 1)) cfg.profile_sync_enabled = (*ps == 1);
    cfg.profile_sync_sec = get_env_opt_int("PROFILE_SYNC_SEC", 2, 3600);
    spdlog::info("reid: enabled={}, engine={}, gallery_file={}", cfg.reid_enabled,
                 cfg.reid_engine_path,
                 cfg.reid_gallery_file.empty() ? std::string("(none)") : cfg.reid_gallery_file);
    // 예전 unknown-N 번호 파일 설정: Unknown id 가 64비트 무작위로 바뀌어 쓰지 않는다. 남아 있는 .env 를
    // 위해 값이 있으면 한 번 알리고 무시한다(기존 .seq 파일은 읽지도 지우지도 않음).
    // 옛 .seq 는 예전 엣지로 롤백할 수 있는 동안 남겨 둔다: 옛 바이너리가 크래시하면 .seq 가 갤러리의
    // next_unknown 보다 앞서 있고, 롤백 시 그 값이 번호 재사용을 막는다. 운영 데이터가 없으면 지워도 된다.
    for (const char* key : {"REID_UNKNOWN_SEQ_FILE", "REID_UNKNOWN_SEQ_LEASE"}) {
        const char* v = std::getenv(key);
        if (v && *v)
            spdlog::warn("{}={} is ignored: unknown ids are random 64-bit now (an existing .seq file is neither "
                         "read nor deleted; keep it while a rollback to an older edge is possible)", key, v);
    }

    // ---- 전송 / 이벤트 버퍼 ----
    // 범위는 명백한 오입력 차단용. backoff base ≤ max 는 EventForwarder 가 보정한다.
    auto& x = cfg.transmit_tuning;
    x.rpc_timeout_ms        = get_env_opt_int("GRPC_RPC_TIMEOUT_MS",         100, 60000);
    x.backoff_base_ms       = get_env_opt_int("TRANSMIT_BACKOFF_BASE_MS",     10, 60000);
    x.backoff_max_ms        = get_env_opt_int("TRANSMIT_BACKOFF_MAX_MS",     100, 600000);
    // 0 = 끔. 상한 1 GiB 는 오입력 차단용(레코드는 보통 수 KB–수백 KB).
    x.big_record_bytes         = get_env_opt_int("EVENT_BIG_RECORD_BYTES",         0, 1 << 30);
    x.big_record_max_exhausted = get_env_opt_int("EVENT_BIG_RECORD_MAX_EXHAUSTED", 1, 1000);
    x.scene_skip_pending       = get_env_opt_int("EVENT_SCENE_SKIP_PENDING",       0, 10000000);
    x.auth_retry_base_ms    = get_env_opt_int("TRANSMIT_AUTH_RETRY_BASE_MS", 1000, 3600000);
    x.auth_retry_max_ms     = get_env_opt_int("TRANSMIT_AUTH_RETRY_MAX_MS",  1000, 86400000);
    if (const auto en = get_env_opt_int("EVENT_STORE_ENABLED", 0, 1))
        cfg.event_store_enabled = (*en == 1);
    cfg.redis_host          = get_env("REDIS_HOST", "");
    x.redis_port            = get_env_opt_int("REDIS_PORT",                    1, 65535);
    x.store_max_pending     = get_env_opt_int("EVENT_STORE_MAX_PENDING",       1, 10000000);
    x.store_max_dead_letter = get_env_opt_int("EVENT_STORE_MAX_DEAD_LETTER",   1, 1000000);
    spdlog::info("event store: enabled={}, redis_host={}, redis_port={}", cfg.event_store_enabled,
                 cfg.redis_host.empty() ? std::string("(store default)") : cfg.redis_host,
                 x.redis_port ? std::to_string(*x.redis_port) : std::string("(store default)"));

    // ---- 이벤트 클립 인코딩 ----
    // 범위는 명백한 오입력 차단용. 폭/높이는 I420(4:2:0) 이라 짝수로 내림.
    auto& c = cfg.clip;
    if (const auto en = get_env_opt_int("CLIP_ENABLED", 0, 1)) c.enabled = (*en == 1);
    c.width        = get_env_opt_int("CLIP_WIDTH",           16, 3840).value_or(c.width) & ~1;
    c.height       = get_env_opt_int("CLIP_HEIGHT",          16, 2160).value_or(c.height) & ~1;
    c.fps          = get_env_opt_int("CLIP_FPS",              1, 60).value_or(c.fps);
    c.bitrate_kbps = get_env_opt_int("CLIP_BITRATE_KBPS",    50, 50000).value_or(c.bitrate_kbps);
    c.threads      = get_env_opt_int("CLIP_ENCODER_THREADS",  0, 16).value_or(c.threads);
    spdlog::info("clip encode: enabled={}, {}x{}@{}, {} kbps, x264 threads={}", c.enabled,
                 c.width, c.height, c.fps, c.bitrate_kbps,
                 c.threads == 0 ? std::string("auto") : std::to_string(c.threads));

    // ---- 이벤트 클립 수집/업로드 ----
    auto& ct = cfg.clip_tuning;
    ct.pre_sec           = get_env_opt_float("CLIP_PRE_SEC",            0.0f, 30.0f);
    ct.post_sec          = get_env_opt_float("CLIP_POST_SEC",           0.0f, 30.0f);
    ct.pre_loiter_sec    = get_env_opt_float("CLIP_PRE_LOITER_SEC",     0.0f, 30.0f);
    // 종류별 POST. 범위는 CLIP_POST_SEC 와 같다(0–30 s, 명백한 오입력 차단용 — 밖이면 warn 후 기본값).
    // 클립은 5 s 예산의 대상이 아니다(그 예산은 메타데이터 전송에만) — 클립 길이는 PRE + 발생~판정 + POST 로 정해지고,
    // 링 window 는 main 이 가장 긴 PRE·POST 로 잡는다(clip_window.hpp).
    ct.post_fall_sec     = get_env_opt_float("CLIP_POST_FALL_SEC",      0.0f, 30.0f);
    ct.post_loiter_started_sec = get_env_opt_float("CLIP_POST_LOITER_STARTED_SEC", 0.0f, 30.0f);
    if (const auto mg = get_env_opt_int("CLIP_MERGE", 0, 1)) ct.merge = (*mg == 1);
    ct.merge_tol_ms      = get_env_opt_int  ("CLIP_MERGE_TOL_MS",       0, 3000);
    // 한 클립(세션)에 든 이벤트들의 판정 시각 폭 상한. 연쇄 병합(가장 가까운 요청과 tol 안)이 끝없이 이어지지 않게.
    // 범위 밖은 warn 후 기본값(5 s). TOL 보다 작으면 main 이 warn(이 값이 사실상 허용 차).
    ct.merge_max_span_sec = get_env_opt_float("CLIP_MERGE_MAX_SPAN_SEC", 0.0f, 60.0f);
    ct.spool_max_gb      = get_env_opt_float("CLIP_SPOOL_MAX_GB",       0.01f, 10000.0f);
    ct.spool_min_free_gb = get_env_opt_float("CLIP_SPOOL_MIN_FREE_GB",  0.0f, 10000.0f);
    ct.dead_max          = get_env_opt_int  ("CLIP_DEAD_MAX",           0, 1000000);
    ct.rpc_timeout_ms    = get_env_opt_int  ("CLIP_RPC_TIMEOUT_MS",     500, 600000);
    ct.stall_timeout_ms  = get_env_opt_int  ("CLIP_STALL_TIMEOUT_MS",   0, 600000);
    ct.finish_timeout_ms = get_env_opt_int  ("CLIP_FINISH_TIMEOUT_MS",  0, 600000);
    cfg.clip_spool_dir   = get_env("CLIP_SPOOL_DIR", cfg.clip_spool_dir);
    cfg.clip_shutdown_grace_ms =
        get_env_opt_int("CLIP_SHUTDOWN_GRACE_MS", 0, 60000).value_or(cfg.clip_shutdown_grace_ms);
    if (const char* ty = std::getenv("CLIP_EVENT_TYPES"))
        cfg.clip_event_types = parse_event_type_csv("CLIP_EVENT_TYPES", ty);
    {
        std::string types;
        for (const auto& t : cfg.clip_event_types) types += (types.empty() ? "" : ",") + t;
        spdlog::info("clip upload: spool={}, event_types={}", cfg.clip_spool_dir,
                     types.empty() ? std::string("(none)") : types);
    }

    // ---- 체류 전체 영상: 카메라 연속 녹화 조각 ----
    // 범위 밖·모르는 형식은 warn 후 기본값. 조각 길이 하한 2 s = GOP(1 s) 두 개(그보다 짧으면 조각마다 GOP 하나라
    // 요청 수만 는다), 상한 60 s(조각은 다 잘린 뒤에야 올라간다 → 전송 지연 ≈ 조각 길이. 분 단위 조각은
    // 서버에 그만큼 늦게 보이고, 조각 하나가 커져 재시도·dead-letter 한 번에 잃는 구간도 길어진다). 체류 상한은 조각 길이보다 길어야 뜻이 있다(아래에서 맞춘다).
    auto& cs = cfg.clip_stay;
    if (const auto en = get_env_opt_int("CLIP_STAY_ENABLED", 0, 1)) cs.enabled = (*en == 1);
    cs.segment_sec  = get_env_opt_float("CLIP_STAY_SEGMENT_SEC",  2.0f, 60.0f).value_or(cs.segment_sec);
    cs.max_sec      = get_env_opt_float("CLIP_STAY_MAX_SEC",      10.0f, 86400.0f).value_or(cs.max_sec);
    cs.spool_max_gb = get_env_opt_float("CLIP_STAY_SPOOL_MAX_GB", 0.01f, 10000.0f).value_or(cs.spool_max_gb);
    // 앞을 막는 조각 dead-letter 기준(서버가 닿는 동안의 연속 Transient 횟수, 0 = 끔). 근거는 pipeline_config.hpp.
    cs.stuck_max_transient = get_env_opt_int("CLIP_STAY_STUCK_MAX_TRANSIENT", 0, 10000).value_or(cs.stuck_max_transient);
    if (const char* f = std::getenv("CLIP_STAY_FORMAT"); f && *f) {
        std::string name = f;
        for (auto& ch : name) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if (name == "ts" || name == "fmp4")
            cs.format = name;
        else
            spdlog::warn("CLIP_STAY_FORMAT='{}' is not ts or fmp4 -> using {}", f, cs.format);
    }
    if (cs.max_sec < cs.segment_sec) {
        spdlog::warn("CLIP_STAY_MAX_SEC ({:.0f}s) is below CLIP_STAY_SEGMENT_SEC ({:.0f}s) -> using the segment length",
                     cs.max_sec, cs.segment_sec);
        cs.max_sec = cs.segment_sec;
    }
    spdlog::info("clip stay: enabled={}, format={}, segment={:.0f}s, per-stay max={:.0f}s, spool={}/stay max={:.2f} GB, "
                 "stuck segment dead-letter={}",
                 cs.enabled, cs.format, cs.segment_sec, cs.max_sec, cfg.clip_spool_dir, cs.spool_max_gb,
                 cs.stuck_max_transient > 0
                     ? fmt::format("after {} transient failures of one segment while other requests reach the server",
                                   cs.stuck_max_transient)
                     : std::string("off"));
    // 조각 하나의 어림 크기 = 클립 bitrate × 조각 길이. 스풀 상한이 그보다 작으면 조각 하나도 못 담는다.
    // 가장 큰 조각으로 잰다: 자를 키프레임이 없으면 조각은 3 × 조각 길이에서 Interrupted 로 닫힌다(StayRecorder).
    // 단위는 실제 상한과 같다: main 이 쓰는 스풀 상한과 같은 값(ClipStay::spool_max_bytes — GiB, 2^30)으로 비교한다.
    // 녹화가 꺼져 있거나 클립 분기가 꺼져 있으면(CLIP_ENABLED=0 — 바로 아래에서 따로 경고) 조각 스풀을 쓰지 않으므로
    // 경고하지 않는다.
    constexpr double kStayGiB = 1024.0 * 1024.0 * 1024.0;
    if (const double seg_bytes = static_cast<double>(c.bitrate_kbps) * 1000.0 / 8.0 * 3.0 * cs.segment_sec;
        cs.enabled && c.enabled && static_cast<double>(cs.spool_max_bytes()) < seg_bytes)
        spdlog::warn("CLIP_STAY_SPOOL_MAX_GB ({:.3f} GiB) is smaller than the largest segment (about {:.3f} GiB = {} kbps x "
                     "3 x {:.0f}s: a segment with no keyframe to cut at is closed at 3x its length) -> "
                     "the recording spool may not hold a single segment",
                     cs.spool_max_gb, seg_bytes / kStayGiB, c.bitrate_kbps, cs.segment_sec);
    if (cs.enabled && !c.enabled)
        spdlog::warn("CLIP_STAY_ENABLED=1 but CLIP_ENABLED=0 -> no recording segments (the clip branch is off)");
    if (cs.enabled && c.enabled && !cfg.clip_event_types.count("loitering"))
        spdlog::warn("CLIP_STAY_ENABLED=1 but CLIP_EVENT_TYPES has no loitering -> no recording segments");

    // ---- 입력 끊김 감지 / 재시작 ----
    // 하한: stall 0.5 s 미만은 소스 지터(웹캠 노출 변경 등)로 오탐, restart 1 s 미만은 장치 재열기 전 재시도.
    auto& iw = cfg.input;
    iw.stall_sec   = get_env_opt_float("INPUT_STALL_SEC",   0.5f, 600.0f).value_or(iw.stall_sec);
    iw.restart_sec = get_env_opt_float("INPUT_RESTART_SEC", 1.0f, 600.0f).value_or(iw.restart_sec);
    spdlog::info("input watch: stall={:.1f}s, restart every {:.1f}s", iw.stall_sec, iw.restart_sec);

    // ---- depth–YOLO join 대기 한도 ----
    // 범위 0–200. 범위 밖·숫자가 아닌 값은 warn 후 기본값 50 을 쓴다(잘라 맞추지 않는다) → 아래 기동 로그로 확인할 것.
    // 기다리는 동안 orchestrator 는 depth_q(2 칸)를 비우지 못한다: 30 fps 에서 약 2 프레임(66 ms)만 서 있어도 넘친다.
    // 기다림이 실제로 그만큼 길어지는 것은 YOLO 가 늦을 때뿐이지만, 100 이상은 timeout 한 번마다 depth 결과를 버린다.
    cfg.join_wait_ms = get_env_opt_int("JOIN_WAIT_MS", 0, 200).value_or(cfg.join_wait_ms);
    spdlog::info("join: wait up to {} ms for the YOLO result of the same frame{}", cfg.join_wait_ms,
                 cfg.join_wait_ms == 0 ? " (0 = nearest frame at once)" : "");

    // 1순위: 통째로 덮어쓰기. 클립을 쓰려면 문자열에 appsink name=clipsink 분기를 직접 넣어야 한다
    // (.env.example 의 Jetson 예시). 재시도용 fallback 은 만들 수 없음(사용자 문자열).
    std::string full = get_env("PIPELINE_STR", "");
    if (!full.empty()) {
        cfg.pipeline_str = full;
        spdlog::info("using PIPELINE_STR override (clip branch: {})",
                     full.find("name=clipsink") != std::string::npos ? "present" : "absent");
        return cfg;
    }

    // 2순위: VIDEO_SOURCE로 조립
    std::string kind = get_env("VIDEO_SOURCE", "test");
    cfg.input_is_file = (kind == "file");
    const std::string src = source_for(kind, cfg.width, cfg.height, cfg.fps);
    const std::string no_clip = src + tail_for(kind, cfg.width, cfg.height, cfg.fps, nullptr);
    if (c.enabled) {
        cfg.pipeline_str = src + tail_for(kind, cfg.width, cfg.height, cfg.fps, &c);
        cfg.pipeline_str_fallback = no_clip;
    } else {
        cfg.pipeline_str = no_clip;
    }

    spdlog::info("pipeline: {}", cfg.pipeline_str);
    return cfg;
}

void PipelineConfig::set_element_probe(bool (*probe)(const char* factory)) {
    g_element_probe = probe;
}

} // namespace edge::config