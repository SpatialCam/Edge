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