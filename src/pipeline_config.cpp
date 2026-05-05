#include "../include/pipeline_config.hpp"
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>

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
            std::cerr << "[error] VIDEO_FILE 환경변수가 필요합니다\n";
            return "videotestsrc is-live=true";  // fallback
        }
        return std::string("filesrc location=") + path + " ! decodebin";
    }

    std::cerr << "[warn] unknown VIDEO_SOURCE='" << kind
              << "', falling back to videotestsrc\n";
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
        << " sync=false"
        << " max-buffers=2"
        << " drop=true";

    return oss.str();
}

PipelineConfig PipelineConfig::from_env() {
    PipelineConfig cfg;
    cfg.width  = get_env_int("FRAME_WIDTH",  1280);
    cfg.height = get_env_int("FRAME_HEIGHT", 720);
    cfg.fps    = get_env_int("FRAME_FPS",    30);

    // 1순위: 통째로 덮어쓰기
    std::string full = get_env("PIPELINE_STR", "");
    if (!full.empty()) {
        cfg.pipeline_str = full;
        std::cout << "[pipeline] using PIPELINE_STR override\n";
        return cfg;
    }

    // 2순위: VIDEO_SOURCE로 조립
    std::string kind = get_env("VIDEO_SOURCE", "test");
    cfg.pipeline_str = source_for(kind) + tail_for(kind, cfg.width, cfg.height, cfg.fps);

    std::cout << "[pipeline] " << cfg.pipeline_str << "\n";
    return cfg;
}