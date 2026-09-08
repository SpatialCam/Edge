#pragma once
#include <set>
#include <string>

namespace edge::config {

struct PipelineConfig
{
    std::string pipeline_str;
    int width;
    int height;
    int fps;
    std::string preprocessor_backend;   // "cpu" | "cuda" | "vic"
    std::string yolo_engine_path;
    float yolo_conf_thresh = 0.3f;
    float yolo_nms_thresh = 0.3f;
    float cam_hfov_deg = 65.0f;
    std::set<int> event_classes{0, 15, 16};


    static PipelineConfig from_env();
};

} // namespace edge::config