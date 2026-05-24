#pragma once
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

    static PipelineConfig from_env();
};

} // namespace edge::config