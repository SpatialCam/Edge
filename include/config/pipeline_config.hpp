#pragma once
#include <string>

namespace edge::config {

struct PipelineConfig
{
    std::string pipeline_str;
    int width;
    int height;
    int fps;

    static PipelineConfig from_env();
};

} // namespace edge::config