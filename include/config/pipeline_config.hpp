#pragma once
#include <string>

struct PipelineConfig
{
    std::string pipeline_str;
    int width;
    int height;
    int fps;

    static PipelineConfig from_env();
};