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

    // gRPC 전송 (USE_GRPC 빌드에서만 소비). 빈 문자열 = GrpcClientAgent::Params
    // 기본값 사용 → 기본값의 단일 출처는 agent 쪽에 남긴다.
    std::string grpc_server_address;
    std::string camera_id;

    static PipelineConfig from_env();
};

} // namespace edge::config