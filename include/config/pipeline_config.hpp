#pragma once
#include <optional>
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
    // Depth Anything V2 TRT 엔진. GPU 아키텍처 종속 — MX450 엔진은 Jetson 에서 재빌드.
    std::string depth_engine_path;
    float yolo_conf_thresh = 0.3f;
    float yolo_nms_thresh = 0.3f;
    float cam_hfov_deg = 65.0f;
    std::set<int> event_classes{0, 15, 16};

    // gRPC 전송 (USE_GRPC 빌드에서만 소비). 빈 문자열 = GrpcClientAgent::Params
    // 기본값 사용 → 기본값의 단일 출처는 agent 쪽에 남긴다.
    std::string grpc_server_address;
    std::string camera_id;

    // ---- 이벤트/트래킹 튜닝 (W10-A) ----
    // nullopt = .env 미지정 → 소유자 Params 의 기본값 사용.
    // 기본값의 단일 출처는 graph/spatial 헤더에 남긴다(grpc 와 같은 원칙).
    // config 는 primitive 만 들고, graph/spatial 헤더를 include 하지 않는다.
    struct TrackerTuning {
        std::optional<float> iou_thresh;
        std::optional<int>   max_missed;
    };
    struct GraphTuning {
        std::optional<float> loiter_radius_ratio;
        std::optional<float> loiter_dwell_sec;
        std::optional<float> settle_sec;
        std::optional<float> loiter_radius_rel;
        std::optional<float> transit_dist_rel;
        std::optional<float> transit_dist_ratio;
        std::optional<float> smooth_window_sec;
        std::optional<int>   smooth_min_samples;
        std::optional<int>   exit_margin_px;
        std::optional<float> fall_aspect_standing;
        std::optional<float> fall_aspect_fallen;
        std::optional<float> fall_window_sec;
        std::optional<float> fall_descent_min;
        std::optional<float> fall_z_consistency;
    };
    struct DepthSamplerTuning {
        std::optional<float> inner_ratio;
        std::optional<float> percentile;
        std::optional<int>   max_samples;
    };
    TrackerTuning      tracker_tuning;
    GraphTuning        graph_tuning;
    DepthSamplerTuning sampler_tuning;

    static PipelineConfig from_env();
};

} // namespace edge::config