// gRPC 전송 probe: 실제 엣지 설정(.env + 환경변수)과 실제 sender(GrpcClientAgent / GrpcClipSender)로
// SendMetadata·StreamVideoClip 을 보내 결과 분류(Ok/Transient/Unauthorized/Permanent…)와 소요시간을 출력한다.
// 카메라·모델·GStreamer 불필요. USE_GRPC 빌드 전용.
//
// 쓰임:
//   - TLS/인증 목 서버(tools/grpc_auth_mock) 시나리오 시험: 틀린 비밀번호, 본문 camera_id 불일치(--body-camera),
//     신뢰하지 않는 CA·이름 불일치·만료 인증서에서 실제로 어떤 상태 코드·메시지가 오는지
//   - Jetson 지연 측정: 같은 서버에 GRPC_TLS=1 / 0 으로 --count 100 을 돌려 첫 RPC(연결 + handshake)와
//     이후 RPC 의 p50/p95 를 비교 (T_meta 의 RPC 구간)
//
// 실행: (빌드 폴더에서 — ../.env 를 읽는다)
//   ./grpc_auth_probe [--count N] [--no-clip] [--clip-kb K] [--body-camera ID]
// 종료 코드: 모든 RPC 가 Ok 면 0, 아니면 1, 설정 거부/사용법 오류 2

#include "common/dotenv.hpp"
#include "config/pipeline_config.hpp"
#include "transmit/grpc_client_agent.hpp"
#include "transmit/grpc_clip_sender.hpp"
#include "transmit/transmit_security.hpp"

#include "edge_event.pb.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace edge;

namespace probe {

    const char* name(transmit::SendOutcome o) {
        switch (o) {
        case transmit::SendOutcome::Ok: return "Ok";
        case transmit::SendOutcome::Transient: return "Transient";
        case transmit::SendOutcome::Permanent: return "Permanent";
        case transmit::SendOutcome::Unauthorized: return "Unauthorized";
        default: return "?";
        }
    }
    const char* name(clip::ClipOutcome o) {
        switch (o) {
        case clip::ClipOutcome::Ok: return "Ok";
        case clip::ClipOutcome::Transient: return "Transient";
        case clip::ClipOutcome::Unsupported: return "Unsupported";
        case clip::ClipOutcome::Permanent: return "Permanent";
        case clip::ClipOutcome::Unauthorized: return "Unauthorized";
        default: return "?";
        }
    }

    double ms(std::chrono::steady_clock::duration d) {
        return std::chrono::duration<double, std::milli>(d).count();
    }

    void printLatency(const char* what, std::vector<double> v) {
        if (v.empty()) return;
        const double first = v.front();
        std::vector<double> rest(v.begin() + 1, v.end());
        std::sort(rest.begin(), rest.end());
        auto pct = [&](double p) { return rest[static_cast<std::size_t>(p * (rest.size() - 1) + 0.5)]; };
        if (rest.empty())
            std::printf("  %s latency: first=%.2f ms (connection setup included)\n", what, first);
        else
            std::printf("  %s latency: first=%.2f ms (connection setup included) | next %zu: p50=%.2f p95=%.2f "
                        "max=%.2f ms\n",
                        what, first, rest.size(), pct(0.5), pct(0.95), rest.back());
    }

    // 실제 엣지 설정(.env + 환경변수)과 실제 sender 로 RPC 를 보내 결과 분류와 소요시간을 본다.
    // 목 서버 시나리오 시험과 Jetson TLS/평문 지연 비교에 쓴다. 카메라·모델 불필요.
    int run(int argc, char** argv) {
        int count = 1;
        bool send_clip = true;
        std::string body_camera;
        std::size_t clip_bytes = 256 * 1024;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--count" && i + 1 < argc) count = std::max(1, std::atoi(argv[++i]));
            else if (a == "--no-clip") send_clip = false;
            else if (a == "--body-camera" && i + 1 < argc) body_camera = argv[++i];
            else if (a == "--clip-kb" && i + 1 < argc) clip_bytes = static_cast<std::size_t>(std::atoi(argv[++i])) * 1024;
            else {
                std::printf("usage: grpc_auth_probe [--count N] [--no-clip] [--clip-kb K] "
                            "[--body-camera ID]\n");
                return 2;
            }
        }
        common::load_dotenv();
        spdlog::set_level(spdlog::level::warn);
        const auto cfg = config::PipelineConfig::from_env();
        transmit::SecurityInput in;
        in.tls = cfg.grpc_tls;
        in.ca_file = cfg.grpc_tls_ca_file;
        in.server_name_override = cfg.grpc_tls_server_name;
        in.secret_file = cfg.device_secret_file;
        in.camera_id = cfg.camera_id;
        const auto sec = transmit::prepareTransmitSecurity(in);
        for (const auto& w : sec.warnings) std::printf("warning: %s\n", w.c_str());
        if (!sec.ok) {
            std::printf("security setup refused: %s\n", sec.error.c_str());
            return 2;
        }
        const std::string camera = cfg.camera_id.empty() ? "cam-01" : cfg.camera_id;
        const std::string body = body_camera.empty() ? camera : body_camera;
        std::printf("probe: server=%s, %s, body camera_id=%s, count=%d\n",
                    cfg.grpc_server_address.empty() ? "(default)" : cfg.grpc_server_address.c_str(),
                    sec.summary.c_str(), body.c_str(), count);

        transmit::GrpcClientAgent::Params gp;
        if (!cfg.grpc_server_address.empty()) gp.server_address = cfg.grpc_server_address;
        if (cfg.transmit_tuning.rpc_timeout_ms) gp.rpc_timeout = std::chrono::milliseconds(*cfg.transmit_tuning.rpc_timeout_ms);
        gp.security = sec.channel;
        gp.credential = sec.credential;
        transmit::GrpcClientAgent agent(gp);

        transmit::GrpcClipSender::Params cp;
        cp.server_address = gp.server_address;
        cp.security = sec.channel;
        cp.credential = sec.credential;
        transmit::GrpcClipSender clips(cp);

        const auto start_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                  std::chrono::system_clock::now().time_since_epoch()).count();
        std::vector<double> meta_ms, clip_ms;
        int failures = 0;
        for (int i = 0; i < count; ++i) {
            edge::event::v1::EventDTO dto;
            const std::string id = body + "-probe-" + std::to_string(start_ms) + "-" + std::to_string(i);
            dto.set_event_id(id);
            dto.set_camera_id(body);
            dto.set_wall_time_unix_ms(start_ms + i);
            std::string rec;
            dto.SerializeToString(&rec);
            auto t0 = std::chrono::steady_clock::now();
            const auto r = agent.sendOnce(rec);
            const double m = ms(std::chrono::steady_clock::now() - t0);
            if (r.outcome == transmit::SendOutcome::Ok) meta_ms.push_back(m);
            else ++failures;
            if (count <= 5 || r.outcome != transmit::SendOutcome::Ok)
                std::printf("  SendMetadata    #%d %-12s %8.2f ms %s\n", i, name(r.outcome), m, r.detail.c_str());

            if (!send_clip) continue;
            clip::ClipMeta meta;
            meta.event_id = id;
            meta.camera_id = body;
            meta.start_wall_ms = start_ms + i - 1000;
            meta.end_wall_ms = start_ms + i + 1000;
            meta.event_wall_ms = start_ms + i;
            meta.content_type = "video/mp4";
            meta.width = 640;
            meta.height = 360;
            meta.fps = 15;
            const std::string payload(clip_bytes, static_cast<char>(0x5a));
            t0 = std::chrono::steady_clock::now();
            const auto cr = clips.sendOnce(clips.encodeMeta(meta), payload);
            const double cm = ms(std::chrono::steady_clock::now() - t0);
            if (cr.outcome == clip::ClipOutcome::Ok) clip_ms.push_back(cm);
            else ++failures;
            if (count <= 5 || cr.outcome != clip::ClipOutcome::Ok)
                std::printf("  StreamVideoClip #%d %-12s %8.2f ms %s\n", i, name(cr.outcome), cm, cr.detail.c_str());
        }
        printLatency("SendMetadata", meta_ms);
        printLatency("StreamVideoClip", clip_ms);
        std::printf("probe: %d failure(s)\n", failures);
        return failures == 0 ? 0 : 1;
    }

}

int main(int argc, char** argv) { return probe::run(argc, argv); }
