// gRPC 전송 probe: 실제 엣지 설정(.env + 환경변수)과 실제 sender(GrpcClientAgent / GrpcClipSender)로
// SendMetadata(·StreamVideoClip)을 보내 결과 분류(Ok/Transient/Unauthorized/Permanent…), 엣지 워커가 그 결과를 어떻게
// 처리하는지(보관/dead-letter), 소요시간을 출력한다. 카메라·모델·GStreamer 불필요. USE_GRPC 빌드 전용.
//
// 쓰임:
//   - TLS/인증 목 서버(tools/grpc_auth_mock) 시나리오 시험: 틀린 비밀번호, 본문 camera_id 불일치(--body-camera),
//     신뢰하지 않는 CA·이름 불일치·만료 인증서, 서버/프록시 상태 코드 주입에서 실제로 어떤 상태·처리가 나오는지
//   - Jetson 지연 측정: 같은 서버에 GRPC_TLS=1 / 0 으로 --count 100 을 돌려 첫 RPC(연결 + handshake)와
//     이후 RPC 의 p50/p95 를 비교 (T_meta 의 RPC 구간)
//
// 안전장치: 시험 레코드를 실서버에 넣지 않도록 loopback 이 아닌 주소는 --allow-remote 없이는 거부한다.
// 클립(기본 256 KB 더미)은 --clip 을 줄 때만 보낸다.
//
// 실행: (빌드 폴더에서 — ../.env 를 읽는다)
//   ./grpc_auth_probe [--count N] [--clip] [--clip-kb K] [--body-camera ID] [--allow-remote] [--raw-ca FILE]
//   --raw-ca FILE: 진단 전용. CA 검사를 건너뛰고 FILE 내용을 그대로 gRPC 루트 인증서로 넘긴다(깨진 CA 에서
//                  gRPC 자체가 내는 상태 확인용 — 엣지 본체는 이런 CA 로 시작하지 않는다).
// 종료 코드: 모든 RPC 가 Ok 면 0, 아니면 1, 설정 거부/사용법 오류 2

#include "common/dotenv.hpp"
#include "config/pipeline_config.hpp"
#include "transmit/grpc_client_agent.hpp"
#include "transmit/grpc_clip_sender.hpp"
#include "transmit/transmit_security.hpp"

#include "edge_event.pb.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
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
    // 엣지 워커(EventForwarder / ClipUploader)가 이 결과를 받았을 때 하는 일
    const char* handling(transmit::SendOutcome o) {
        switch (o) {
        case transmit::SendOutcome::Ok: return "[sent]";
        case transmit::SendOutcome::Transient: return "[kept: retry 0.2->10 s]";
        case transmit::SendOutcome::Unauthorized: return "[kept: auth hold 30 s->10 min]";
        case transmit::SendOutcome::Permanent: return "[DEAD-LETTER (memory: dropped)]";
        default: return "[?]";
        }
    }
    const char* handling(clip::ClipOutcome o) {
        switch (o) {
        case clip::ClipOutcome::Ok: return "[sent]";
        case clip::ClipOutcome::Transient: return "[kept: retry 0.2->10 s]";
        case clip::ClipOutcome::Unauthorized: return "[kept: auth hold 30 s->10 min]";
        case clip::ClipOutcome::Unsupported: return "[kept: retry 60 s]";
        case clip::ClipOutcome::Permanent: return "[DEAD-LETTER]";
        default: return "[?]";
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

    // 양의 정수 인자 (범위 밖·잔여 문자·음수 거부)
    bool parsePositive(const char* s, long max, long& out) {
        errno = 0;
        char* end = nullptr;
        const long v = std::strtol(s, &end, 10);
        if (errno != 0 || end == s || *end != '\0' || v < 1 || v > max) return false;
        out = v;
        return true;
    }

    int usage() {
        std::printf("usage: grpc_auth_probe [--count N(1-100000)] [--clip] [--clip-kb K(1-65536)] [--body-camera ID]\n"
                    "                       [--allow-remote] [--raw-ca FILE]\n");
        return 2;
    }

    // 실제 엣지 설정(.env + 환경변수)과 실제 sender 로 RPC 를 보내 결과 분류와 소요시간을 본다.
    int run(int argc, char** argv) {
        long count = 1, clip_kb = 256;
        bool send_clip = false, allow_remote = false;
        std::string body_camera, raw_ca;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--count" && i + 1 < argc) {
                if (!parsePositive(argv[++i], 100000, count)) return usage();
            } else if (a == "--clip-kb" && i + 1 < argc) {
                if (!parsePositive(argv[++i], 65536, clip_kb)) return usage();
            } else if (a == "--clip") {
                send_clip = true;
            } else if (a == "--allow-remote") {
                allow_remote = true;
            } else if (a == "--body-camera" && i + 1 < argc) {
                body_camera = argv[++i];
            } else if (a == "--raw-ca" && i + 1 < argc) {
                raw_ca = argv[++i];
            } else {
                return usage();
            }
        }
        common::load_dotenv();
        spdlog::set_level(spdlog::level::warn);
        const auto cfg = config::PipelineConfig::from_env();

        if (!transmit::isLoopbackAddress(cfg.grpc_server_address)) {
            if (!allow_remote) {
                std::printf("refused: GRPC_SERVER_ADDRESS=%s is not loopback -> probe records would land on a real "
                            "server. Pass --allow-remote to do it on purpose.\n",
                            cfg.grpc_server_address.c_str());
                return 2;
            }
            std::printf("warning: sending probe records to a non-loopback server (%s) (--allow-remote)\n",
                        cfg.grpc_server_address.c_str());
        }

        transmit::SecurityInput in;
        in.tls = cfg.grpc_tls;
        in.ca_file = cfg.grpc_tls_ca_file;
        in.server_name_override = cfg.grpc_tls_server_name;
        in.secret_file = cfg.device_secret_file;
        in.camera_id = cfg.camera_id;
        in.server_address = cfg.grpc_server_address;
        auto sec = transmit::prepareTransmitSecurity(in);
        for (const auto& a : sec.alerts) std::printf("ALERT: %s\n", a.c_str());
        for (const auto& w : sec.warnings) std::printf("warning: %s\n", w.c_str());
        if (!sec.ok) {
            std::printf("security setup refused: %s\n", sec.error.c_str());
            return 2;
        }
        if (!raw_ca.empty()) {
            std::ifstream f(raw_ca, std::ios::binary);
            std::stringstream ss;
            ss << f.rdbuf();
            if (!f) {
                std::printf("cannot read --raw-ca %s\n", raw_ca.c_str());
                return 2;
            }
            sec.channel.root_certs_pem = ss.str();
            std::printf("warning: diagnostic --raw-ca %s (%zu bytes) bypasses CA validation\n", raw_ca.c_str(),
                        sec.channel.root_certs_pem.size());
        }
        const std::string camera = cfg.camera_id.empty() ? "cam-01" : cfg.camera_id;
        const std::string body = body_camera.empty() ? camera : body_camera;
        std::printf("probe: server=%s, %s, body camera_id=%s, count=%ld, clip=%s\n",
                    cfg.grpc_server_address.empty() ? "(default)" : cfg.grpc_server_address.c_str(),
                    sec.summary.c_str(), body.c_str(), count, send_clip ? "on" : "off");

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
        // 엣지 본체와 같은 클립 시한(CLIP_RPC_TIMEOUT_MS / CLIP_STALL_TIMEOUT_MS / CLIP_FINISH_TIMEOUT_MS)
        const auto& ct = cfg.clip_tuning;
        if (ct.rpc_timeout_ms) cp.stream_timeout = std::chrono::milliseconds(*ct.rpc_timeout_ms);
        if (ct.stall_timeout_ms) cp.stall_timeout = std::chrono::milliseconds(*ct.stall_timeout_ms);
        if (ct.finish_timeout_ms) cp.finish_timeout = std::chrono::milliseconds(*ct.finish_timeout_ms);
        transmit::GrpcClipSender clips(cp);

        const auto start_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                  std::chrono::system_clock::now().time_since_epoch()).count();
        std::vector<double> meta_ms, clip_ms;
        int failures = 0;
        const std::string payload(static_cast<std::size_t>(clip_kb) * 1024, static_cast<char>(0x5a));
        for (long i = 0; i < count; ++i) {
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
                std::printf("  SendMetadata    #%ld %-12s %8.2f ms %s %s\n", i, name(r.outcome), m, handling(r.outcome),
                            r.detail.c_str());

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
            t0 = std::chrono::steady_clock::now();
            const auto cr = clips.sendOnce(clips.encodeMeta(meta), payload);
            const double cm = ms(std::chrono::steady_clock::now() - t0);
            if (cr.outcome == clip::ClipOutcome::Ok) clip_ms.push_back(cm);
            else ++failures;
            if (count <= 5 || cr.outcome != clip::ClipOutcome::Ok)
                std::printf("  StreamVideoClip #%ld %-12s %8.2f ms %s %s\n", i, name(cr.outcome), cm,
                            handling(cr.outcome), cr.detail.c_str());
        }
        printLatency("SendMetadata", meta_ms);
        printLatency("StreamVideoClip", clip_ms);
        std::printf("probe: %d failure(s)\n", failures);
        return failures == 0 ? 0 : 1;
    }

}

int main(int argc, char** argv) { return probe::run(argc, argv); }
