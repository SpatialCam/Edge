// 클립 경로 자가 검증 — 캡처(tee → x264) → ClipRing → ClipRecorder → fMP4 파일.
// 추론/CUDA/gRPC 없이 돌아간다. .env 의 VIDEO_SOURCE / PIPELINE_STR / CLIP_* 를 그대로 쓴다.
//
//   ./clip_check [out_prefix=clip_check] [event_after_sec=10]
//
// event_after_sec 뒤에 "이벤트"를 하나 발생시키고(PRE 8 s 를 채우려면 9 s 이상), POST 2 s 뒤
// 완성된 클립을 <out>.mp4 (fMP4) 와 <out>.h264 (Annex-B 후퇴 형식) 로 저장한다.
// → <out>.mp4 를 Chrome/Edge 에 끌어다 놓아 재생되는지 확인 (서버가 MinIO 에서 주는 것과 같은 bytes).
#include "capture/frame_grabber.hpp"
#include "clip/clip_recorder.hpp"
#include "clip/fmp4_muxer.hpp"
#include "common/dotenv.hpp"
#include "config/pipeline_config.hpp"

#include <spdlog/spdlog.h>

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

using namespace edge;

namespace {
    std::uint64_t steadyNs() {
        return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
    }
    std::int64_t wallMs() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
    }
    bool writeFile(const std::string& path, const std::string& bytes) {
        std::ofstream f(path, std::ios::binary);
        f.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        return static_cast<bool>(f);
    }
}

int main(int argc, char** argv) {
    common::load_dotenv();
    const std::string out = argc > 1 ? argv[1] : "clip_check";
    const double after = argc > 2 ? std::atof(argv[2]) : 10.0;

    auto cfg = config::PipelineConfig::from_env();
    if (!cfg.clip.enabled) { spdlog::error("CLIP_ENABLED=0 — nothing to check"); return 2; }

    std::mutex m;
    std::condition_variable cv;
    std::optional<clip::RawClip> got;
    clip::ClipRecorder rec({}, [&](clip::RawClip&& c) {
        std::lock_guard<std::mutex> lk(m);
        got = std::move(c);
        cv.notify_all();
    });

    capture::FrameGrabber grabber(cfg.pipeline_str, cfg.pipeline_str_fallback);
    grabber.set_callback([](const common::FrameHandle&) {});
    grabber.set_packet_callback([&](capture::EncodedPacket&& p) { rec.onPacket(std::move(p)); });
    if (!grabber.start()) return 1;
    if (!grabber.has_clip_branch()) { spdlog::error("no clip branch in pipeline"); return 1; }

    spdlog::info("clip_check: event in {:.1f}s (PRE 8s / POST 2s)", after);
    std::this_thread::sleep_for(std::chrono::milliseconds(static_cast<int>(after * 1000)));

    clip::ClipRequest req;
    req.event_id = "clip_check-" + std::to_string(wallMs()) + "-0";
    req.event_ts_ns = steadyNs();
    req.event_wall_ms = wallMs();
    if (!rec.request(req)) { spdlog::error("request failed (ring empty?)"); return 1; }

    {
        std::unique_lock<std::mutex> lk(m);
        // POST 2 s + 여유. 그동안 패킷이 끊기면 tick 이 truncated 로 마감한다.
        for (int i = 0; i < 80 && !got; ++i) {
            cv.wait_for(lk, std::chrono::milliseconds(100));
            lk.unlock(); rec.tick(steadyNs()); lk.lock();
        }
    }
    grabber.stop();
    rec.flush();
    if (!got) { spdlog::error("no clip completed"); return 1; }

    const auto& c = *got;
    const double span = (c.end_ns() - c.start_ns()) / 1e9;
    const double offset = (static_cast<double>(c.req.event_ts_ns) - static_cast<double>(c.start_ns())) / 1e9;
    spdlog::info("clip: {} packets, {} bytes, span {:.2f}s, event at +{:.2f}s, truncated={}, "
                 "start_wall={} end_wall={}", c.packets.size(), c.bytes(), span, offset, c.truncated,
                 c.toWallMs(c.start_ns()), c.toWallMs(c.end_ns()));

    writeFile(out + ".h264", clip::concatAnnexB(c.packets));
    const auto t0 = std::chrono::steady_clock::now();
    std::string err;
    const auto mp4 = clip::muxFragmentedMp4(c.packets, &err);
    const double mux_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!mp4) { spdlog::error("fMP4 mux failed: {} (Annex-B saved as {}.h264)", err, out); return 1; }
    writeFile(out + ".mp4", *mp4);
    spdlog::info("wrote {}.mp4 ({} bytes, mux {:.1f} ms) and {}.h264 — open the .mp4 in a browser",
                 out, mp4->size(), mux_ms, out);
    return 0;
}