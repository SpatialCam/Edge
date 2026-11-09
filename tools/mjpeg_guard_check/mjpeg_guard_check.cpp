// MJPEG 프레임 가드 자가 검증 — 카메라/Jetson 없이 돈다(HW 디코더 대신 jpegdec).
//
//   ./mjpeg_guard_check            # 가드 켬: 모든 검사 통과해야 exit 0
//   ./mjpeg_guard_check --control  # 변이 대조: 가드를 끈 같은 시험이 "실패해야" exit 0
//
// 1) probe_jpeg_sof 단위 케이스 (정상 / SOI 없음 / SOF 없음 / 잘림 / 채움 바이트 / 진행형 SOF2)
// 2) VIDEO_SOURCE=usb_mjpeg 조립 문자열에 identity name=mjpeg_guard 가 jpegparse 앞에 있는가 (클립/fallback 둘 다)
// 3) 실제 FrameGrabber 로 종단 주입: multifilesrc 가 JPEG 파일을 한 장씩 = UVC 프레임 1장씩 흉내.
//    시퀀스 = [헤더만(SOF 없음), 1080p, 720p×10, 잘린 JPEG, 720p×5, 1080p, 720p×3]
//    기대: 통과 18, no SOF 2, size 2, appsink 에 온 프레임 전부 1280x720, bus ERROR 0.
//    같은 FrameGrabber 로 2회 start → 카운터가 run 마다 리셋되는가(재시작 경로).
#include "capture/frame_grabber.hpp"
#include "capture/jpeg_sof.hpp"
#include "config/pipeline_config.hpp"

#include <spdlog/spdlog.h>
#include <opencv2/opencv.hpp>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

using namespace edge;
namespace fs = std::filesystem;

namespace {

int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

std::vector<std::uint8_t> encodeJpeg(int w, int h) {
    cv::Mat img(h, w, CV_8UC3);
    cv::randu(img, cv::Scalar::all(0), cv::Scalar::all(255));   // 압축 후에도 적당한 크기
    std::vector<std::uint8_t> out;
    cv::imencode(".jpg", img, out, {cv::IMWRITE_JPEG_QUALITY, 70});
    return out;
}

// SOF 세그먼트 위치(FFCx 마커 offset). 없으면 npos.
std::size_t findSof(const std::vector<std::uint8_t>& j) {
    for (std::size_t i = 2; i + 1 < j.size(); ++i)
        if (j[i] == 0xFF && j[i + 1] >= 0xC0 && j[i + 1] <= 0xC3) return i;
    return std::string::npos;
}

// ---- 1) 파서 단위 ----
void testParser() {
    std::puts("[1] probe_jpeg_sof unit cases");
    using S = capture::JpegSof::Status;
    const auto j720 = encodeJpeg(1280, 720);
    auto r = capture::probe_jpeg_sof(j720.data(), j720.size());
    check(r.status == S::Ok && r.width == 1280 && r.height == 720, "real 1280x720 JPEG -> Ok 1280x720");

    const auto j1080 = encodeJpeg(1920, 1080);
    r = capture::probe_jpeg_sof(j1080.data(), j1080.size());
    check(r.status == S::Ok && r.width == 1920 && r.height == 1080, "real 1920x1080 JPEG -> Ok 1920x1080");

    std::vector<std::uint8_t> noSoi(j720.begin() + 2, j720.end());
    check(capture::probe_jpeg_sof(noSoi.data(), noSoi.size()).status == S::NotJpeg, "missing SOI -> NotJpeg");

    const std::size_t sof = findSof(j720);
    check(sof != std::string::npos, "test fixture: SOF found in encoded JPEG");
    std::vector<std::uint8_t> cut(j720.begin(), j720.begin() + sof + 5);   // SOF 세그먼트 중간에서 잘림
    check(capture::probe_jpeg_sof(cut.data(), cut.size()).status == S::NoSof, "truncated inside SOF -> NoSof");

    const std::vector<std::uint8_t> hdrOnly{0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x04, 0x00, 0x00, 0xFF, 0xD9};
    check(capture::probe_jpeg_sof(hdrOnly.data(), hdrOnly.size()).status == S::NoSof, "APP0 then EOI -> NoSof");

    const std::vector<std::uint8_t> sosFirst{0xFF, 0xD8, 0xFF, 0xDA, 0x00, 0x02, 0x12, 0x34};
    check(capture::probe_jpeg_sof(sosFirst.data(), sosFirst.size()).status == S::NoSof, "SOS before SOF -> NoSof");

    // 채움 바이트 + DHT(C4, SOF 아님) + SOF2(진행형) 640x480
    const std::vector<std::uint8_t> fill{0xFF, 0xD8, 0xFF, 0xFF, 0xC4, 0x00, 0x03, 0x00,
                                         0xFF, 0xC2, 0x00, 0x0B, 0x08, 0x01, 0xE0, 0x02, 0x80,
                                         0x01, 0x01, 0x11, 0x00};
    r = capture::probe_jpeg_sof(fill.data(), fill.size());
    check(r.status == S::Ok && r.width == 640 && r.height == 480, "fill bytes + DHT skipped, SOF2 640x480 -> Ok");

    const std::vector<std::uint8_t> zeroH{0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x00,
                                          0x02, 0x80, 0x01, 0x01, 0x11, 0x00};
    check(capture::probe_jpeg_sof(zeroH.data(), zeroH.size()).status == S::NoSof, "SOF height 0 (DNL) -> NoSof");

    const std::vector<std::uint8_t> badLen{0xFF, 0xD8, 0xFF, 0xE0, 0xFF, 0xFF, 0x00};
    check(capture::probe_jpeg_sof(badLen.data(), badLen.size()).status == S::NoSof, "segment length past end -> NoSof");
    check(capture::probe_jpeg_sof(nullptr, 0).status == S::NotJpeg, "null/empty -> NotJpeg");
}

// ---- 2) 조립 문자열 ----
void testPipelineString() {
    std::puts("[2] VIDEO_SOURCE=usb_mjpeg pipeline string");
    unsetenv("PIPELINE_STR");
    setenv("VIDEO_SOURCE", "usb_mjpeg", 1);
    setenv("CLIP_ENABLED", "1", 1);
    const auto cfg = config::PipelineConfig::from_env();
    for (const auto* s : {&cfg.pipeline_str, &cfg.pipeline_str_fallback}) {
        const auto g = s->find("identity name=mjpeg_guard");
        const auto p = s->find("jpegparse");
        const auto d = s->find("nvv4l2decoder");
        check(g != std::string::npos && p != std::string::npos && g < p && p < d,
              std::string(s == &cfg.pipeline_str ? "primary" : "fallback") +
              ": image/jpeg -> mjpeg_guard -> jpegparse -> nvv4l2decoder");
    }
}

// ---- 3) 종단 주입 ----
struct RunResult {
    capture::FrameGrabber::GuardStats g;
    int frames = 0;
    int wrongSize = 0;
    bool error = false;
    bool eos = false;
    std::string detail;
};

RunResult runOnce(capture::FrameGrabber& grabber, std::atomic<int>& frames, std::atomic<int>& wrong) {
    RunResult rr;
    frames = 0;
    wrong = 0;
    if (!grabber.start()) { rr.error = true; rr.detail = "start failed"; return rr; }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (std::chrono::steady_clock::now() < deadline) {
        const auto chk = grabber.poll(5'000'000'000ULL);
        using S = capture::FrameGrabber::InputStatus;
        if (chk.status == S::Eos) { rr.eos = true; break; }
        if (chk.status == S::Error) { rr.error = true; rr.detail = chk.detail; break; }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    rr.g = grabber.guard_stats();   // stop 전에 (stop 은 installed 를 내린다)
    grabber.stop();
    rr.frames = frames;
    rr.wrongSize = wrong;
    return rr;
}

void testEndToEnd(bool control) {
    std::printf("[3] FrameGrabber end-to-end injection (%s)\n", control ? "CONTROL: guard OFF" : "guard ON");
    const fs::path dir = fs::temp_directory_path() / "mjpeg_guard_check";
    fs::remove_all(dir);
    fs::create_directories(dir);

    const auto j720 = encodeJpeg(1280, 720);
    const auto j1080 = encodeJpeg(1920, 1080);
    const std::vector<std::uint8_t> hdrOnly{0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x04, 0x00, 0x00, 0xFF, 0xD9};
    std::vector<std::uint8_t> trunc(j720.begin(), j720.begin() + findSof(j720) + 5);

    std::vector<const std::vector<std::uint8_t>*> seq;
    seq.push_back(&hdrOnly);
    seq.push_back(&j1080);
    for (int i = 0; i < 10; ++i) seq.push_back(&j720);
    seq.push_back(&trunc);
    for (int i = 0; i < 5; ++i) seq.push_back(&j720);
    seq.push_back(&j1080);
    for (int i = 0; i < 3; ++i) seq.push_back(&j720);
    const int kPass = 18, kNoSof = 2, kSize = 2;

    for (std::size_t i = 0; i < seq.size(); ++i) {
        char name[32];
        std::snprintf(name, sizeof(name), "f%03zu.jpg", i);
        std::ofstream f(dir / name, std::ios::binary);
        f.write(reinterpret_cast<const char*>(seq[i]->data()), static_cast<std::streamsize>(seq[i]->size()));
    }

    // 운영 문자열과 같은 순서(image/jpeg caps → guard → jpegparse → 디코더). 대조군은 이름만 바꿔 가드를 안 건다.
    const std::string guardName = control ? "mjpeg_guard_off" : "mjpeg_guard";
    const std::string desc =
        "multifilesrc location=" + (dir / "f%03d.jpg").string() + " index=0 stop-index=" +
        std::to_string(seq.size() - 1) +
        " caps=image/jpeg,width=1280,height=720,framerate=30/1"
        " ! identity name=" + guardName + " silent=true"
        " ! jpegparse ! jpegdec ! videoconvert ! video/x-raw,format=BGR"
        " ! appsink name=sink emit-signals=true sync=false max-buffers=64 drop=false";

    capture::FrameGrabber grabber(desc);
    std::atomic<int> frames{0}, wrong{0};
    grabber.set_callback([&](const common::FrameHandle& fh) {
        ++frames;
        if (fh.width != 1280 || fh.height != 720) ++wrong;
    });

    for (int run = 1; run <= 2; ++run) {
        const auto r = runOnce(grabber, frames, wrong);
        std::printf("  run %d: frames=%d wrongSize=%d eos=%d error=%d %s | guard installed=%d passed=%llu noSof=%llu size=%llu\n",
                    run, r.frames, r.wrongSize, r.eos, r.error, r.detail.c_str(), r.g.installed,
                    static_cast<unsigned long long>(r.g.passed),
                    static_cast<unsigned long long>(r.g.dropped_no_sof),
                    static_cast<unsigned long long>(r.g.dropped_size));
        const std::string tag = "run " + std::to_string(run) + ": ";
        check(r.g.installed, tag + "guard installed");
        check(!r.error && r.eos, tag + "reached EOS without bus ERROR");
        check(r.frames == kPass, tag + "appsink frames == " + std::to_string(kPass));
        check(r.wrongSize == 0, tag + "every delivered frame is 1280x720");
        check(r.g.passed == static_cast<std::uint64_t>(kPass), tag + "guard passed == " + std::to_string(kPass));
        check(r.g.dropped_no_sof == static_cast<std::uint64_t>(kNoSof), tag + "dropped no-SOF == " + std::to_string(kNoSof));
        check(r.g.dropped_size == static_cast<std::uint64_t>(kSize), tag + "dropped size == " + std::to_string(kSize));
    }
    fs::remove_all(dir);
}

} // namespace

int main(int argc, char** argv) {
    const bool control = argc > 1 && std::string(argv[1]) == "--control";
    spdlog::set_level(spdlog::level::info);
    if (!control) {
        testParser();
        testPipelineString();
    }
    testEndToEnd(control);

    if (control) {
        // 변이 대조: 가드 없이는 같은 시험이 반드시 실패해야 시험이 가드를 실제로 보고 있다는 증거
        std::printf("\nCONTROL: %d check(s) failed without guard -> %s\n", g_fail,
                    g_fail > 0 ? "OK (test detects missing guard)" : "BAD (test cannot see the guard)");
        return g_fail > 0 ? 0 : 1;
    }
    std::printf("\n%s (%d failure(s))\n", g_fail == 0 ? "ALL PASS" : "FAILED", g_fail);
    return g_fail == 0 ? 0 : 1;
}