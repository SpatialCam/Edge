// YuNet 얼굴 점수 자가 검증 (post-freeze F). 합성 입력만 — 실제 얼굴 영상 없음.
//   a) quality(): 정면·충분히 큼 = conf, 옆얼굴(코가 한쪽 눈 위) = conf × 0.5, 작은 얼굴은 크기 비율만큼, 축소 crop 은
//      원본 px 로 환산
//   b) 모델(인자 또는 FACE_MODEL): 빈 영상 → 얼굴 없음(nullopt), 작은 박스 → nullopt, 채점 시간(평균/최대 ms)
//   c) 없는 모델 경로 → 예외(호출자가 잡아 끔)
// 모델이 없으면 b 를 건너뛰고 exit 77 (SKIPPED).
#include "inference/yunet_face_scorer.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <sys/stat.h>

using edge::inference::YuNetFaceScorer;

namespace {
    int g_pass = 0, g_fail = 0;
#define CHECK(cond, ...)                                  \
    do {                                                  \
        if (cond) ++g_pass;                               \
        else { ++g_fail; std::printf("  FAIL: "); std::printf(__VA_ARGS__); std::printf("\n"); } \
    } while (0)
    bool near(float a, float b) { return a > b - 1e-4f && a < b + 1e-4f; }
}

int main(int argc, char** argv) {
    std::printf("[a] quality()\n");
    //            x  y  w   h   reye     leye     nose     mouth r  mouth l  conf
    float front[15] = {0, 0, 60, 70, 15, 25, 45, 25, 30, 40, 18, 55, 42, 55, 0.9f};
    float side[15]  = {0, 0, 60, 70, 15, 25, 45, 25, 45, 40, 18, 55, 42, 55, 0.9f};
    float small[15] = {0, 0, 20, 24, 5, 8, 15, 8, 10, 13, 6, 18, 14, 18, 0.9f};
    CHECK(near(YuNetFaceScorer::quality(front, 1.0, 40), 0.9f), "frontal big face = conf (%.3f)",
          YuNetFaceScorer::quality(front, 1.0, 40));
    CHECK(near(YuNetFaceScorer::quality(side, 1.0, 40), 0.45f), "nose over one eye = conf x 0.5 (%.3f)",
          YuNetFaceScorer::quality(side, 1.0, 40));
    CHECK(near(YuNetFaceScorer::quality(small, 1.0, 40), 0.45f), "20 px face of min 40 = half (%.3f)",
          YuNetFaceScorer::quality(small, 1.0, 40));
    CHECK(near(YuNetFaceScorer::quality(small, 2.0, 40), 0.9f), "same face in a 2x downscaled crop counts as 40 px (%.3f)",
          YuNetFaceScorer::quality(small, 2.0, 40));

    // 고개 30° 기울임(roll): 눈 (20,20)-(46,35), 코는 눈 가운데의 수직 이등분선 위 → 정면 그대로 conf
    float roll[15] = {0, 0, 60, 70, 20, 20, 46, 35, 24.0f, 43.1f, 18, 55, 42, 55, 0.9f};
    CHECK(YuNetFaceScorer::quality(roll, 1.0, 40) > 0.88f, "tilted frontal face keeps its score (%.3f)",
          YuNetFaceScorer::quality(roll, 1.0, 40));
    std::printf("[c] missing model -> exception\n");
    bool threw = false;
    try {
        YuNetFaceScorer::Params p;
        p.model_path = "/nonexistent/yunet.onnx";
        YuNetFaceScorer s(p);
    } catch (const std::exception&) { threw = true; }
    CHECK(threw, "constructor throws on a missing model");

    std::string model = argc > 1 ? argv[1] : (std::getenv("FACE_MODEL") ? std::getenv("FACE_MODEL") : "");
    struct stat st{};
    if (model.empty() || ::stat(model.c_str(), &st) != 0) {
        std::printf("[b] SKIPPED (no model: pass a path or set FACE_MODEL)\n");
        std::printf("\nface_check: %d passed, %d failed (SKIPPED model part)\n", g_pass, g_fail);
        return g_fail ? 1 : 77;
    }
    std::printf("[b] model %s\n", model.c_str());
    YuNetFaceScorer::Params p;
    p.model_path = model;
    YuNetFaceScorer s(p);
    cv::Mat blank(720, 1280, CV_8UC3, cv::Scalar(90, 90, 90));
    CHECK(!s.score(blank, cv::Rect(500, 100, 200, 500)), "blank frame -> no face");
    CHECK(!s.score(blank, cv::Rect(10, 10, 5, 5)), "tiny box -> no face");
    CHECK(!s.score(blank, cv::Rect(1270, 700, 200, 500)), "box mostly outside the frame -> no face");
    double total = 0, mx = 0;
    const int n = 50;
    for (int i = 0; i < n; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        s.score(blank, cv::Rect(400 + (i % 3) * 10, 60, 260, 620));   // 크기 바뀌면 setInputSize
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        total += ms;
        if (ms > mx) mx = ms;
    }
    std::printf("  score time (260x620 person box -> crop <= 320): mean %.2f ms, max %.2f ms over %d\n", total / n, mx, n);
    CHECK(total / n < 50.0, "mean score time under 50 ms (%.2f)", total / n);
    std::printf("\nface_check: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
