#include "inference/yunet_face_scorer.hpp"

#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect.hpp>

#include <algorithm>
#include <cmath>

namespace edge::inference {
    YuNetFaceScorer::YuNetFaceScorer(Params p) : p_(std::move(p)) {
        p_.max_side = std::max(32, p_.max_side);
        p_.min_face_px = std::max(1, p_.min_face_px);
        p_.top_frac = std::clamp(p_.top_frac, 0.1f, 1.0f);
        input_ = cv::Size(p_.max_side, p_.max_side);
        det_ = cv::FaceDetectorYN::create(p_.model_path, "", input_, p_.det_threshold, p_.nms, 50);
        if (det_.empty()) throw cv::Exception(cv::Error::StsError, "FaceDetectorYN::create returned null", __func__,
                                              __FILE__, __LINE__);
    }

    YuNetFaceScorer::~YuNetFaceScorer() = default;

    float YuNetFaceScorer::quality(const float* r, double scale, int min_face_px) {
        const double w = static_cast<double>(r[2]) * scale;
        const double size = std::min(1.0, w / static_cast<double>(min_face_px));
        const double ex = static_cast<double>(r[4]) - r[6], ey = static_cast<double>(r[5]) - r[7];
        const double eye = std::sqrt(ex * ex + ey * ey);
        double frontal = 0.0;
        if (eye > 1e-6) {
            // 코가 두 눈 가운데에서 눈 축 방향으로 얼마나 벗어났나(고개 기울임(roll)에도 맞게 눈 축에 투영)
            const double mx = (static_cast<double>(r[4]) + r[6]) * 0.5, my = (static_cast<double>(r[5]) + r[7]) * 0.5;
            const double off = ((static_cast<double>(r[8]) - mx) * ex + (static_cast<double>(r[9]) - my) * ey) / eye;
            frontal = std::clamp(1.0 - 2.0 * std::fabs(off) / eye, 0.0, 1.0);
        }
        const double conf = std::clamp(static_cast<double>(r[14]), 0.0, 1.0);
        return static_cast<float>(conf * size * (0.5 + 0.5 * frontal));
    }

    std::optional<float> YuNetFaceScorer::score(const cv::Mat& frame, const cv::Rect& box) {
        if (frame.empty()) return std::nullopt;
        cv::Rect top(box.x, box.y, box.width, static_cast<int>(std::lround(box.height * p_.top_frac)));
        top &= cv::Rect(0, 0, frame.cols, frame.rows);
        if (top.width < 8 || top.height < 8) return std::nullopt;
        cv::Mat crop = frame(top);
        double scale = 1.0;   // 원본 px / crop px
        const int side = std::max(top.width, top.height);
        if (side > p_.max_side) {
            scale = static_cast<double>(side) / p_.max_side;
            cv::resize(crop, crop, cv::Size(std::max(1, static_cast<int>(top.width / scale)),
                                            std::max(1, static_cast<int>(top.height / scale))),
                       0, 0, cv::INTER_AREA);
        }
        if (crop.size() != input_) {
            input_ = crop.size();
            det_->setInputSize(input_);
        }
        cv::Mat faces;
        det_->detect(crop, faces);
        if (faces.empty() || faces.cols < 15) return std::nullopt;
        // 이 사람의 얼굴만: 얼굴 중심이 박스 가운데 70% 폭 안이어야 한다 — 겹친 옆 사람 얼굴로 good 이 나지 않게(리뷰 F-4).
        // 완전한 해결은 아님(바로 앞뒤로 겹치면 남음).
        const double inner_lo = top.width * 0.15 / scale, inner_hi = top.width * 0.85 / scale;
        float best = -1.0f;
        for (int i = 0; i < faces.rows; ++i) {
            const float* r = faces.ptr<float>(i);
            const double cx = static_cast<double>(r[0]) + r[2] * 0.5;
            if (cx < inner_lo || cx > inner_hi) continue;
            best = std::max(best, quality(r, scale, p_.min_face_px));
        }
        if (best < 0.0f) return std::nullopt;
        return best;
    }
}
