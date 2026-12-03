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
            const double mid = (static_cast<double>(r[4]) + r[6]) * 0.5;
            frontal = std::clamp(1.0 - 2.0 * std::fabs(static_cast<double>(r[8]) - mid) / eye, 0.0, 1.0);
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
        float best = -1.0f;
        for (int i = 0; i < faces.rows; ++i)
            best = std::max(best, quality(faces.ptr<float>(i), scale, p_.min_face_px));
        if (best < 0.0f) return std::nullopt;
        return best;
    }
}
