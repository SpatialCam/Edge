#pragma once

#include <opencv2/core.hpp>

namespace edge::spatial {
    /**
     * 원본 좌표 박스의 대표 inverse depth 를 depth_map(518)에서 샘플한다.
     *
     * 좌표계: depth_map 은 518 letterbox 이므로
     * 박스 중심(원본)을 정변환해서 읽는다 — YOLO scaleToOriginal 의 역방향:
     *   u_depth = cx_orig * depth_scale + depth_pad_x
     *   v_depth = cy_orig * depth_scale + depth_pad_y
     *
     * 노이즈 완화(3절): 중심 한 점이 아니라 patch×patch median.
     * 무효 처리: letterbox 회색 띠/범위 밖 → 값 0 이하 → 표본에서 제외.
     *
     * @param depth_map     518×518 CV_32FC1, inverse depth(클수록 가까움)
     * @param box_orig      원본 좌표계 bounding box
     * @param depth_scale   depth letterbox 축소 비율 (원본→518)
     * @param depth_pad_x   depth letterbox 좌우 패딩
     * @param depth_pad_y   depth letterbox 상하 패딩
     * @param patch         median 패치 한 변(홀수 권장, 기본 5)
     * @return inverse depth(>0). 유효 표본 없거나 depth_map 비면 음수(-1).
     */
    float sampleBoxDepth(const cv::Mat& depth_map,
                         const cv::Rect& box_orig,
                         float depth_scale,
                         int depth_pad_x,
                         int depth_pad_y,
                         int patch = 5);
}