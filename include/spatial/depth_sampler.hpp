#pragma once

#include <opencv2/core.hpp>

namespace edge::spatial {
    /**
    * sampleBoxDepth 튜닝 파라미터.
    *
    * 기본값 근거(W9 실측, MX450): 중심 5px 패치는 누운 사람·팔다리 사이로
    * 보이는 배경을 박스 대표값으로 읽어 Z 가 크게 튀었다(0.5 → 최대 +0.5).
    * → 박스 내부 영역 + 상위 percentile 로 "박스 안의 앞쪽 물체"를 대표값으로 삼는다.
    */
    struct BoxDepthParams {
        // 박스 중앙 영역 비율(가로·세로 각각). bbox 의 가장자리(배경 모서리,
        // 인접 물체)를 배제. 0 이면 중심 1px(퇴화 = 구 방식에 근접).
        float inner_ratio = 0.5f;
        // 영역 내 inverse depth 의 percentile. inverse depth 는 클수록 가까움 →
        // 상위 percentile = 앞쪽(전경) 쪽으로 치우침. max(1.0) 대신 0.75 인 이유:
        // 박스 안에 일부 겹친 앞 가림 물체(테이블 등)·스파이크 노이즈에 덜 끌려가게.
        float percentile = 0.75f;
        // 표본 상한. 큰 박스는 stride 로 성기게 읽어 비용을 묶는다.
        int max_samples = 1024;
    };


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
     * @param params        내부 영역 비율 / percentile / 표본 상한
     * @return inverse depth(>0). 유효 표본 없거나 depth_map 비면 음수(-1).
     */
    float sampleBoxDepth(const cv::Mat& depth_map,
                         const cv::Rect& box_orig,
                         float depth_scale,
                         int depth_pad_x,
                         int depth_pad_y,
                         const BoxDepthParams& params = {});
}