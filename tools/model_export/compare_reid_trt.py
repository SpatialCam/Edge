#!/usr/bin/env python3
"""
R2a 검증: TRT(FP16) Re-ID 엔진 출력이 ORT(FP32) 와 같은 특징을 내는지 확인.

두 단계:
  1) prepare : 이미지(+선택 박스) -> torchreid 와 같은 방식으로 전처리한
               입력 텐서를 raw float32 로 저장 (C++ reid_check 의 입력)
  2) compare : 같은 입력 텐서를 ORT 로 돌려 TRT 출력(reid_check 의 output.bin)과
               cosine 비교

입력 텐서를 파일로 공유하므로, 여기서 보는 차이는 "전처리"가 아니라 순수하게
엔진(FP16 변환) 오차다.

  3) compare-pre (R2b): reid_check crop 모드가 덤프한 C++ 전처리 텐서를
               cv2(INTER_LINEAR) / PIL(bilinear, torchreid 학습 전처리) 기준 텐서와
               비교. 텐서 차이 + 각 텐서의 ORT 임베딩 cosine 으로 "전처리 차이가
               특징에 얼마나 번지는가"를 본다. 엔진은 ORT 하나로 고정 -> 전처리만 변수.

사용 (repo 루트):
  python tools/model_export/compare_reid_trt.py prepare \
      --image person.jpg [--box x,y,w,h] --out /tmp/reid_in.bin
  ./build/reid_check models/osnet_x1_0.fp16.engine /tmp/reid_in.bin /tmp/reid_trt.bin
  python tools/model_export/compare_reid_trt.py compare \
      --onnx models/osnet_x1_0.onnx --input /tmp/reid_in.bin --trt /tmp/reid_trt.bin

  # R2b
  ./build/reid_check crop models/osnet_x1_0.fp16.engine person.png x,y,w,h \
      /tmp/cpp_in.bin /tmp/cpp_emb.bin
  python tools/model_export/compare_reid_trt.py compare-pre --onnx models/osnet_x1_0.onnx \
      --image person.png --box x,y,w,h --cpp-tensor /tmp/cpp_in.bin --trt /tmp/cpp_emb.bin
"""
import argparse
import sys

import numpy as np

INPUT_H, INPUT_W, FEATURE_DIM = 256, 128, 512
# ImageNet mean/std, 0~255 스케일 (main.cpp depth_target 과 같은 값)
MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)

# 판정 기준 (cosine). 매칭 임계는 보통 0.5~0.8 대에서 정해지므로, 엔진 오차가
# 1e-3 수준이면 매칭 결과에 영향이 없다. 0.99 미만이면 엔진 빌드를 의심한다.
PASS_COS = 0.999
WARN_COS = 0.99
# 전처리 비교 기준. NPP 와 cv2 는 같은 bilinear 라도 경계/반올림 처리가 달라
# 텐서가 비트 단위로 같지 않다 -> 텐서가 아니라 임베딩 cosine 으로 판정.
PRE_PASS_COS = 0.995
PRE_FAIL_COS = 0.98


def clamp_crop(image_bgr: np.ndarray, box) -> np.ndarray:
    """C++ CudaCropPreprocessor 와 같은 clamp (box & frame)."""
    if box is None:
        return image_bgr
    h, w = image_bgr.shape[:2]
    x, y, bw, bh = box
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w, x + bw), min(h, y + bh)
    if x1 <= x0 or y1 <= y0:
        sys.exit(f"[FAIL] 박스가 이미지 밖: {box} (image {w}x{h})")
    return image_bgr[y0:y1, x0:x1]


def normalize_rgb(rgb_u8: np.ndarray) -> np.ndarray:
    chw = ((rgb_u8.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1)
    return np.ascontiguousarray(chw[None], dtype=np.float32)  # [1,3,256,128]


def preprocess_pil(image_bgr: np.ndarray, box) -> np.ndarray:
    """torchreid 학습 전처리 기준: PIL bilinear (축소 시 antialias 포함)."""
    from PIL import Image
    crop = clamp_crop(image_bgr, box)
    pil = Image.fromarray(np.ascontiguousarray(crop[:, :, ::-1]))  # BGR -> RGB
    resized = pil.resize((INPUT_W, INPUT_H), Image.BILINEAR)
    return normalize_rgb(np.asarray(resized))


def preprocess(image_bgr: np.ndarray, box) -> np.ndarray:
    import cv2
    image_bgr = clamp_crop(image_bgr, box)
    # stretch (비율 무시) — torchreid Resize((256,128)) 과 같은 기하.
    # 보간은 cv2 INTER_LINEAR. torchreid(PIL bilinear)는 축소 시 antialias 가 있어
    # 픽셀값이 약간 다르다 — 그 차이는 R2b(C++ 전처리 검증)에서 측정한다.
    resized = cv2.resize(image_bgr, (INPUT_W, INPUT_H), interpolation=cv2.INTER_LINEAR)
    return normalize_rgb(resized[:, :, ::-1])


def l2n(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def load_image_and_box(args):
    import cv2
    img = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if img is None:
        sys.exit(f"[FAIL] 이미지 읽기 실패: {args.image}")
    box = tuple(int(t) for t in args.box.split(",")) if args.box else None
    if box is not None and len(box) != 4:
        sys.exit("[FAIL] --box 형식은 x,y,w,h")
    return img, box


def ort_embed(sess, x: np.ndarray) -> np.ndarray:
    out = sess.run(None, {sess.get_inputs()[0].name: x.reshape(1, 3, INPUT_H, INPUT_W)})[0][0]
    return l2n(out.astype(np.float64))


def cmd_prepare(args):
    img, box = load_image_and_box(args)
    t = preprocess(img, box)
    t.tofile(args.out)
    print(f"[OK] 입력 텐서 저장: {args.out} shape={t.shape} "
          f"({t.nbytes} bytes) range=[{t.min():.3f}, {t.max():.3f}]")


def cmd_compare(args):
    import onnxruntime as ort

    x = np.fromfile(args.input, dtype=np.float32)
    if x.size != 3 * INPUT_H * INPUT_W:
        sys.exit(f"[FAIL] 입력 크기 {x.size} floats, 기대 {3 * INPUT_H * INPUT_W}")
    trt = np.fromfile(args.trt, dtype=np.float32)
    if trt.size != FEATURE_DIM:
        sys.exit(f"[FAIL] TRT 출력 크기 {trt.size} floats, 기대 {FEATURE_DIM}")
    if not np.all(np.isfinite(trt)):
        sys.exit("[FAIL] TRT 출력에 NaN/Inf — FP16 overflow 의심")

    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    ref = sess.run(None, {sess.get_inputs()[0].name: x.reshape(1, 3, INPUT_H, INPUT_W)})[0][0]

    ref_n = l2n(ref.astype(np.float64))
    trt_n = l2n(trt.astype(np.float64))  # reid_check 가 이미 정규화했지만 방어적으로
    cos = float(ref_n @ trt_n)
    max_abs = float(np.abs(ref_n - trt_n).max())
    print(f"[*] ORT raw_norm={np.linalg.norm(ref):.4f}  (reid_check 로그의 raw_norm 과 비교)")
    print(f"[*] TRT norm (정규화 후) = {np.linalg.norm(trt):.6f}  (1.0 이어야 정상)")
    print(f"[*] cosine(ORT FP32, TRT FP16) = {cos:.6f}, max|diff| = {max_abs:.2e}")

    if cos >= PASS_COS:
        print(f"[OK] cosine >= {PASS_COS} -> 엔진 정확도 문제 없음")
    elif cos >= WARN_COS:
        print(f"[WARN] {WARN_COS} <= cosine < {PASS_COS} -> 매칭엔 영향 작음, 기록해 둘 것")
    else:
        print(f"[FAIL] cosine < {WARN_COS} -> 엔진 빌드/IO 바인딩 점검", file=sys.stderr)
        sys.exit(1)


def cmd_compare_pre(args):
    import onnxruntime as ort

    img, box = load_image_and_box(args)
    cpp = np.fromfile(args.cpp_tensor, dtype=np.float32)
    if cpp.size != 3 * INPUT_H * INPUT_W:
        sys.exit(f"[FAIL] C++ 텐서 크기 {cpp.size} floats, 기대 {3 * INPUT_H * INPUT_W}")
    cpp = cpp.reshape(1, 3, INPUT_H, INPUT_W)
    ref_cv2 = preprocess(img, box)
    ref_pil = preprocess_pil(img, box)

    # 텐서 차이: 정규화 단위. 1 intensity = 1/std ~= 0.0175
    def tdiff(a, b):
        d = np.abs(a - b)
        return float(d.mean()), float(d.max()), float(d.mean() * STD.mean())
    for name, ref in (("cv2", ref_cv2), ("PIL", ref_pil)):
        m, mx, m_int = tdiff(cpp, ref)
        print(f"[*] tensor  C++ vs {name:3s}: mean|d|={m:.4f} max|d|={mx:.4f} "
              f"(~{m_int:.2f} intensity 평균)")
    # 채널 순서 실수 감지: R/B 를 바꾼 쪽이 더 가까우면 BGR/RGB 가 뒤집힌 것
    swapped = cpp[:, ::-1]
    if np.abs(swapped - ref_cv2).mean() < np.abs(cpp - ref_cv2).mean():
        print("[FAIL] C++ 텐서가 채널 뒤집힌 cv2 기준에 더 가까움 -> BGR/RGB swap 점검",
              file=sys.stderr)
        sys.exit(1)

    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    e_cpp, e_cv2, e_pil = ort_embed(sess, cpp), ort_embed(sess, ref_cv2), ort_embed(sess, ref_pil)
    c_cv2, c_pil, c_cv2_pil = float(e_cpp @ e_cv2), float(e_cpp @ e_pil), float(e_cv2 @ e_pil)
    print(f"[*] cosine(ORT) C++ vs cv2 = {c_cv2:.6f}")
    print(f"[*] cosine(ORT) C++ vs PIL = {c_pil:.6f}   (cv2 vs PIL = {c_cv2_pil:.6f})")

    if args.trt:
        trt = np.fromfile(args.trt, dtype=np.float32)
        if trt.size != FEATURE_DIM or not np.all(np.isfinite(trt)):
            sys.exit("[FAIL] TRT 임베딩 크기/값 이상")
        c_e2e = float(l2n(trt.astype(np.float64)) @ e_pil)
        c_eng = float(l2n(trt.astype(np.float64)) @ e_cpp)
        print(f"[*] cosine TRT(C++ 전처리) vs ORT(C++ 전처리) = {c_eng:.6f}  (엔진 오차)")
        print(f"[*] cosine TRT(C++ 전처리) vs ORT(PIL)        = {c_e2e:.6f}  (종단: 실제 경로 vs 학습 기준)")

    failed = False
    if c_cv2 >= PRE_PASS_COS:
        print(f"[OK] C++ 전처리 = cv2 기준 (cosine >= {PRE_PASS_COS})")
    elif c_cv2 >= PRE_FAIL_COS:
        print(f"[WARN] C++ vs cv2 cosine {c_cv2:.4f} — 보간 경계 차이 수준인지 tensor 차이로 확인")
    else:
        print(f"[FAIL] C++ vs cv2 cosine < {PRE_FAIL_COS} -> crop 좌표/resize/정규화 점검",
              file=sys.stderr)
        failed = True
    if c_pil >= PRE_FAIL_COS:
        print("[OK] PIL(학습 전처리) 대비 차이 작음 -> NPPI_INTER_LINEAR 유지")
    else:
        print("[WARN] PIL 대비 차이 큼 -> 축소 antialias 영향. NPPI_INTER_SUPER 검토 (R4 정확도로 판단)")
    if failed:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare", help="이미지 -> 입력 텐서 raw float32")
    p.add_argument("--image", required=True)
    p.add_argument("--box", default=None, help="x,y,w,h (원본 좌표). 없으면 이미지 전체")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_prepare)

    c = sub.add_parser("compare", help="ORT vs TRT 임베딩 cosine")
    c.add_argument("--onnx", default="models/osnet_x1_0.onnx")
    c.add_argument("--input", required=True)
    c.add_argument("--trt", required=True, help="reid_check 의 output.bin")
    c.set_defaults(func=cmd_compare)

    q = sub.add_parser("compare-pre", help="C++ crop 전처리 vs cv2 / PIL (R2b)")
    q.add_argument("--onnx", default="models/osnet_x1_0.onnx")
    q.add_argument("--image", required=True)
    q.add_argument("--box", default=None, help="reid_check crop 에 준 것과 같은 x,y,w,h")
    q.add_argument("--cpp-tensor", required=True, help="reid_check crop 의 tensor_out.bin")
    q.add_argument("--trt", default=None, help="(선택) reid_check crop 의 emb_out.bin")
    q.set_defaults(func=cmd_compare_pre)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()