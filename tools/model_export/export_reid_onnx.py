#!/usr/bin/env python3
"""
R1: OSNet (person Re-ID) -> ONNX export

- 입력 고정: 1 x 3 x 256 x 128 (H x W, 정적 shape, TRT 정적 엔진용)
  레이아웃 NCHW FP32, RGB, ImageNet mean/std 정규화된 값.
  정규화는 ONNX 밖(C++ 전처리 커널)에서 한다 — Depth 와 같은 방식.
- 출력: 1 x 512 임베딩 (L2 정규화 안 함 — 호스트에서 한다, 아래 설계 메모)
- dynamic_axes 없음 (YOLO / Depth 와 동일한 결정, IInferenceEngine 정적 shape 계약)

전제:
  - deep-person-reid (torchreid) 레포가 clone 되어 있음 (--repo).
    pip 설치는 하지 않는다: 패키지 __init__ 이 data/engine 등 무거운 의존성을
    끌고 오므로, 모델 정의 파일(osnet.py / osnet_ain.py)만 경로로 직접 로드한다.
    두 파일은 torch 외 import 가 없다(gdown 은 pretrained=True 일 때만 lazy import).
  - Re-ID 학습된 체크포인트(.pth / .pth.tar)가 --ckpt 경로에 있음.
    ImageNet 사전학습 가중치는 Re-ID 학습이 안 된 것이라 쓰면 안 된다.

설계 메모:
  - eval 모드 OSNet.forward 는 classifier 를 건너뛰고 512-d 특징 v 를 반환한다.
    따라서 classifier 가중치는 필요 없고, 학습 데이터셋마다 num_classes 가
    다르므로(Market 751 / MSMT17 1041 ...) 로드 시 classifier.* 키를 버린다.
  - L2 정규화를 그래프에 넣지 않는 이유: TRT FP16 에서 sum(x^2) 가 fp16 범위
    (65504)를 넘을 위험이 있고, 매칭은 어차피 호스트(갤러리 비교)에서 하므로
    512 float 정규화 비용은 무시 가능. 원시 norm 을 품질 지표로 남겨두는 이점도 있다.
  - 가중치 부분 로드 방지: classifier 외 missing key 가 하나라도 있으면 실패.
    (조용히 랜덤 가중치가 섞이면 특징이 쓰레기가 되는데 shape 검증으로는 안 잡힘)
"""
import argparse
import importlib.util
import os
import sys
from pathlib import Path

import torch

INPUT_H = 256
INPUT_W = 128
FEATURE_DIM = 512

# arch 이름 -> 정의 파일 (torchreid/models/ 아래)
ARCH_FILES = {
    "osnet_x1_0": "osnet.py",
    "osnet_ain_x1_0": "osnet_ain.py",
}


def load_arch_module(repo_dir: str, arch: str):
    path = Path(repo_dir) / "torchreid" / "models" / ARCH_FILES[arch]
    if not path.is_file():
        print(f"[ERROR] 모델 정의 파일 없음: {path}", file=sys.stderr)
        print("        --repo 가 deep-person-reid clone 루트인지 확인.", file=sys.stderr)
        sys.exit(1)
    spec = importlib.util.spec_from_file_location(f"reid_{arch}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_state_dict(ckpt_path: str):
    # torch>=2.6 은 weights_only=True 기본. model zoo 파일 중 epoch/optimizer 등
    # 파이썬 객체가 섞인 것은 이게 실패한다 -> 공식 배포 파일에 한해 False 로 재시도.
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except Exception as e:
        print(f"[WARN] weights_only 로드 실패({type(e).__name__}) -> 전체 pickle 로 재시도.")
        print("       신뢰할 수 있는 출처(torchreid model zoo)의 파일만 이렇게 로드할 것.")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    cleaned = {}
    for k, v in state.items():
        if k.startswith("module."):      # DataParallel 학습 흔적
            k = k[len("module."):]
        if k.startswith("classifier."):  # 데이터셋별 num_classes -> 버림
            continue
        cleaned[k] = v
    return cleaned


def build_model(repo_dir: str, arch: str, ckpt_path, device: str):
    mod = load_arch_module(repo_dir, arch)
    # num_classes 는 classifier 크기에만 쓰이고 eval forward 에선 안 쓰임.
    model = getattr(mod, arch)(num_classes=1, pretrained=False, loss="softmax")

    if ckpt_path is None:
        print("[WARN] --random-init: 가중치 없이 export. 그래프/shape 점검 전용, 배포 금지.")
    else:
        state = load_state_dict(ckpt_path)
        # strict=False 여도 shape 불일치(arch 혼동)는 RuntimeError -> 같은 안내로 실패
        try:
            result = model.load_state_dict(state, strict=False)
        except RuntimeError as e:
            print(f"[FAIL] 체크포인트-arch 불일치: {str(e).splitlines()[0]}", file=sys.stderr)
            print("       arch 와 체크포인트가 안 맞음. --arch 확인.", file=sys.stderr)
            sys.exit(1)
        missing = [k for k in result.missing_keys if not k.startswith("classifier.")]
        if missing:
            print(f"[FAIL] 누락된 가중치 {len(missing)}개 (예: {missing[:3]})", file=sys.stderr)
            print("       arch 와 체크포인트가 안 맞음. --arch 확인.", file=sys.stderr)
            sys.exit(1)
        if result.unexpected_keys:
            print(f"[WARN] 체크포인트에만 있는 키 {len(result.unexpected_keys)}개 무시: "
                  f"{result.unexpected_keys[:3]}")
        print(f"[*] 가중치 로드: {len(state)} 텐서")

    model.eval().to(device)
    return model


def compare_with_ort(onnx_path: str, model, device: str) -> bool:
    try:
        import numpy as np
        import onnxruntime as ort
    except ImportError:
        print("[WARN] onnxruntime 없음 -> torch/ORT 수치 비교 생략")
        return True

    x = torch.randn(1, 3, INPUT_H, INPUT_W)
    with torch.no_grad():
        ref = model(x.to(device)).cpu().numpy()
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    out = sess.run(None, {sess.get_inputs()[0].name: x.numpy()})[0]

    max_abs = float(np.abs(ref - out).max())
    cos = float((ref * out).sum() / (np.linalg.norm(ref) * np.linalg.norm(out) + 1e-12))
    print(f"[*] torch vs ORT : max|diff|={max_abs:.2e}, cosine={cos:.6f}, "
          f"norm={np.linalg.norm(out):.3f}")
    # 매칭은 cosine 으로 하므로 cosine 이 기준. 0.9999 미만이면 export 가 그래프를 바꾼 것.
    return cos >= 0.9999


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="deep-person-reid 레포 clone 경로")
    ap.add_argument("--arch", default="osnet_x1_0", choices=sorted(ARCH_FILES))
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--ckpt", help="Re-ID 학습 체크포인트 (.pth / .pth.tar)")
    g.add_argument("--random-init", action="store_true",
                   help="가중치 없이 export (파이프라인 점검 전용)")
    ap.add_argument("--out", default=None, help="기본: models/<arch>.onnx")
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    out = args.out or f"models/{args.arch}.onnx"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[*] device       : {device}")
    print(f"[*] arch         : {args.arch}")
    print(f"[*] input size   : {INPUT_H}x{INPUT_W} (HxW, static)")
    print(f"[*] opset        : {args.opset}")

    model = build_model(args.repo, args.arch, None if args.random_init else args.ckpt, device)

    dummy = torch.randn(1, 3, INPUT_H, INPUT_W, device=device)
    with torch.no_grad():
        ref = model(dummy)
    print(f"[*] forward 출력 shape: {tuple(ref.shape)}")
    if tuple(ref.shape) != (1, FEATURE_DIM):
        print(f"[FAIL] 출력이 (1, {FEATURE_DIM}) 아님 -> eval 모드/arch 확인", file=sys.stderr)
        sys.exit(1)

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        out,
        input_names=["input"],
        output_names=["embedding"],
        opset_version=args.opset,
        dynamic_axes=None,          # 정적! 항상 1x3x256x128
        do_constant_folding=True,
        dynamo=False,               # 레거시 exporter: weight 를 단일 .onnx 에 내장 (W4 교훈)
    )
    size_mb = os.path.getsize(out) / 1e6
    print(f"[OK] ONNX 저장: {out} ({size_mb:.1f} MB)")
    # OSNet x1.0 ~2.2M params -> FP32 ~9MB. 3MB 미만이면 weight 가 안 박힌 것.
    if size_mb < 3:
        print(f"[FAIL] {size_mb:.1f}MB 는 비정상(weight 누락 의심)", file=sys.stderr)
        sys.exit(1)

    if not compare_with_ort(out, model, device):
        print("[FAIL] torch/ORT 출력 불일치", file=sys.stderr)
        sys.exit(1)
    print("[*] 다음: verify_reid_onnx.py -> build_reid_engine.sh")


if __name__ == "__main__":
    main()