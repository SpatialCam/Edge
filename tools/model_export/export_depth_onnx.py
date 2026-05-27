#!/usr/bin/env python3
"""
W4-A: Depth Anything V2 (Small / vits) -> ONNX export

- 입력 고정: 1 x 3 x 518 x 518  (정적 shape, TRT 정적 엔진용)
- 출력: 1 x 518 x 518 depth map (inverse depth: 값이 클수록 가까움)
- dynamic_axes 없음 (W3 YOLO의 dynamic=False 와 동일한 결정)

전제:
  - Depth-Anything-V2 레포가 clone 되어 있고 PYTHONPATH 또는 sys.path 에 있음
  - 체크포인트(depth_anything_v2_vits.pth)가 --ckpt 경로에 있음
"""
import argparse
import os
import sys

import torch

# ---- Small(vits) 전용 config. encoder 마다 다르므로 절대 섞지 말 것. ----
# Large 는 features=256, out_channels=[256,512,1024,1024] 이지만 우리는 Small.
MODEL_CONFIG = {
    "encoder": "vits",
    "features": 64,
    "out_channels": [48, 96, 192, 384],
}

INPUT_SIZE = 518  # 14 x 37. DINOv2 패치(14)의 배수여야 함.


def build_model(repo_dir: str, ckpt_path: str, device: str):
    # 레포의 모델 정의를 import 하기 위해 경로 추가
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)

    try:
        from depth_anything_v2.dpt import DepthAnythingV2
    except ImportError as e:
        print(f"[ERROR] depth_anything_v2 import 실패: {e}", file=sys.stderr)
        print(f"        --repo 경로가 맞는지 확인: {repo_dir}", file=sys.stderr)
        sys.exit(1)

    model = DepthAnythingV2(**MODEL_CONFIG)
    state = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state)
    model.eval().to(device)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="Depth-Anything-V2 레포 clone 경로")
    ap.add_argument("--ckpt", required=True, help="depth_anything_v2_vits.pth 경로")
    ap.add_argument("--out", default="models/depth_anything_v2_vits.onnx")
    ap.add_argument("--opset", type=int, default=18)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[*] device       : {device}")
    print(f"[*] encoder      : {MODEL_CONFIG['encoder']} (Small)")
    print(f"[*] input size   : {INPUT_SIZE}x{INPUT_SIZE} (static)")
    print(f"[*] opset        : {args.opset}")

    model = build_model(args.repo, args.ckpt, device)
    print("[*] state_dict 로드 완료")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    dummy = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE, device=device)

    # 출력이 [1, H, W] 인지 [1, 1, H, W] 인지 확인 (버전마다 다를 수 있음)
    with torch.no_grad():
        ref = model(dummy)
    print(f"[*] forward 출력 shape: {tuple(ref.shape)}")

    torch.onnx.export(
        model,
        dummy,
        args.out,
        input_names=["input"],
        output_names=["depth"],
        opset_version=args.opset,
        dynamic_axes=None,          # 정적! 항상 518x518
        do_constant_folding=True,
        dynamo=False,               # 레거시 exporter 강제: weight 를 단일 .onnx 에 내장
    )
    size_mb = os.path.getsize(args.out) / 1e6
    print(f"[OK] ONNX 저장: {args.out} ({size_mb:.1f} MB)")
    if size_mb < 20:
        print(f"[FAIL] {size_mb:.1f}MB 는 비정상(weight 누락 의심). "
              f"opset 다운컨버트 실패 가능성 -> --opset 18 확인.", file=sys.stderr)
        sys.exit(1)
    print("[*] 다음: verify_depth_onnx.py 로 shape 검증 -> W4-B (trtexec)")


if __name__ == "__main__":
    main()