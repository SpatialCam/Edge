#!/usr/bin/env bash
#
# Build a TensorRT FP16 engine from the OSNet Re-ID ONNX model.
#
# Usage:
#   ./tools/model_export/build_reid_engine.sh                     # models/osnet_x1_0.onnx
#   ./tools/model_export/build_reid_engine.sh models/osnet_ain_x1_0.onnx
#
# Notes:
#   - Engine 은 GPU 아키텍처 종속. MX450 엔진은 Jetson 에서 못 씀 -> 각 기기에서 재빌드.
#   - 경로는 스크립트 위치 기준이라 CWD 와 무관 (build_depth_engine.sh 의 CWD 의존 문제 회피).
#   - 입력이 정적(1x3x256x128)이라 --minShapes/optShapes/maxShapes 불필요.
#   - workspace 1 GiB: MX450(2 GiB) 기준. 모델이 작아 Jetson 에서도 충분.
#   - FP16 정확도(특징 cosine)는 trtexec 로 안 보인다 -> R2 에서 ORT FP32 와 비교.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
MODELS_DIR="$PROJECT_ROOT/models"

ONNX_PATH="${1:-$MODELS_DIR/osnet_x1_0.onnx}"
ENGINE_PATH="${ONNX_PATH%.onnx}.fp16.engine"
LOG_PATH="${ONNX_PATH%.onnx}.fp16.build.log"

# --- trtexec discovery: 환경변수 -> Jetson/x86 기본 위치 -> PATH ---
TRTEXEC="${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}"
if [[ ! -x "$TRTEXEC" ]]; then
    if command -v trtexec >/dev/null 2>&1; then
        TRTEXEC="$(command -v trtexec)"
    else
        echo "ERROR: trtexec not found ($TRTEXEC, PATH)" >&2
        echo "Set TRTEXEC=<path>." >&2
        exit 1
    fi
fi

if [[ ! -f "$ONNX_PATH" ]]; then
    echo "ERROR: ONNX file not found: $ONNX_PATH" >&2
    echo "Run: python tools/model_export/export_reid_onnx.py --repo <deep-person-reid> --ckpt <pth>" >&2
    exit 1
fi

echo "[build] trtexec     : $TRTEXEC"
echo "[build] ONNX input  : $ONNX_PATH"
echo "[build] engine out  : $ENGINE_PATH"
echo "[build] full log    : $LOG_PATH"
echo ""

"$TRTEXEC" \
    --onnx="$ONNX_PATH" \
    --saveEngine="$ENGINE_PATH" \
    --fp16 \
    --memPoolSize=workspace:1024 \
    2>&1 | tee "$LOG_PATH"

if [[ ! -f "$ENGINE_PATH" ]]; then
    echo "ERROR: engine file was not created. See $LOG_PATH" >&2
    exit 1
fi

# trtexec 요약에는 "GPU Compute Time: min = ..., mean = ..., median = ..." 줄과
# "Total GPU Compute Time: ..." 줄이 둘 다 있다. 앞 패턴만 잡도록 ': min =' 까지 매칭.
# (build_trt_engine.sh 의 tail -1 이 Total 줄을 잡던 버그를 여기선 피함)
GPU_LINE="$(grep 'GPU Compute Time: min =' "$LOG_PATH" | tail -1 || true)"

echo ""
echo "[build] DONE"
echo "[build] engine size : $(du -h "$ENGINE_PATH" | cut -f1)"
echo "[build] throughput  : $(grep 'Throughput:' "$LOG_PATH" | tail -1 | awk '{print $4, $5}')"
echo "[build] GPU mean    : $(echo "$GPU_LINE" | sed -n 's/.*mean = \([0-9.]* ms\).*/\1/p')"
echo "[build] GPU median  : $(echo "$GPU_LINE" | sed -n 's/.*median = \([0-9.]* ms\).*/\1/p')"