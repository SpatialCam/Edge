#!/usr/bin/env bash
#
# Build a TensorRT FP16 engine from the YOLOv11n ONNX model.
#
# Usage:
#   ./build_trt_engine.sh                   # default paths
#   ./build_trt_engine.sh path/to.onnx      # custom ONNX
#
# Notes:
#   - TRT engines are GPU-architecture-specific. The engine produced on
#     this machine will NOT load on a different GPU (e.g. Jetson Orin Nano).
#     Each target device must run this script locally.
#   - --fp16 enables mixed FP32+FP16 precision. Pure FP32 engines build
#     faster but inference is 2-3x slower with no measurable accuracy gain
#     for YOLO-class models.
#   - --memPoolSize=workspace:1024 caps workspace at 1 GiB. MX450 only has
#     2 GiB total, so this leaves headroom. On Jetson (8 GiB), this can be
#     raised to 4096 or removed entirely.

set -euo pipefail

# --- paths ---
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
MODELS_DIR="$PROJECT_ROOT/models"

ONNX_PATH="${1:-$MODELS_DIR/yolov11n.onnx}"
ENGINE_PATH="$MODELS_DIR/yolov11n.fp16.engine"
LOG_PATH="$MODELS_DIR/yolov11n.fp16.build.log"

# --- trtexec discovery ---
TRTEXEC="${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}"
if [[ ! -x "$TRTEXEC" ]]; then
    echo "ERROR: trtexec not found at $TRTEXEC" >&2
    echo "Set TRTEXEC=... or install tensorrt package." >&2
    exit 1
fi

# --- input check ---
if [[ ! -f "$ONNX_PATH" ]]; then
    echo "ERROR: ONNX file not found: $ONNX_PATH" >&2
    echo "Run: python tools/model_export/export_yolov11.py" >&2
    exit 1
fi

echo "[build] trtexec     : $TRTEXEC"
echo "[build] ONNX input  : $ONNX_PATH"
echo "[build] engine out  : $ENGINE_PATH"
echo "[build] full log    : $LOG_PATH"
echo ""

# --- build ---
"$TRTEXEC" \
    --onnx="$ONNX_PATH" \
    --saveEngine="$ENGINE_PATH" \
    --fp16 \
    --memPoolSize=workspace:1024 \
    2>&1 | tee "$LOG_PATH"

# --- summary ---
if [[ ! -f "$ENGINE_PATH" ]]; then
    echo "ERROR: engine file was not created. See $LOG_PATH" >&2
    exit 1
fi

echo ""
echo "[build] DONE"
echo "[build] engine size : $(du -h "$ENGINE_PATH" | cut -f1)"
echo "[build] throughput  : $(grep 'Throughput:' "$LOG_PATH" | tail -1 | awk '{print $4, $5}')"
echo "[build] GPU latency : $(grep 'GPU Compute Time:' "$LOG_PATH" | tail -1 | sed 's/.*mean = //' | awk '{print $1, $2}')"