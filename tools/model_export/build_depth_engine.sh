#!/bin/bash
# W4-B: Depth Anything V2 ONNX -> TensorRT FP16 engine
# W3-B (YOLO) 스크립트와 동일 구조. ONNX/engine 경로만 depth 용.
#
# 사용:
#   bash tools/model_export/build_depth_engine.sh
#
# engine 은 GPU 아키텍처 종속 -> Jetson 에선 거기서 다시 빌드해야 함 (W3 와 동일).
set -e

ONNX="models/depth_anything_v2_vits.onnx"
ENGINE="models/depth_anything_v2_vits.fp16.engine"
LOG="/tmp/trt_build_depth.log"

# trtexec 경로 (which trtexec -> /usr/bin/trtexec. 환경따라 조정)
TRTEXEC="${TRTEXEC:-/usr/bin/trtexec}"

echo "=================================================="
echo " W4-B: Depth Anything V2 -> TensorRT FP16"
echo "=================================================="

if [ ! -f "$ONNX" ]; then
  echo "[ERROR] ONNX 없음: $ONNX (W4-A 먼저)"; exit 1
fi
if [ ! -x "$TRTEXEC" ] && ! command -v trtexec >/dev/null 2>&1; then
  echo "[ERROR] trtexec 못 찾음: $TRTEXEC"
  echo "        TRTEXEC=<경로> 로 지정하거나 PATH 에 추가."; exit 1
fi

echo "[*] ONNX  : $ONNX ($(du -h "$ONNX" | cut -f1))"
echo "[*] ENGINE: $ENGINE"
echo "[*] 입력 shape 는 ONNX 에 정적(1x3x518x518)으로 박혀있어 shape 인자 불필요"
echo ""

# ---- FP16 변환 ----
# 입력이 정적이라 --minShapes/optShapes/maxShapes 불필요 (W3 와 동일)
"$TRTEXEC" \
  --onnx="$ONNX" \
  --saveEngine="$ENGINE" \
  --fp16 \
  --memPoolSize=workspace:2048 \
  2>&1 | tee "$LOG"

echo ""
if [ -f "$ENGINE" ]; then
  echo "[OK] engine 생성: $ENGINE ($(du -h "$ENGINE" | cut -f1))"
  echo ""
  echo "[*] 성능 요약 (로그에서):"
  grep -E "Throughput|Latency|GPU Compute Time" "$LOG" | tail -6 || true
  echo ""
  echo "=================================================="
  echo " W4-B 완료. 다음: W4-C (TrtDepthEngine 구현)"
  echo "=================================================="
else
  echo "[FAIL] engine 생성 안 됨. 로그 마지막 30줄:"
  tail -30 "$LOG"
  exit 1
fi