#!/usr/bin/env bash
# MJPEG 디코드 경로 비교 (Jetson). 각 경로를 900 프레임(=30 s @30fps) 돌려 fps·CPU·HW 엔진 사용을 기록.
# 끝 형식은 추론 분기 appsink 와 같은 BGR 1280x720 — 실제로 우리가 치를 비용까지 포함.
# 사용: ./bench_mjpeg.sh [/dev/video0]   결과: bench_out/<경로>.{time,tegra,log}
set -u
DEV=${1:-/dev/video0}
N=900
OUT=bench_out; mkdir -p "$OUT"

SRC="v4l2src device=$DEV num-buffers=$N ! image/jpeg,width=1280,height=720,framerate=30/1 ! jpegparse"
SINK="video/x-raw,format=BGR,width=1280,height=720 ! fakesink sync=false"

declare -A P
P[A_nvv4l2dec]="$SRC ! nvv4l2decoder mjpeg=1 ! nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! $SINK"
P[B_nvjpegdec]="$SRC ! nvjpegdec ! videoconvert ! $SINK"
P[C_jpegdec]="$SRC ! jpegdec ! videoconvert ! $SINK"
# A 에서 BGRx->BGR(CPU) 비용만 분리: 같은 HW 디코드, 끝을 BGRx 로
P[A0_nvv4l2dec_bgrx]="$SRC ! nvv4l2decoder mjpeg=1 ! nvvidconv ! video/x-raw,format=BGRx ! fakesink sync=false"

{ echo "== env"; cat /etc/nv_tegra_release | head -1; sudo -n nvpmodel -q 2>/dev/null || echo "(nvpmodel -q: sudo 필요)"; nproc; } | tee "$OUT/env.txt"

for k in A0_nvv4l2dec_bgrx A_nvv4l2dec B_nvjpegdec C_jpegdec; do
  echo "== $k"
  tegrastats --interval 500 --logfile "$OUT/$k.tegra" & TP=$!
  # bash 내장 time: real/user/sys(자식 포함). GNU time(/usr/bin/time) 패키지에 의존하지 않음.
  TIMEFORMAT="wall=%R user=%U sys=%S"
  { time gst-launch-1.0 -q ${P[$k]} >"$OUT/$k.log" 2>&1 ; rc=$? ; } 2>"$OUT/$k.time"
  kill $TP 2>/dev/null; wait $TP 2>/dev/null
  read -r wall user sys < <(sed 's/[a-z]*=//g' "$OUT/$k.time")
  # fps = 프레임/벽시계, cpu% = (user+sys)/wall (100% = 코어 1개, 6코어 = 600%)
  stats=$(awk -v n=$N -v w="$wall" -v u="$user" -v s="$sys" \
          'BEGIN{ if (w>0) printf "fps=%.1f cpu=%.0f%%", n/w, (u+s)/w*100; else print "fps=? cpu=?" }')
  echo "rc=$rc $stats ($(cat "$OUT/$k.time"))"
  # HW 엔진이 켜졌는지: tegrastats 의 NVDEC / NVJPG 필드(없으면 빈 줄)
  grep -oE '(NVDEC|NVJPG[0-9]?) [^ ]+' "$OUT/$k.tegra" | sort | uniq -c | head -4
  [ $rc -ne 0 ] && tail -5 "$OUT/$k.log"
  sleep 2   # 장치 해제 여유
done