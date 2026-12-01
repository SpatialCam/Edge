#!/bin/bash
# 가구 기준 위치 보정: 검증 영상마다 edge_capture(실제 C++ 판정)를 LOG_LEVEL=debug 로 돌려 판정 줄을 모은다.
# 서버 없이(127.0.0.1:1), Redis·클립 없이, 갤러리는 임시 폴더 — 실행마다 지운다. 영상은 디코딩만 한다.
# 사용: run_place_check.sh <build dir> <로그 폴더> <영상.mp4 ...> [-- VAR=값 ...]
#   예) run_place_check.sh cmake-build-novis logs/place_check ~/…/furniture_dl/20261201/*.mp4 ~/…/test_data/dog1.mp4
#       뒤에 "-- PLACE_TAU_FRONT=0.5" 처럼 설정을 넘기면 그 값으로 돈다(보정 비교).
# 평가: place_check.py <로그 폴더> <LABELS.csv>
set -u
[ $# -ge 3 ] || { sed -n '2,7p' "$0"; exit 2; }
# 실행은 빌드 폴더 안에서 하므로(../.env) 경로는 모두 절대 경로로 바꾼다
BUILD=$(realpath "$1"); OUT=$(realpath -m "$2"); shift 2
VIDS=(); EXTRA=()
while [ $# -gt 0 ]; do
  if [ "$1" = "--" ]; then shift; EXTRA=("$@"); break; fi
  VIDS+=("$(realpath -m "$1")"); shift
done
mkdir -p "$OUT"
declare -A SEEN=()
for v in "${VIDS[@]}"; do
  [ -f "$v" ] || { echo "skip (not a file): $v"; continue; }
  b=$(basename "$v"); name=${b%.*}   # 로그 이름 = 확장자 뗀 파일 이름 (정답표 file 열과 맞춤)
  if [ -n "${SEEN[$name]:-}" ]; then echo "skip (same name as ${SEEN[$name]}): $v"; continue; fi
  SEEN[$name]=$v
  dur=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$v" | cut -d. -f1)
  t=$(( ${dur:-30} + 8 ))
  W=$(mktemp -d /tmp/sc-place-XXXXXX)
  (cd "$BUILD" && env LOG_LEVEL=debug VIDEO_SOURCE=file VIDEO_FILE="$v" GRPC_TLS=0 GRPC_SERVER_ADDRESS=127.0.0.1:1 \
      CAMERA_ID=cam-place-check EVENT_STORE_ENABLED=0 CLIP_ENABLED=0 REID_GALLERY_FILE="$W/gallery.yaml" "${EXTRA[@]}" \
      timeout -s INT "$t" ./edge_capture > "$OUT/$name.log" 2>&1)
  echo "$name exit=$? ($(grep -c 'graph: place ' "$OUT/$name.log") place lines)"
  rm -rf "$W"
done
