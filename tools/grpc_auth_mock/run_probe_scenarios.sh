#!/bin/bash
# TLS/기기 인증 시나리오를 grpc_auth_probe + grpc_auth_mock 으로 한 번에 돌린다 (노트북, 카메라·모델 불필요).
#
#   S1 TLS + 올바른 비밀번호          → Ok
#   S2 틀린 비밀번호 / 모르는 기기      → UNAUTHENTICATED → Unauthorized (보관 대상)
#   S3 본문 camera_id 불일치           → PERMISSION_DENIED → Permanent (그 레코드만)
#   S4 신뢰하지 않는 CA                → UNAVAILABLE → Transient (+ gRPC 의 "Handshake failed" 줄)
#   S5 이름 불일치 / override 로 통과   → UNAVAILABLE / Ok
#   S6 만료 인증서                     → UNAVAILABLE → Transient
#   S7 평문 회귀 / 평문 + 비밀번호 / TLS 클라이언트 ↔ 평문 서버 / TLS 인데 비밀번호 없음(시작 거부)
#
# 사용: tools/grpc_auth_mock/run_probe_scenarios.sh [build-dir]   (기본 build, grpc_auth_probe 가 빌드돼 있어야 함)
#       SCEN="2 3" tools/grpc_auth_mock/run_probe_scenarios.sh    (일부만)
# 작업 폴더: ${WORK:-/tmp/sc-auth} (시험 인증서·비밀번호 파일)
REPO=$(cd "$(dirname "$0")/../.." && pwd)
B=${1:-build}
W=${WORK:-/tmp/sc-auth}
MOCK=$REPO/tools/grpc_auth_mock/grpc_auth_mock.py
SECRET='Ab-_0123456789xyzXYZ_-aQ'   # 서버 발급 형식(base64url 24자)의 시험값
mkdir -p "$W"
[ -f "$W/certs/ca.pem" ] || bash "$REPO/tools/grpc_auth_mock/make_test_certs.sh" "$W/certs"
install -m 600 /dev/null "$W/secret" && printf '%s\n' "$SECRET" > "$W/secret"
install -m 600 /dev/null "$W/server_secret" && printf '%s\n' "$SECRET" > "$W/server_secret"
install -m 600 /dev/null "$W/wrong_secret" && printf '%s\n' 'WRONG-secret-0000000000x' > "$W/wrong_secret"

start_mock() {   # start_mock <logname> <args...>
  local name=$1; shift
  python3 "$MOCK" "$@" > "$W/mock_$name.log" 2>&1 &
  MOCK_PID=$!
  for _ in $(seq 100); do grep -q listening "$W/mock_$name.log" 2>/dev/null && return 0; sleep 0.1; done
  echo "mock failed to start"; cat "$W/mock_$name.log"; return 1
}
stop_mock() { kill -INT "$MOCK_PID" 2>/dev/null; wait "$MOCK_PID" 2>/dev/null; }
mock_log() { echo "--- mock:"; grep -v listening "$W/mock_$1.log"; }

probe() {   # probe <title> <env...> -- <probe args...>
  local title=$1; shift
  local envs=()
  while [ $# -gt 0 ] && [ "$1" != "--" ]; do envs+=("$1"); shift; done
  [ "$1" = "--" ] && shift
  echo "=== $title"
  (cd "$REPO/$B" && env "${envs[@]}" timeout 30 ./grpc_auth_probe "$@" 2>&1; echo "exit=$?")
}

TLS_ENV=(GRPC_SERVER_ADDRESS=localhost:50443 GRPC_TLS=1 GRPC_TLS_CA_FILE=$W/certs/ca.pem
         DEVICE_SECRET_FILE=$W/secret CAMERA_ID=cam-dev-1 GRPC_TLS_SERVER_NAME=)
TLS_MOCK=(--port 50443 --camera-id cam-dev-1 --secret-file "$W/server_secret")

for s in ${SCEN:-1 2 3 4 5 6 7}; do
case $s in
1) start_mock s1 "${TLS_MOCK[@]}" --cert "$W/certs/server.pem" --key "$W/certs/server.key"
   probe "S1 TLS + correct secret" "${TLS_ENV[@]}" -- --count 3
   stop_mock; mock_log s1 ;;
2) start_mock s2 "${TLS_MOCK[@]}" --cert "$W/certs/server.pem" --key "$W/certs/server.key"
   probe "S2a wrong secret" "${TLS_ENV[@]}" DEVICE_SECRET_FILE="$W/wrong_secret" -- --count 1
   probe "S2b unknown camera id" "${TLS_ENV[@]}" CAMERA_ID=cam-other -- --count 1
   stop_mock; mock_log s2 ;;
3) start_mock s3 "${TLS_MOCK[@]}" --cert "$W/certs/server.pem" --key "$W/certs/server.key"
   probe "S3 body camera_id mismatch" "${TLS_ENV[@]}" -- --count 1 --body-camera cam-old
   stop_mock; mock_log s3 ;;
4) start_mock s4 "${TLS_MOCK[@]}" --cert "$W/certs/server.pem" --key "$W/certs/server.key"
   probe "S4 untrusted CA (system bundle vs test CA)" "${TLS_ENV[@]}" GRPC_TLS_CA_FILE=/etc/ssl/certs/ca-certificates.crt -- --count 1
   stop_mock; mock_log s4 ;;
5) start_mock s5 "${TLS_MOCK[@]}" --cert "$W/certs/wrongname.pem" --key "$W/certs/wrongname.key"
   probe "S5a hostname mismatch (cert SAN wrong.example)" "${TLS_ENV[@]}" -- --count 1
   probe "S5b same cert with GRPC_TLS_SERVER_NAME=wrong.example" "${TLS_ENV[@]}" GRPC_TLS_SERVER_NAME=wrong.example -- --count 1
   stop_mock; mock_log s5 ;;
6) start_mock s6 "${TLS_MOCK[@]}" --cert "$W/certs/expired.pem" --key "$W/certs/expired.key"
   probe "S6 expired certificate" "${TLS_ENV[@]}" -- --count 1
   stop_mock; mock_log s6 ;;
7) start_mock s7 --port 50061 --plaintext --accept-any
   probe "S7a plaintext, no auth" GRPC_SERVER_ADDRESS=localhost:50061 GRPC_TLS=0 DEVICE_SECRET_FILE= CAMERA_ID=cam-dev-1 -- --count 3
   stop_mock; mock_log s7
   start_mock s7b --port 50061 --plaintext --camera-id cam-dev-1 --secret-file "$W/server_secret"
   probe "S7b plaintext + secret" GRPC_SERVER_ADDRESS=localhost:50061 GRPC_TLS=0 DEVICE_SECRET_FILE="$W/secret" CAMERA_ID=cam-dev-1 -- --count 1
   probe "S7c TLS client against plaintext server" "${TLS_ENV[@]}" GRPC_SERVER_ADDRESS=localhost:50061 -- --count 1
   probe "S7d TLS=1 without secret (refused)" GRPC_SERVER_ADDRESS=localhost:50061 GRPC_TLS=1 DEVICE_SECRET_FILE= CAMERA_ID=cam-dev-1 -- --count 1
   stop_mock; mock_log s7b ;;
esac
done
