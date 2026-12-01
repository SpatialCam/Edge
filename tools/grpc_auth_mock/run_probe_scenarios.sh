#!/bin/bash
# TLS/기기 인증 시나리오를 grpc_auth_probe + grpc_auth_mock 으로 한 번에 돌리고 기대값을 검사한다
# (노트북, 카메라·모델 불필요). 하나라도 어긋나면 종료 코드 1.
#
#   S1  TLS + 올바른 비밀번호                → Ok
#   S2  틀린 비밀번호 / 모르는 기기           → UNAUTHENTICATED → Unauthorized (보관, 인증 보류)
#   S3  본문 camera_id 불일치                → PERMISSION_DENIED → Permanent (그 레코드만 dead-letter)
#   S4  신뢰하지 않는 CA                     → UNAVAILABLE → Transient (보관)
#   S5  이름 불일치 / override 로 통과        → UNAVAILABLE / Ok (+ override 경고)
#   S6  만료 인증서                          → UNAVAILABLE → Transient
#   S7  평문 회귀 / 평문 + 비밀번호 / TLS 클라이언트 ↔ 평문 서버 / TLS 인데 비밀번호 없음(시작 거부)
#   S8  서버·프록시 상태 주입표 (UNIMPLEMENTED/INTERNAL/UNKNOWN/RESOURCE_EXHAUSTED/UNAVAILABLE/PERMISSION_DENIED/
#       UNAUTHENTICATED/DEADLINE_EXCEEDED) → 이벤트·클립 각각의 처리(보관/dead-letter)를 표로 출력 (시스템 테스트 근거)
#   S9  마커만 있는 CA: 엣지 로더는 시작 거부 / --raw-ca 로 넘기면 gRPC 자체가 내는 상태 기록
#   S10 깨진 블록이 섞인 CA: 로더는 경고 + 좋은 블록만 넘김 → 연결 Ok (gRPC 에 묶음째 넘기면 "Empty update" 로 영구 실패)
#   S11 loopback 이 아닌 주소: probe 는 --allow-remote 없이 거부, 평문 원격은 ALERT
#
# 사용: tools/grpc_auth_mock/run_probe_scenarios.sh [build-dir]   (기본 build, grpc_auth_probe 가 빌드돼 있어야 함)
#       SCEN="2 8" tools/grpc_auth_mock/run_probe_scenarios.sh    (일부만)
# 작업 폴더: ${WORK:-/tmp/sc-auth} (시험 인증서·비밀번호 파일). 인증서는 만료 1일 전이면 다시 만든다.
REPO=$(cd "$(dirname "$0")/../.." && pwd)
B=${1:-build}
W=${WORK:-/tmp/sc-auth}
MOCK=$REPO/tools/grpc_auth_mock/grpc_auth_mock.py
SECRET='Ab-_0123456789xyzXYZ_-aQ'   # 서버 발급 형식(base64url 24자)의 시험값
mkdir -p "$W"
if [ ! -f "$W/certs/ca.pem" ] || ! openssl x509 -checkend 86400 -noout -in "$W/certs/server.pem" >/dev/null 2>&1 \
   || ! openssl x509 -checkend 86400 -noout -in "$W/certs/ca.pem" >/dev/null 2>&1; then
  rm -rf "$W/certs"
  bash "$REPO/tools/grpc_auth_mock/make_test_certs.sh" "$W/certs" >/dev/null
  echo "(test certificates regenerated in $W/certs)"
fi
install -m 600 /dev/null "$W/secret" && printf '%s\n' "$SECRET" > "$W/secret"
install -m 600 /dev/null "$W/server_secret" && printf '%s\n' "$SECRET" > "$W/server_secret"
install -m 600 /dev/null "$W/wrong_secret" && printf '%s\n' 'WRONG-secret-0000000000x' > "$W/wrong_secret"
printf -- '-----BEGIN CERTIFICATE-----\nMIIBfake1\n-----END CERTIFICATE-----\n' > "$W/ca_markers_only.pem"
cat "$W/ca_markers_only.pem" "$W/certs/ca.pem" > "$W/ca_partly_broken.pem"

PASS=0; FAIL=0; TABLE=()
start_mock() {   # start_mock <logname> <args...>
  local name=$1; shift
  python3 "$MOCK" "$@" > "$W/mock_$name.log" 2>&1 &
  MOCK_PID=$!
  for _ in $(seq 100); do grep -q listening "$W/mock_$name.log" 2>/dev/null && return 0; sleep 0.1; done
  echo "mock failed to start"; cat "$W/mock_$name.log"; exit 1
}
stop_mock() { kill -INT "$MOCK_PID" 2>/dev/null; wait "$MOCK_PID" 2>/dev/null; }
mock_log() { echo "--- mock:"; grep -v listening "$W/mock_$1.log"; }

probe() {   # probe <title> <env...> -- <probe args...>   → $OUT, $RC
  local title=$1; shift
  local envs=()
  while [ $# -gt 0 ] && [ "$1" != "--" ]; do envs+=("$1"); shift; done
  [ "$1" = "--" ] && shift
  echo "=== $title"
  OUT=$(cd "$REPO/$B" && env "${envs[@]}" timeout 30 ./grpc_auth_probe "$@" 2>&1)
  RC=$?
  echo "$OUT"
  echo "exit=$RC"
}
want() {   # want <regex> — 직전 probe 출력에 있어야 함
  if grep -qE -- "$1" <<<"$OUT"; then PASS=$((PASS + 1)); else FAIL=$((FAIL + 1)); echo "  !! EXPECTED: $1"; fi
}
want_rc() {
  if [ "$RC" = "$1" ]; then PASS=$((PASS + 1)); else FAIL=$((FAIL + 1)); echo "  !! EXPECTED exit $1, got $RC"; fi
}
outcome_of() {   # outcome_of <SendMetadata|StreamVideoClip> → "Outcome [handling]"
  grep -E "^  $1 +#0 " <<<"$OUT" | sed -E 's/^ +[A-Za-z]+ +#0 ([A-Za-z]+) +[0-9.]+ ms (\[[^]]*\]).*/\1 \2/'
}

TLS_ENV=(GRPC_SERVER_ADDRESS=localhost:50443 GRPC_TLS=1 GRPC_TLS_CA_FILE=$W/certs/ca.pem
         DEVICE_SECRET_FILE=$W/secret CAMERA_ID=cam-dev-1 GRPC_TLS_SERVER_NAME=)
TLS_MOCK=(--port 50443 --camera-id cam-dev-1 --secret-file "$W/server_secret")
GOOD_CERT=(--cert "$W/certs/server.pem" --key "$W/certs/server.key")
FAILCONN='Transient +[0-9.]+ ms \[kept[^]]*\] grpc 14: failed to connect to all addresses'

for s in ${SCEN:-1 2 3 4 5 6 7 8 9 10 11}; do
case $s in
1) start_mock s1 "${TLS_MOCK[@]}" "${GOOD_CERT[@]}"
   probe "S1 TLS + correct secret" "${TLS_ENV[@]}" -- --count 3 --clip
   want_rc 0; want "SendMetadata +#0 Ok"; want "StreamVideoClip #0 Ok"
   stop_mock; mock_log s1 ;;
2) start_mock s2 "${TLS_MOCK[@]}" "${GOOD_CERT[@]}"
   probe "S2a wrong secret" "${TLS_ENV[@]}" DEVICE_SECRET_FILE="$W/wrong_secret" -- --clip
   want_rc 1; want "SendMetadata +#0 Unauthorized .*auth hold.*grpc 16"; want "StreamVideoClip #0 Unauthorized .*auth hold"
   probe "S2b unknown camera id" "${TLS_ENV[@]}" CAMERA_ID=cam-other -- --clip
   want_rc 1; want "SendMetadata +#0 Unauthorized .*grpc 16: unknown device"
   stop_mock; mock_log s2 ;;
3) start_mock s3 "${TLS_MOCK[@]}" "${GOOD_CERT[@]}"
   probe "S3 body camera_id mismatch" "${TLS_ENV[@]}" -- --clip --body-camera cam-old
   want_rc 1; want "SendMetadata +#0 Permanent .*DEAD-LETTER.*grpc 7"; want "StreamVideoClip #0 Permanent .*DEAD-LETTER.*grpc 7"
   stop_mock; mock_log s3 ;;
4) start_mock s4 "${TLS_MOCK[@]}" "${GOOD_CERT[@]}"
   probe "S4 untrusted CA (system bundle vs test CA)" "${TLS_ENV[@]}" GRPC_TLS_CA_FILE=/etc/ssl/certs/ca-certificates.crt -- --clip
   want_rc 1; want "SendMetadata +#0 $FAILCONN"; want "certificate verify failed"
   stop_mock; mock_log s4 ;;
5) start_mock s5 "${TLS_MOCK[@]}" --cert "$W/certs/wrongname.pem" --key "$W/certs/wrongname.key"
   probe "S5a hostname mismatch (cert SAN wrong.example)" "${TLS_ENV[@]}" -- --clip
   want_rc 1; want "SendMetadata +#0 $FAILCONN"
   probe "S5b same cert with GRPC_TLS_SERVER_NAME=wrong.example" "${TLS_ENV[@]}" GRPC_TLS_SERVER_NAME=wrong.example -- --clip
   want_rc 0; want "warning: GRPC_TLS_SERVER_NAME=wrong.example overrides"
   stop_mock; mock_log s5 ;;
6) start_mock s6 "${TLS_MOCK[@]}" --cert "$W/certs/expired.pem" --key "$W/certs/expired.key"
   probe "S6 expired certificate" "${TLS_ENV[@]}" -- --clip
   want_rc 1; want "SendMetadata +#0 $FAILCONN"; want "certificate verify failed"
   stop_mock; mock_log s6 ;;
7) start_mock s7 --port 50061 --plaintext --accept-any
   probe "S7a plaintext, no auth" GRPC_SERVER_ADDRESS=localhost:50061 GRPC_TLS=0 DEVICE_SECRET_FILE= CAMERA_ID=cam-dev-1 -- --count 3 --clip
   want_rc 0; want "device auth=off"
   stop_mock; mock_log s7
   start_mock s7b --port 50061 --plaintext --camera-id cam-dev-1 --secret-file "$W/server_secret"
   probe "S7b plaintext + secret (loopback)" GRPC_SERVER_ADDRESS=localhost:50061 GRPC_TLS=0 DEVICE_SECRET_FILE="$W/secret" CAMERA_ID=cam-dev-1 -- --clip
   want_rc 0; want "warning: device secret is sent in PLAINTEXT"
   probe "S7c TLS client against plaintext server" "${TLS_ENV[@]}" GRPC_SERVER_ADDRESS=localhost:50061 --
   want_rc 1; want "SendMetadata +#0 $FAILCONN"; want "wrong version number"
   probe "S7d TLS=1 without secret (refused)" GRPC_SERVER_ADDRESS=localhost:50061 GRPC_TLS=1 DEVICE_SECRET_FILE= CAMERA_ID=cam-dev-1 --
   want_rc 2; want "security setup refused: GRPC_TLS=1 but DEVICE_SECRET_FILE is not set"
   stop_mock; mock_log s7b ;;
8) for code in UNIMPLEMENTED INTERNAL UNKNOWN RESOURCE_EXHAUSTED UNAVAILABLE PERMISSION_DENIED UNAUTHENTICATED DEADLINE_EXCEEDED; do
     start_mock "s8_$code" "${TLS_MOCK[@]}" "${GOOD_CERT[@]}" --inject-status "$code"
     probe "S8 injected $code" "${TLS_ENV[@]}" -- --clip
     ev=$(outcome_of SendMetadata); cl=$(outcome_of StreamVideoClip)
     TABLE+=("$(printf '%-19s | event: %-44s | clip: %s' "$code" "$ev" "$cl")")
     case $code in
       UNAVAILABLE|RESOURCE_EXHAUSTED|DEADLINE_EXCEEDED) want "SendMetadata +#0 Transient"; want "StreamVideoClip #0 Transient" ;;
       UNAUTHENTICATED) want "SendMetadata +#0 Unauthorized"; want "StreamVideoClip #0 Unauthorized" ;;
       UNIMPLEMENTED) want "SendMetadata +#0 Permanent .*DEAD-LETTER"; want "StreamVideoClip #0 Unsupported" ;;
       # 클립만 INTERNAL → Transient (프록시 직접 오류 + RST_STREAM 이 13 으로 보이는 경로, 통합 시험 T7·T9)
       INTERNAL) want "SendMetadata +#0 Permanent .*DEAD-LETTER"; want "StreamVideoClip #0 Transient .*kept" ;;
       *) want "SendMetadata +#0 Permanent .*DEAD-LETTER"; want "StreamVideoClip #0 Permanent .*DEAD-LETTER" ;;
     esac
     stop_mock
   done ;;
9) start_mock s9 "${TLS_MOCK[@]}" "${GOOD_CERT[@]}"
   probe "S9a markers-only CA through the loader (refused)" "${TLS_ENV[@]}" GRPC_TLS_CA_FILE="$W/ca_markers_only.pem" --
   want_rc 2; want "no parsable PEM certificate"
   probe "S9b markers-only CA passed raw to gRPC (diagnostic)" "${TLS_ENV[@]}" -- --raw-ca "$W/ca_markers_only.pem"
   want_rc 1
   TABLE+=("$(printf '%-19s | event: %s' "raw markers-only CA" "$(outcome_of SendMetadata) $(grep -E '^  SendMetadata +#0' <<<"$OUT" | grep -oE 'grpc [0-9]+: .*$')")")
   stop_mock; mock_log s9 ;;
10) start_mock s10 "${TLS_MOCK[@]}" "${GOOD_CERT[@]}"
   probe "S10 partly broken CA (broken block + test CA) through the loader" "${TLS_ENV[@]}" GRPC_TLS_CA_FILE="$W/ca_partly_broken.pem" --
   # gRPC 1.30 은 깨진 블록이 섞인 묶음 전체를 거부("Empty update") → 로더가 좋은 블록만 넘기므로 연결돼야 한다
   want_rc 0; want "warning: CA bundle .*1 of 2 PEM block\(s\) do not parse -> using the 1 that do"; want "SendMetadata +#0 Ok"
   TABLE+=("$(printf '%-19s | event: %s' "partly broken CA" "$(outcome_of SendMetadata) $(grep -E '^  SendMetadata +#0' <<<"$OUT" | grep -oE 'grpc [0-9]+: .*$')")")
   stop_mock; mock_log s10 ;;
11) probe "S11a non-loopback address without --allow-remote (refused)" GRPC_SERVER_ADDRESS=192.0.2.1:50051 GRPC_TLS=0 DEVICE_SECRET_FILE= CAMERA_ID=cam-dev-1 --
   want_rc 2; want "refused: GRPC_SERVER_ADDRESS=192.0.2.1:50051 is not loopback"
   probe "S11b plaintext to a non-loopback address with --allow-remote (ALERT, unreachable)" GRPC_SERVER_ADDRESS=192.0.2.1:50051 GRPC_TLS=0 DEVICE_SECRET_FILE="$W/secret" CAMERA_ID=cam-dev-1 GRPC_RPC_TIMEOUT_MS=500 -- --allow-remote
   want "ALERT: GRPC_TLS=0 with a non-loopback server \(192.0.2.1:50051\): device secret and event data are sent in PLAINTEXT"
   want "SendMetadata +#0 Transient" ;;
esac
done

if [ ${#TABLE[@]} -gt 0 ]; then
  echo
  echo "=== status table (what the edge does with each server/proxy status)"
  printf '%s\n' "${TABLE[@]}"
fi
echo
echo "run_probe_scenarios: $PASS passed, $FAIL failed"
[ "$FAIL" -eq 0 ]
