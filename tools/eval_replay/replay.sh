#!/usr/bin/env bash
# 6-4 평가 재생 (Jetson). 재생 목록의 영상을 순서대로 edge_capture 에 파일 입력으로 넣고, 끝에 "비우기 실행"을 한다.
# 이 스크립트는 레포 그대로(수정 없이) 실행한다:   bash tools/eval_replay/replay.sh --playlist ... --tag ...
#
# 왜 PIPELINE_STR 을 비우나: PIPELINE_STR 로 파일을 재생하면 파일 끝(EOS)을 "입력 끊김"으로 보고 파이프라인을 다시
# 띄워 같은 영상을 반복 재생한다(새 event_id 로 중복). VIDEO_SOURCE=file 경로만 파일 끝에서 정상 종료한다
# (src/main.cpp "input: end of file -> shutting down"). .env 는 이미 있는 환경변수를 덮지 않으므로 빈 PIPELINE_STR= 가 이긴다.
#
# 필수 env (값은 스크립트에 쓰지 않는다 — 평가 서버·카메라는 서버 세션과 정한다):
#   CAMERA_ID             서버가 출고한 평가 카메라 id
#   GRPC_SERVER_ADDRESS   host:port
#   GRPC_TLS              1(평가 서버 = EC2, 사전 점검이 openssl 로 인증서·이름·ALPN h2·만료 확인) | 0(평문, 개발용)
#                         (GRPC_TLS_CA_FILE·GRPC_TLS_SERVER_NAME 은 엣지와 같은 뜻으로 그대로 따른다)
#   DEVICE_SECRET_FILE    기기 비밀번호 파일(권한 600/400 — group/other 비트가 있으면 edge_capture 가 시작 거부)
#   EXPECT_HEAD           동결 커밋 해시(앞부분 7자 이상). 확인을 건너뛰려면 ALLOW_ANY_HEAD=1 (리허설용)
# 선택 env:
#   REID_GALLERY_FILE (기본 <eval-dir>/gallery.yaml — 세션 사이에 유지), CLIP_SPOOL_DIR (기본 <eval-dir>/spool),
#   MANIFEST (기본 <eval-dir>/videos/MANIFEST.sha256 — intake.sh 출력, 옆의 DURATIONS.tsv 도 읽음), LOG_LEVEL (기본 debug), REDIS_HOST/REDIS_PORT,
#   MIN_TAIL_SEC (기본 20), ALLOW_SHORT_TAIL=1, SKIP_NTP_CHECK=1, SKIP_REDIS_CHECK=1 (리허설용 — 평가 재생에서는 쓰지 말 것)
#
# 이벤트 보관(빌드에 따라 다름 — <build-dir>/CMakeCache.txt 의 USE_REDIS 로 판단):
#   USE_REDIS=ON : 종료 때 큐에 남은 이벤트를 Redis 에 넣고 다음 실행이 보낸다. 사전 점검 = Redis PING(bash /dev/tcp,
#                  redis-cli 불필요), 비우기 실행 뒤 store_pending=0 확인.
#   USE_REDIS=OFF: 메모리 보관만(12-02 기준 Jetson build-jetson). 종료 중엔 수용만 하고 보내지 않으므로 파일 끝에서
#                  닫힌 이벤트(열린 episode 의 Ended)는 사라진다. → 영상 끝에 검은 화면 ≥ MIN_TAIL_SEC 초가 있어야 한다
#                  (트랙 소멸 2 s + F2 보류 10 s 안에 Ended 가 재생 중에 나가 서버로 전송됨). intake.sh --pad-tail 25 가 넣고
#                  DURATIONS.tsv 3열에 적는다 — 사전 점검이 그 값을 확인. 실행마다 "lost at shutdown" 수를 기록한다.
#   클립 스풀은 디스크(CLIP_SPOOL_DIR)라 두 경우 모두 다음 실행·비우기 실행이 올린다.
#
# 인자:
#   --playlist FILE   한 줄에 영상 경로 하나(# 주석·빈 줄 무시). 순서대로 재생
#   --tag NAME        세션 이름([A-Za-z0-9_-], 예: morning1)
#   --start-at HH:MM  오늘 그 시각까지 기다렸다가 시작(지난 시각이면 거부). 생략 = 바로
#   --gap SEC         영상 사이 쉼(기본 20)          --drain SEC  비우기 실행 길이(기본 90, 0 = 안 함)
#   --extra SEC       timeout = 영상 길이 + 이 값(기본 120, 안전장치 — 정상은 파일 끝에서 스스로 종료)
#   --build-dir DIR   기본 ~/Edge/build-jetson        --eval-dir DIR 기본 ~/eval64
#   --dry-run         사전 점검과 실행할 명령만 출력
#
# SSH 가 끊겨도 계속되게 (Jetson 에 tmux 없음 — 12-02 확인):
#   cd ~/Edge/build-jetson && CAMERA_ID=… GRPC_SERVER_ADDRESS=… GRPC_TLS=1 DEVICE_SECRET_FILE=… EXPECT_HEAD=… \
#     nohup setsid bash ~/Edge/tools/eval_replay/replay.sh --playlist … --tag … [--start-at HH:MM] \
#     > ~/eval64/nohup_<tag>.out 2>&1 < /dev/null &
#   진행 확인: tail -f ~/eval64/nohup_<tag>.out   중단: pkill -INT -f eval_replay/replay.sh; pkill -INT -x edge_capture
#   (tmux 가 있으면: tmux new -d -s eval '<위 env> bash ~/Edge/tools/eval_replay/replay.sh …')
#
# 출력: <eval-dir>/runs/<tag>_<시각>/  runs.tsv, <run_id>.log(첫 줄 T0_SCRIPT=…), drain.log, gallery_before.yaml, summary.csv
set -uo pipefail

die() { echo "replay: $*" >&2; exit 2; }
warn() { echo "replay: WARN $*" >&2; }

PLAYLIST="" TAG="" START_AT="" GAP=20 DRAIN=90 EXTRA=120 DRY=0
BUILD_DIR="$HOME/Edge/build-jetson" EVAL_DIR="$HOME/eval64"
while [ $# -gt 0 ]; do
    case "$1" in
        --playlist) PLAYLIST="${2:-}"; shift 2 ;;
        --tag) TAG="${2:-}"; shift 2 ;;
        --start-at) START_AT="${2:-}"; shift 2 ;;
        --gap) GAP="${2:-}"; shift 2 ;;
        --drain) DRAIN="${2:-}"; shift 2 ;;
        --extra) EXTRA="${2:-}"; shift 2 ;;
        --build-dir) BUILD_DIR="${2:-}"; shift 2 ;;
        --eval-dir) EVAL_DIR="${2:-}"; shift 2 ;;
        --dry-run) DRY=1; shift ;;
        -h|--help) sed -n '2,33p' "$0"; exit 0 ;;
        *) die "unknown argument: $1 (see --help)" ;;
    esac
done

[ -n "$PLAYLIST" ] && [ -f "$PLAYLIST" ] || die "--playlist FILE required"
[[ "$TAG" =~ ^[A-Za-z0-9_-]{1,40}$ ]] || die "--tag NAME required ([A-Za-z0-9_-], <= 40)"
for n in "$GAP" "$DRAIN" "$EXTRA"; do [[ "$n" =~ ^[0-9]+$ ]] || die "--gap/--drain/--extra must be integers"; done
: "${CAMERA_ID:?CAMERA_ID env required}"
: "${GRPC_SERVER_ADDRESS:?GRPC_SERVER_ADDRESS env required}"
: "${GRPC_TLS:?GRPC_TLS env required (0|1)}"
: "${DEVICE_SECRET_FILE:?DEVICE_SECRET_FILE env required}"
[[ "$GRPC_TLS" =~ ^[01]$ ]] || die "GRPC_TLS must be 0 or 1"

REID_GALLERY_FILE="${REID_GALLERY_FILE:-$EVAL_DIR/gallery.yaml}"
CLIP_SPOOL_DIR="${CLIP_SPOOL_DIR:-$EVAL_DIR/spool}"
MANIFEST="${MANIFEST:-$EVAL_DIR/videos/MANIFEST.sha256}"
LOG_LEVEL="${LOG_LEVEL:-debug}"
REPO_DIR="$(cd "$BUILD_DIR/.." 2>/dev/null && pwd)" || die "build dir not found: $BUILD_DIR"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---------- 영상 길이 (ffprobe, 없으면 gst-discoverer, 없으면 DURATIONS.tsv) ----------
duration_of() {
    local f="$1" d=""
    if command -v ffprobe >/dev/null 2>&1; then
        d=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$f" 2>/dev/null)
    elif command -v gst-discoverer-1.0 >/dev/null 2>&1; then
        # "Duration: 0:00:28.680000000"
        d=$(gst-discoverer-1.0 "file://$(realpath -- "$f")" 2>/dev/null |
            awk '/Duration:/{split($2,a,":"); printf "%.3f", a[1]*3600 + a[2]*60 + a[3]; exit}')
    fi
    # 둘 다 없으면 intake.sh 가 MANIFEST 옆에 만든 DURATIONS.tsv (이름 TAB 초)
    local dt; dt="$(dirname -- "$MANIFEST")/DURATIONS.tsv"
    if ! [[ "$d" =~ ^[0-9]+(\.[0-9]+)?$ ]] && [ -f "$dt" ]; then
        d=$(awk -F'\t' -v b="$(basename -- "$f")" '$1 == b {print $2; exit}' "$dt")
    fi
    [[ "$d" =~ ^[0-9]+(\.[0-9]+)?$ ]] && echo "$d"
}

# ---------- 사전 점검 ----------
echo "replay: preflight"
fail=0
check() { if eval "$2"; then echo "  ok   $1"; else echo "  FAIL $1"; fail=1; fi; }

HEAD_FULL=$(git -C "$REPO_DIR" rev-parse HEAD 2>/dev/null) || die "not a git checkout: $REPO_DIR"
HEAD_SHORT=${HEAD_FULL:0:7}
if [ "${ALLOW_ANY_HEAD:-0}" = 1 ]; then
    warn "ALLOW_ANY_HEAD=1 -> HEAD $HEAD_SHORT not checked (rehearsal only)"
else
    : "${EXPECT_HEAD:?EXPECT_HEAD env required (frozen commit), or ALLOW_ANY_HEAD=1 for a rehearsal}"
    [ ${#EXPECT_HEAD} -ge 7 ] || die "EXPECT_HEAD must be >= 7 hex chars"
    check "HEAD $HEAD_SHORT = EXPECT_HEAD $EXPECT_HEAD" '[[ "$HEAD_FULL" == "$EXPECT_HEAD"* ]]'
fi
# 추적 파일 변경 없음(Jetson 에서는 pull 만). 빌드 폴더 같은 추적 안 되는 파일은 보지 않는다.
check "tracked files unmodified" '[ -z "$(git -C "$REPO_DIR" status --porcelain --untracked-files=no)" ]'
check "edge_capture built" '[ -x "$BUILD_DIR/edge_capture" ]'
check "no other edge_capture running" '! pgrep -x edge_capture >/dev/null'
if [ "${SKIP_NTP_CHECK:-0}" = 1 ]; then warn "SKIP_NTP_CHECK=1 (wall_time/hour depends on the clock)"; else
    check "clock NTP-synchronized" '[ "$(timedatectl show -p NTPSynchronized --value 2>/dev/null)" = yes ]'
fi
# 이벤트 보관 방식 = 빌드 옵션 (위 설명). CMakeCache 가 없으면 메모리 보관으로 보고 같은 규칙(검은 꼬리)을 적용한다.
if grep -q '^USE_REDIS:BOOL=ON' "$BUILD_DIR/CMakeCache.txt" 2>/dev/null; then STORE_BUILD=redis; else STORE_BUILD=memory; fi
echo "  info event store build: $STORE_BUILD"
redis_ping() {   # redis-cli 없이 RESP PING → +PONG (엣지는 Redis 비밀번호를 쓰지 않음)
    timeout 3 bash -c 'exec 3<>/dev/tcp/"$1"/"$2" && printf "PING\r\n" >&3 && IFS= read -r -t 2 l <&3 && [ "${l%$'"'"'\r'"'"'}" = "+PONG" ]' \
        _ "${REDIS_HOST:-127.0.0.1}" "${REDIS_PORT:-6379}" 2>/dev/null
}
if [ "$STORE_BUILD" = redis ]; then
    if [ "${SKIP_REDIS_CHECK:-0}" = 1 ]; then warn "SKIP_REDIS_CHECK=1 (events queued at shutdown may be lost)"; else
        check "redis PING -> +PONG (${REDIS_HOST:-127.0.0.1}:${REDIS_PORT:-6379})" 'redis_ping'
    fi
else
    warn "memory-only build (USE_REDIS=OFF): events still queued at shutdown are lost -> every video needs a black tail >= ${MIN_TAIL_SEC:-20}s"
fi
# TLS (평가 서버 = EC2 nginx, GRPC_TLS=1): 엣지와 같은 CA·검증 이름으로 handshake + 인증서 검증 + ALPN h2(gRPC 는 HTTP/2) +
# 만료 여유. 인증서 유효기간 판정은 시계에 달려 있다 → 위 NTP 확인과 짝. 기기 비밀번호(인증)는 여기서 보내지 않는다
# (평가 DB 에 시험 이벤트를 남기지 않게) — 첫 실행의 auth_failures 로 확인하고, 거부되면 세션을 멈춘다.
if [ "$GRPC_TLS" = 1 ]; then
    tls_host="${GRPC_SERVER_ADDRESS%:*}" tls_port="${GRPC_SERVER_ADDRESS##*:}"
    { [ "$tls_host" != "$GRPC_SERVER_ADDRESS" ] && [[ "$tls_port" =~ ^[0-9]+$ ]]; } || die "GRPC_SERVER_ADDRESS must be host:port"
    tls_name="${GRPC_TLS_SERVER_NAME:-$tls_host}"
    [ -n "${GRPC_TLS_SERVER_NAME:-}" ] && warn "GRPC_TLS_SERVER_NAME=$GRPC_TLS_SERVER_NAME (dev override) — evaluation should verify the real name"
    tls_ca="${GRPC_TLS_CA_FILE:-/etc/ssl/certs/ca-certificates.crt}"   # 엣지 기본값과 같음
    check "TLS CA bundle readable ($tls_ca)" '[ -r "$tls_ca" ]'
    if command -v openssl >/dev/null 2>&1; then
        tls_out=$(timeout 15 openssl s_client -connect "$tls_host:$tls_port" -servername "$tls_name" \
            -verify_hostname "$tls_name" -verify_return_error -CAfile "$tls_ca" -alpn h2 </dev/null 2>&1)
        check "TLS handshake + certificate chain/name verified ($tls_host:$tls_port as $tls_name)" \
            'grep -q "Verify return code: 0 (ok)" <<<"$tls_out"'
        check "TLS ALPN h2 (gRPC needs HTTP/2 through the proxy)" 'grep -q "ALPN protocol: h2" <<<"$tls_out"'
        tls_cert=$(sed -n '/-----BEGIN CERTIFICATE-----/,/-----END CERTIFICATE-----/p' <<<"$tls_out")
        if [ -n "$tls_cert" ]; then
            tls_end=$(openssl x509 -noout -enddate <<<"$tls_cert" 2>/dev/null | cut -d= -f2)
            check "server certificate valid for > 3 days (notAfter $tls_end)" \
                'openssl x509 -noout -checkend 259200 <<<"$tls_cert" >/dev/null 2>&1'
        else
            echo "  FAIL no server certificate received"; fail=1
        fi
    else
        echo "  FAIL openssl not found (needed for the TLS check)"; fail=1
    fi
else
    warn "GRPC_TLS=0 (plaintext) — dev/LAN servers only; the evaluation server uses TLS"
fi
check "device secret file exists" '[ -s "$DEVICE_SECRET_FILE" ]'
if [ -e "$DEVICE_SECRET_FILE" ]; then
    mode=$(stat -c %a -- "$DEVICE_SECRET_FILE")
    check "device secret mode $mode has no group/other bits" '[ $(( 8#$mode & 8#077 )) -eq 0 ]'
fi
mkdir -p "$EVAL_DIR/runs" "$CLIP_SPOOL_DIR" || die "cannot create $EVAL_DIR"
free_gb=$(df -Pk -- "$EVAL_DIR" | awk 'NR==2{printf "%d", $4/1048576}')
check "free space ${free_gb} GB >= 6 GB (spool floor 5 GB + logs)" '[ "${free_gb:-0}" -ge 6 ]'

# 재생 목록: 존재 + 길이 + MANIFEST 의 sha256 과 일치
FILES=() DURS=() SHAS=()
[ -f "$MANIFEST" ] || { echo "  FAIL manifest not found: $MANIFEST (intake.sh output)"; fail=1; }
while IFS= read -r line || [ -n "$line" ]; do
    line="${line%%#*}"; line="${line#"${line%%[![:space:]]*}"}"; line="${line%"${line##*[![:space:]]}"}"
    [ -z "$line" ] && continue
    f=$(realpath -m -- "$line")   # 절대 경로 (- 로 시작하는 이름이 옵션으로 읽히지 않게, 로그에 전체 경로)
    if [ ! -f "$f" ]; then echo "  FAIL missing video: $f"; fail=1; continue; fi
    d=$(duration_of "$f")
    if [ -z "$d" ]; then echo "  FAIL cannot read duration: $f"; fail=1; continue; fi
    s=$(sha256sum -- "$f" | cut -d' ' -f1)
    want=""
    [ -f "$MANIFEST" ] && want=$(awk -v b="$(basename -- "$f")" '{n=$2; sub(/^\*/, "", n); sub(/.*\//, "", n); if (n == b) {print $1; exit}}' "$MANIFEST")
    if [ "$s" != "$want" ]; then echo "  FAIL sha256 mismatch or not in manifest: $f"; fail=1; continue; fi
    # 메모리 보관 빌드: 검은 꼬리(intake --pad-tail, DURATIONS.tsv 3열) 가 MIN_TAIL_SEC 이상이어야 마지막 Ended 가 재생 중에 나간다
    tail_s=$(awk -F'\t' -v b="$(basename -- "$f")" '$1 == b {print $3; exit}' "$(dirname -- "$MANIFEST")/DURATIONS.tsv" 2>/dev/null)
    if [ "$STORE_BUILD" = memory ] && [ "${ALLOW_SHORT_TAIL:-0}" != 1 ] &&
       ! awk -v t="${tail_s:-}" -v m="${MIN_TAIL_SEC:-20}" 'BEGIN{exit !(t != "" && t + 0 >= m + 0)}'; then
        echo "  FAIL black tail ${tail_s:-unknown}s < ${MIN_TAIL_SEC:-20}s (memory-only build; re-run intake.sh --pad-tail 25, or ALLOW_SHORT_TAIL=1): $f"
        fail=1; continue
    fi
    echo "  ok   $(basename -- "$f")  ${d}s  tail ${tail_s:-?}s  sha256 ${s:0:12}…"
    FILES+=("$f"); DURS+=("$d"); SHAS+=("$s")
done < "$PLAYLIST"
[ ${#FILES[@]} -gt 0 ] || { echo "  FAIL playlist has no playable video"; fail=1; }
[ "$fail" = 0 ] || die "preflight failed — nothing was played"

# ---------- 공통 env (모든 실행 같음) ----------
COMMON_ENV=(
    "PIPELINE_STR="
    "EVENT_STORE_ENABLED=1"
    "TRACKER_LOG_BOXES=0"
    "LOG_LEVEL=$LOG_LEVEL"
    "CAMERA_ID=$CAMERA_ID"
    "DEVICE_SECRET_FILE=$DEVICE_SECRET_FILE"
    "GRPC_SERVER_ADDRESS=$GRPC_SERVER_ADDRESS"
    "GRPC_TLS=$GRPC_TLS"
    "REID_GALLERY_FILE=$REID_GALLERY_FILE"
    "CLIP_SPOOL_DIR=$CLIP_SPOOL_DIR"
)

total=0
for d in "${DURS[@]}"; do total=$(awk -v a="$total" -v b="$d" 'BEGIN{printf "%.0f", a + b}'); done
echo "replay: ${#FILES[@]} video(s), ${total}s of video (+ gaps ${GAP}s, drain ${DRAIN}s), camera=$CAMERA_ID head=$HEAD_SHORT"

if [ "$DRY" = 1 ]; then
    for i in "${!FILES[@]}"; do
        to=$(awk -v d="${DURS[$i]}" -v e="$EXTRA" 'BEGIN{printf "%d", d + e + 0.999}')
        echo "  (cd $BUILD_DIR && env ${COMMON_ENV[*]} VIDEO_SOURCE=file VIDEO_FILE=${FILES[$i]} timeout -s INT $to ./edge_capture)"
    done
    [ "$DRAIN" -gt 0 ] && echo "  (cd $BUILD_DIR && env ${COMMON_ENV[*]} VIDEO_SOURCE=test TEST_PATTERN=black timeout -s INT $DRAIN ./edge_capture)"
    echo "replay: dry run — nothing played"
    exit 0
fi

# ---------- 시작 시각 ----------
if [ -n "$START_AT" ]; then
    [[ "$START_AT" =~ ^([01][0-9]|2[0-3]):[0-5][0-9]$ ]] || die "--start-at HH:MM"
    target=$(date -d "today $START_AT" +%s) now=$(date +%s)
    [ "$target" -gt "$now" ] || die "--start-at $START_AT has already passed today"
    echo "replay: waiting until $START_AT ($(( target - now ))s)"
    sleep $(( target - now ))
fi

SESSION="$EVAL_DIR/runs/${TAG}_$(date +%Y%m%d-%H%M%S)"
mkdir "$SESSION" || die "session dir exists: $SESSION"
TSV="$SESSION/runs.tsv"
printf "run_id\tfile\tsha256\tduration_s\tT0_SCRIPT\tend_time\texit\tstatus\thead\tcamera_id\n" > "$TSV"
[ -f "$REID_GALLERY_FILE" ] && cp -p -- "$REID_GALLERY_FILE" "$SESSION/gallery_before.yaml"
echo "replay: session $SESSION"

# ---------- 재생 ----------
for i in "${!FILES[@]}"; do
    f="${FILES[$i]}" d="${DURS[$i]}" s="${SHAS[$i]}"
    base=$(basename -- "$f"); base="${base%.*}"
    run_id=$(printf "%s_%02d_%s" "$TAG" $(( i + 1 )) "$(echo "$base" | tr -c 'A-Za-z0-9_.-' '_' | cut -c1-60)")
    log="$SESSION/$run_id.log"
    to=$(awk -v d="$d" -v e="$EXTRA" 'BEGIN{printf "%d", d + e + 0.999}')
    t0=$(date --iso-8601=ns)
    printf "T0_SCRIPT=%s run_id=%s file=%s sha256=%s duration_s=%s head=%s camera_id=%s\n" \
        "$t0" "$run_id" "$f" "$s" "$d" "$HEAD_SHORT" "$CAMERA_ID" > "$log"
    echo "replay: [$(( i + 1 ))/${#FILES[@]}] $run_id (${d}s, timeout ${to}s) T0=$t0"
    (cd "$BUILD_DIR" && env "${COMMON_ENV[@]}" VIDEO_SOURCE=file "VIDEO_FILE=$f" \
        timeout -s INT "$to" ./edge_capture) < /dev/null >> "$log" 2>&1
    rc=$?
    status=ok
    if grep -q "using PIPELINE_STR override" "$log"; then status=PIPELINE_STR_USED
    elif [ "$rc" = 124 ]; then status=timeout
    elif ! grep -q "input: end of file -> shutting down" "$log"; then status=no_eof
    fi
    # 파일 입력에서 오류로 재시작하면 처음부터 다시 재생된다(중복 이벤트) — 표시하고 계속 진행 여부는 사람이 판단
    if grep -q "input lost" "$log"; then status="${status}+input_lost"; fi
    # 전송: 서버가 기기 인증을 거부하면(auth_failures) 이벤트는 Redis 에 남아 재시도된다 — 계속 재생해도 쌓이기만 하므로 멈춘다.
    tot=$(grep -o "transmit: totals accepted=[0-9]*, sent=[0-9]*, transient_failures=[0-9]*, auth_failures=[0-9]*" "$log" | tail -n 1)
    acc=$(sed -n 's/.*accepted=\([0-9]*\).*/\1/p' <<<"$tot") snt=$(sed -n 's/.*sent=\([0-9]*\).*/\1/p' <<<"$tot")
    af=$(sed -n 's/.*auth_failures=\([0-9]*\).*/\1/p' <<<"$tot")
    [ "${af:-0}" -gt 0 ] && status="${status}+auth_failures=$af"
    [ "${acc:-0}" -gt 0 ] && [ "${snt:-0}" -eq 0 ] && status="${status}+not_sent"
    # 메모리 보관 빌드에서 종료 때 남은 이벤트 = 사라짐 (검은 꼬리가 충분하면 0)
    lost=$(grep -o "transmit: [0-9]* event(s) held only in memory are lost" "$log" | grep -o '[0-9]\+' | head -n 1)
    [ "${lost:-0}" -gt 0 ] && status="${status}+lost_at_shutdown=$lost"
    printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$run_id" "$f" "$s" "$d" "$t0" "$(date --iso-8601=ns)" \
        "$rc" "$status" "$HEAD_SHORT" "$CAMERA_ID" >> "$TSV"
    echo "replay:   exit=$rc status=$status"
    if [ "$status" = PIPELINE_STR_USED ]; then
        die "PIPELINE_STR override was used — stopping the session (would replay the file in a loop)"
    fi
    case "$status" in
        *auth_failures=*) die "server rejected the device credentials ($CAMERA_ID) — stopping (redis build: events kept for retry; memory-only build: unsent events of this run are lost)" ;;
    esac
    [ "$status" != ok ] && warn "$run_id status=$status (see $log)"
    [ $(( i + 1 )) -lt ${#FILES[@]} ] && sleep "$GAP"
done

# ---------- 비우기 실행: 검은 화면(이벤트 0)으로 남은 Redis 이벤트·스풀 클립만 보낸다 ----------
if [ "$DRAIN" -gt 0 ]; then
    sleep "$GAP"
    dlog="$SESSION/drain.log"
    t0=$(date --iso-8601=ns)
    printf "T0_SCRIPT=%s run_id=drain head=%s camera_id=%s\n" "$t0" "$HEAD_SHORT" "$CAMERA_ID" > "$dlog"
    echo "replay: drain ${DRAIN}s (black test source)"
    (cd "$BUILD_DIR" && env "${COMMON_ENV[@]}" VIDEO_SOURCE=test TEST_PATTERN=black \
        timeout -s INT "$DRAIN" ./edge_capture) < /dev/null >> "$dlog" 2>&1
    rc=$?
    # 메모리 보관 빌드는 넘겨받을 이벤트가 없다(store_pending 은 항상 0) → 클립 스풀만 의미 있음
    sp=$(grep -o "store_pending=[0-9]*" "$dlog" | tail -n 1 | cut -d= -f2)
    [ "$STORE_BUILD" = memory ] && sp=0
    cp_=$(grep "clip upload: totals" "$dlog" | grep -o "spool pending=[0-9]*" | tail -n 1 | cut -d= -f2)
    status="store=$STORE_BUILD store_pending=${sp:-?} spool_pending=${cp_:-?}"
    printf "drain\t-\t-\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$DRAIN" "$t0" "$(date --iso-8601=ns)" "$rc" "$status" \
        "$HEAD_SHORT" "$CAMERA_ID" >> "$TSV"
    echo "replay:   drain exit=$rc $status"
    [ "${sp:-x}" = 0 ] && [ "${cp_:-x}" = 0 ] || warn "not fully drained ($status) — run the drain again later (same CAMERA_ID)"
fi

# ---------- 요약 ----------
if command -v python3 >/dev/null 2>&1; then
    python3 -I "$SCRIPT_DIR/run_summary.py" "$SESSION" --csv "$SESSION/summary.csv" || warn "run_summary failed"
fi
echo "replay: done -> $SESSION"
