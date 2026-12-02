#!/usr/bin/env bash
# 6-4 촬영 영상 들어올 때의 검사·변환 (노트북 WSL). 영상은 "읽기만" 한다 — 실행·압축 해제·스크립트 적재 없음.
#   bash tools/eval_replay/intake.sh --out <새 빈 폴더> [--pad-tail SEC] [--any-name] [--defender] <영상 파일 ...>
#
# 하는 일 (파일마다):
#   1) <out>/orig/ 로 복사(원본 매체는 읽기만, 원본 이름 유지, 덮어쓰기 거부)
#   2) file(ISO Media 만 통과) · ffprobe(json 보관) · sha256
#   3) 평가 형식 변환 → <out>/eval/<이름>.mp4 : 1280x720(비율 유지 + 검은 여백), 30 fps CFR, H.264 yuv420p 8-bit,
#      오디오 제거(집 안 대화 = 개인정보, 평가에 불필요), 메타데이터 제거(촬영 기기·위치 정보), 회전 메타 반영.
#      --pad-tail SEC: 끝에 검은 화면 SEC 초를 덧붙인다(장면 시각 불변). 파일 끝에서 진행 중 클립은 truncated 가 되고
#      머무름 종료는 F2 보류 10 s 뒤에 나오므로 마지막 장면 뒤 여유가 20 s 미만이면 쓴다(대본 표로 판단 — 사람 몫).
#   4) 변환본 검증(1280x720, 30/1, 오디오 없음, 길이 차 < 1 s, pad 감안) · sha256
#   5) <out>/MANIFEST.sha256 + DURATIONS.tsv (변환본, replay.sh 사전 점검이 읽음) · <out>/SOURCES.csv (eval_dl 과 같은 형식 + 열 추가)
#   --defender: Windows Defender 로 <out>/orig 폴더를 검사(MpCmdRun.exe, WSL interop). 없으면 SOURCES 에 "pending" 과
#      오케스트레이터가 PowerShell 로 돌릴 명령을 출력한다. Defender 결과가 clean 이 아니면 그 영상은 쓰지 않는다.
#
# 규칙: --out 은 없거나 빈 폴더여야 한다(기존 파일을 지우거나 덮지 않음). 이름 규칙 set{A..}_{yyyymmdd}_{순번}.mp4
#   (서버 계획 5절)이 아니면 거부, 외부 영상(eval_dl·fall-03 등)은 --any-name.
# ffmpeg/ffprobe 는 -protocol_whitelist file 로 로컬 파일만 열게 한다(재생 목록형 파일이 외부 주소를 열지 못하게).
set -euo pipefail

die() { echo "intake: $*" >&2; exit 2; }
OUT="" PAD=0 ANY=0 DEFENDER=0 FILES=()
while [ $# -gt 0 ]; do
    case "$1" in
        --out) OUT="${2:-}"; shift 2 ;;
        --pad-tail) PAD="${2:-}"; shift 2 ;;
        --any-name) ANY=1; shift ;;
        --defender) DEFENDER=1; shift ;;
        -h|--help) sed -n '2,22p' "$0"; exit 0 ;;
        --) shift; FILES+=("$@"); break ;;
        -*) die "unknown option: $1" ;;
        *) FILES+=("$1"); shift ;;
    esac
done
[ -n "$OUT" ] || die "--out DIR required"
[ ${#FILES[@]} -gt 0 ] || die "no input files"
[[ "$PAD" =~ ^[0-9]+$ ]] && [ "$PAD" -le 120 ] || die "--pad-tail must be an integer 0..120"
for t in file ffprobe ffmpeg sha256sum python3; do command -v "$t" >/dev/null || die "missing tool: $t"; done
if [ -e "$OUT" ] && [ -n "$(ls -A -- "$OUT" 2>/dev/null)" ]; then die "--out must be new or empty: $OUT"; fi

# 입력 먼저 전부 점검(하나라도 문제면 아무것도 만들지 않음)
declare -A SEEN=()
for f in "${FILES[@]}"; do
    [ -f "$f" ] && [ ! -L "$f" ] || die "not a regular file: $f"
    b=$(basename -- "$f")
    [[ "$b" =~ ^[A-Za-z0-9._-]+$ ]] || die "unsafe file name: $b"
    if [ "$ANY" = 0 ] && ! [[ "$b" =~ ^set[A-Z]+_[0-9]{8}_[0-9]+\.(mp4|MP4)$ ]]; then
        die "name does not follow set{A..}_{yyyymmdd}_{n}.mp4: $b (external clips: --any-name)"
    fi
    [ -z "${SEEN[$b]:-}" ] || die "duplicate base name: $b"
    SEEN[$b]=1
done

mkdir -p -- "$OUT/orig" "$OUT/eval" "$OUT/ffprobe"
OUT="$(cd -- "$OUT" && pwd)"
SRC_CSV="$OUT/SOURCES.csv"
MANIFEST="$OUT/MANIFEST.sha256"
DURS_TSV="$OUT/DURATIONS.tsv"   # replay.sh 가 읽음: 길이(ffprobe/gst-discoverer 없을 때) + 검은 꼬리(메모리 보관 빌드 점검)
: > "$MANIFEST"; : > "$DURS_TSV"

probe() {   # probe <file> <json_out>
    ffprobe -v error -protocol_whitelist file -print_format json -show_format -show_streams "$1" > "$2"
}
# json → "codec_name=… width=… …" 한 줄 + 검증용 값 (python3 -I: 현재 폴더의 모듈을 읽지 않음)
summ() {
    python3 -I - "$1" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
v = next((s for s in d.get("streams", []) if s.get("codec_type") == "video"), {})
a = [s for s in d.get("streams", []) if s.get("codec_type") == "audio"]
rot = v.get("tags", {}).get("rotate") or next((str(x.get("rotation")) for x in v.get("side_data_list", []) if "rotation" in x), "0")
print(f"codec_name={v.get('codec_name')} profile={v.get('profile','').replace(' ','_')} pix_fmt={v.get('pix_fmt')} "
      f"width={v.get('width')} height={v.get('height')} r_frame_rate={v.get('r_frame_rate')} "
      f"nb_frames={v.get('nb_frames','?')} duration={d.get('format',{}).get('duration')} audio_streams={len(a)} rotate={rot}")
PY
}
field() { tr ' ' '\n' <<<"$1" | awk -F= -v k="$2" '$1==k{print $2; exit}'; }
csvq() { local s="${1//\"/\"\"}"; printf '"%s"' "$s"; }

printf 'file,scene,orig_file,orig_sha256,orig_ffprobe,eval_sha256,eval_ffprobe,duration_s,pad_tail_s,defender,converted_utc,note\n' > "$SRC_CSV"
ROWS=()
for f in "${FILES[@]}"; do
    b=$(basename -- "$f"); stem="${b%.*}"
    o="$OUT/orig/$b"
    cp --no-clobber --preserve=timestamps -- "$f" "$o"
    chmod a-x -- "$o"
    ft=$(file -b -- "$o")
    case "$ft" in
        *"ISO Media"*) ;;
        *) die "$b: not an ISO Media (mp4/mov) file: $ft" ;;
    esac
    osha=$(sha256sum -- "$o" | cut -d' ' -f1)
    probe "$o" "$OUT/ffprobe/$stem.orig.json" || die "$b: ffprobe failed"
    osum=$(summ "$OUT/ffprobe/$stem.orig.json")
    odur=$(field "$osum" duration)
    [[ "$odur" =~ ^[0-9]+(\.[0-9]+)?$ ]] || die "$b: no duration"
    echo "intake: $b  $osum"

    e="$OUT/eval/$stem.mp4"
    vf="scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1,fps=30"
    [ "$PAD" -gt 0 ] && vf="$vf,tpad=stop_mode=add:stop_duration=$PAD:color=black"
    vf="$vf,format=yuv420p"
    ffmpeg -nostdin -hide_banner -loglevel error -protocol_whitelist file -i "$o" \
        -map 0:v:0 -an -sn -dn -map_metadata -1 -map_chapters -1 \
        -vf "$vf" -c:v libx264 -preset medium -crf 18 -profile:v high -g 30 -vsync cfr \
        -movflags +faststart -n "$e" || die "$b: ffmpeg conversion failed"
    probe "$e" "$OUT/ffprobe/$stem.eval.json" || die "$b: ffprobe (converted) failed"
    esum=$(summ "$OUT/ffprobe/$stem.eval.json")
    edur=$(field "$esum" duration)
    ok=$(awk -v w="$(field "$esum" width)" -v h="$(field "$esum" height)" -v r="$(field "$esum" r_frame_rate)" \
             -v a="$(field "$esum" audio_streams)" -v od="$odur" -v ed="$edur" -v p="$PAD" \
             'BEGIN{d=ed-od-p; if (d<0) d=-d; print (w==1280 && h==720 && r=="30/1" && a==0 && d<1.0) ? "ok" : "bad"}')
    [ "$ok" = ok ] || die "$b: converted file failed verification: $esum (orig duration $odur, pad $PAD)"
    esha=$(sha256sum -- "$e" | cut -d' ' -f1)
    echo "$esha  $stem.mp4" >> "$MANIFEST"
    printf '%s\t%s\t%s\n' "$stem.mp4" "$edur" "$PAD" >> "$DURS_TSV"   # 이름 · 길이 · 덧붙인 검은 꼬리(s)
    scene=""; [[ "$stem" =~ ^(set[A-Z]+)_ ]] && scene="${BASH_REMATCH[1]}"
    ROWS+=("$stem.mp4|$scene|$b|$osha|$osum|$esha|$esum|$edur")
    echo "intake:   -> eval/$stem.mp4  $esum  sha256 ${esha:0:12}…"
done

# Defender (Windows). WSL interop 이 꺼져 있거나 실패하면 pending 으로 남기고 명령을 알려 준다.
DEF="pending"
WIN_ORIG=$(wslpath -w "$OUT/orig" 2>/dev/null || echo "$OUT/orig")
MP="/mnt/c/Program Files/Windows Defender/MpCmdRun.exe"
if [ "$DEFENDER" = 1 ] && [ -x "$MP" ]; then
    if res=$("$MP" -Scan -ScanType 3 -File "$WIN_ORIG" -DisableRemediation 2>&1 | tr -d '\r'); then
        if grep -q "found no threats" <<<"$res"; then DEF="clean (MpCmdRun ScanType 3, $(date -u +%FT%TZ))"
        else DEF="CHECK: $(tail -n 1 <<<"$res")"; fi
    else
        DEF="CHECK: MpCmdRun exit $? — $(tail -n 1 <<<"$res")"
    fi
fi
now=$(date -u +%FT%TZ)
for row in "${ROWS[@]}"; do
    IFS='|' read -r ef sc of os_ osum es esum ed <<<"$row"
    { csvq "$ef"; printf ','; csvq "$sc"; printf ','; csvq "$of"; printf ','; csvq "$os_"; printf ','; csvq "$osum"
      printf ','; csvq "$es"; printf ','; csvq "$esum"; printf ',%s,%s,' "$ed" "$PAD"; csvq "$DEF"; printf ',%s,' "$now"
      csvq "audio+metadata removed; consent per server plan 5"; printf '\n'; } >> "$SRC_CSV"
done

echo "intake: manifest $MANIFEST ($(wc -l < "$MANIFEST") file(s)), sources $SRC_CSV"
echo "intake: defender = $DEF"
if [[ "$DEF" != clean* ]]; then
    echo "intake: run Defender before using these files (PowerShell):"
    echo "  & \"C:\\Program Files\\Windows Defender\\MpCmdRun.exe\" -Scan -ScanType 3 -File \"$WIN_ORIG\" -DisableRemediation"
    echo "  then edit the defender column of $SRC_CSV"
fi
echo "intake: next — copy eval/*.mp4 + MANIFEST.sha256 + DURATIONS.tsv to Jetson ~/eval64/videos/ and run 'sha256sum -c MANIFEST.sha256' there"
