#!/usr/bin/env python3
"""6-4 재생 세션 집계: 런별·시간당 이벤트·클립 수 (표준 라이브러리만, 노트북·Jetson 공통).

사용:
  run_summary.py SESSION_DIR [--csv OUT.csv] [--fps 30]     # replay.sh 출력 폴더(runs.tsv + <run_id>.log + drain.log)
  run_summary.py RUN.log [RUN2.log ...] [--csv OUT.csv]     # 로그 파일 직접

쓰는 줄 (엣지 로그):
  첫 줄   T0_SCRIPT=<iso> run_id=… duration_s=…            replay.sh 가 쓴다 (없으면 duration 은 로그 시각으로 추정)
  display: frame_id=N                                       T0_FRAME = 첫 줄 시각 − N/fps (라벨링 기준, R0 방식)
  input: end of file -> shutting down                       정상 종료 확인
  transmit: totals accepted=… sent=… store_pending=…        이벤트 수 (엣지가 만든 = 큐에 넣은 수)
  totals: clip requested=… completed=… truncated=…          클립 수
  clip: <id> ready …, <KB> KB .mp4                          클립 크기 합(KB/1024 = MiB) → MiB/시간 (S3 용량 근거)
  clip upload: totals sent=N (X MB) … spool pending=N       업로드
  graph: transit cand 3D|2D dist=D (thr T) / … rejected     Transit 발생 [debug 줄 추정 — frag_from_debug_log 와 같은 규칙]
  graph: episode N continues                                F2 이어 붙이기 (머무름이 다시 시작되지 않고 이어짐)
  input: losses=N                                           파일 입력에서 >0 이면 처음부터 다시 재생됐을 수 있음(중복)
  totals: yolo_inferred=N                                   추론 fps = N / 재생 길이

종류별 이벤트 수(Loitering Started/Ended·Transit·Fall·UnknownDetected)는 서버 DB 가 정답이다
(camera_id + wall_time 이 런 구간 [T0_FRAME, end] 안). 이 집계의 accepted 합과 교차 확인한다.
시간당 값 = 값 ÷ (영상 길이 s / 3600). drain 런은 시간당 계산에서 뺀다.
"""
import argparse
import csv
import os
import re
import sys
from datetime import datetime, timedelta

TS = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+)\]")
T0 = re.compile(r"^T0_SCRIPT=(\S+)")
KV = re.compile(r"(\w+)=(\S+)")
DISPLAY = re.compile(r"display: frame_id=(\d+)")
TRANSMIT = re.compile(r"transmit: totals accepted=(\d+), sent=(\d+), .*?auth_failures=(\d+).*store_pending=(\d+)")
CLIP_TOT = re.compile(r"totals: clip requested=(\d+), completed=(\d+), truncated=(\d+)")
CLIP_READY = re.compile(r"clip: \S+ ready [\d.]+s .*?, (\d+) KB \.mp4")
UPLOAD = re.compile(r"clip upload: totals sent=(\d+) \(([\d.]+) MB\).*spool pending=(\d+)")
TR = re.compile(r"graph: transit cand (3D|2D) dist=([\d.]+)W? \(thr ([\d.]+)W?\)")
TR_REJ = re.compile(r"graph: transit cand rejected: 2D dist=")
CONTINUES = re.compile(r"graph: episode \d+ continues")
LOSSES = re.compile(r"input: losses=(\d+), restored=(\d+)")
YOLO = re.compile(r"totals: yolo_inferred=(\d+)")
IDENT = re.compile(r"identity known=(\d+), seen_before=(\d+), new_unknown=(\d+)")
LOST = re.compile(r"transmit: (\d+) event\(s\) held only in memory are lost at shutdown")


def parse_ts(line):
    m = TS.match(line)
    return datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S.%f") if m else None


def parse_iso(s):
    """date --iso-8601=ns 출력(2026-12-05T09:00:00,123456789+09:00) → naive 현지 시각(로그 시각과 같은 기준)."""
    m = re.match(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:[.,](\d+))?", s)
    if not m:
        return None
    base = datetime.strptime(m.group(1), "%Y-%m-%dT%H:%M:%S")
    frac = (m.group(2) or "0")[:6].ljust(6, "0")
    return base + timedelta(microseconds=int(frac))


def summarize(path, fps):
    r = {"run_id": os.path.splitext(os.path.basename(path))[0], "log": path, "T0_SCRIPT": "", "T0_FRAME": "",
         "duration_s": None, "eof": False, "accepted": None, "sent": None, "auth_failures": None, "store_pending": None,
         "clip_requested": None, "clip_completed": None, "clip_truncated": None, "clip_ready": 0, "clip_mb": 0.0,
         "upload_sent": None, "upload_mb": None, "spool_pending": None, "transits": 0, "f2_continues": 0,
         "input_losses": None, "yolo_inferred": None, "new_unknown": None, "first_ts": None, "last_ts": None}
    tr_count = 0
    first_frame = None
    with open(path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if i == 0 and (m := T0.match(line)):
                r["T0_SCRIPT"] = m.group(1)
                kv = dict(KV.findall(line))
                r["run_id"] = kv.get("run_id", r["run_id"])
                try:
                    r["duration_s"] = float(kv["duration_s"])
                except (KeyError, ValueError):
                    pass
                continue
            t = parse_ts(line)
            if t is None:
                continue
            r["first_ts"] = r["first_ts"] or t
            r["last_ts"] = t
            if first_frame is None and (m := DISPLAY.search(line)):
                first_frame = (t, int(m.group(1)))
            elif (m := TR.search(line)):
                if float(m.group(2)) >= float(m.group(3)):
                    tr_count += 1
            elif TR_REJ.search(line):
                tr_count -= 1   # 직전 3D 후보가 F1(2D 미달)로 기각됨
            elif CONTINUES.search(line):
                r["f2_continues"] += 1
            elif (m := CLIP_READY.search(line)):
                r["clip_ready"] += 1
                r["clip_mb"] += int(m.group(1)) / 1024.0
            elif "input: end of file -> shutting down" in line:
                r["eof"] = True
            elif (m := TRANSMIT.search(line)):
                r["accepted"], r["sent"], r["auth_failures"], r["store_pending"] = map(int, m.groups())
            elif (m := CLIP_TOT.search(line)):
                r["clip_requested"], r["clip_completed"], r["clip_truncated"] = map(int, m.groups())
            elif (m := UPLOAD.search(line)):
                r["upload_sent"], r["upload_mb"], r["spool_pending"] = int(m.group(1)), float(m.group(2)), int(m.group(3))
            elif (m := LOSSES.search(line)):
                r["input_losses"] = int(m.group(1))
            elif (m := YOLO.search(line)):
                r["yolo_inferred"] = int(m.group(1))
            elif (m := LOST.search(line)):
                r["lost_at_shutdown"] = int(m.group(1))
            if (m := IDENT.search(line)):
                r["new_unknown"] = int(m.group(3))
    r["transits"] = max(tr_count, 0)
    if first_frame:
        t0f = first_frame[0] - timedelta(seconds=first_frame[1] / fps)
        r["T0_FRAME"] = t0f.isoformat(timespec="milliseconds")
        t0s = parse_iso(r["T0_SCRIPT"]) if r["T0_SCRIPT"] else None
        r["T0_lead_s"] = round((t0f - t0s).total_seconds(), 2) if t0s else ""
    else:
        r["T0_lead_s"] = ""
    if r["duration_s"] is None and r["first_ts"] and r["last_ts"]:
        r["duration_s"] = (r["last_ts"] - r["first_ts"]).total_seconds()   # 추정 (엔진 적재 시간 포함)
        r["duration_est"] = True
    # 재생된 길이(첫 프레임 → 파일 끝) — 영상 길이와 크게 다르면 반복 재생·끊김 의심
    if first_frame and r["last_ts"]:
        r["played_s"] = round((r["last_ts"] - (first_frame[0] - timedelta(seconds=first_frame[1] / fps))).total_seconds(), 1)
    else:
        r["played_s"] = ""
    if r["yolo_inferred"] is not None and isinstance(r["played_s"], float) and r["played_s"] > 0:
        r["yolo_fps"] = round(r["yolo_inferred"] / r["played_s"], 1)
    else:
        r["yolo_fps"] = ""
    return r


def read_tsv(path):
    rows = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                rows[row["run_id"]] = row
    return rows


def flags(r, tsv_row):
    out = []
    if r["run_id"] != "drain":
        if not r["eof"]:
            out.append("no_eof")
        if r["input_losses"]:
            out.append(f"input_losses={r['input_losses']}")
        d, p = r["duration_s"], r["played_s"]
        if isinstance(p, float) and d and abs(p - d) > max(5.0, 0.05 * d):
            out.append(f"played {p:.0f}s vs video {d:.0f}s")
        if r.get("duration_est"):
            out.append("duration estimated from log")
    if r["accepted"] is None:
        out.append("no transmit totals (killed?)")
    if r.get("lost_at_shutdown"):
        out.append(f"lost_at_shutdown={r['lost_at_shutdown']}")
    if r.get("auth_failures"):
        out.append(f"auth_failures={r['auth_failures']}")
    if r["run_id"] != "drain" and r["accepted"] and not r["sent"]:
        out.append("not_sent")
    if tsv_row and tsv_row.get("status") not in (None, "", "ok") and r["run_id"] != "drain":
        out.append("tsv:" + tsv_row["status"])
    return ";".join(out)


COLS = ["run_id", "duration_s", "played_s", "accepted", "transits", "f2_continues", "clip_requested",
        "clip_completed", "clip_truncated", "clip_mb", "upload_sent", "upload_mb", "store_pending",
        "spool_pending", "new_unknown", "yolo_fps", "T0_SCRIPT", "T0_FRAME", "T0_lead_s",
        "accepted_per_h", "transits_per_h", "clips_per_h", "clip_mb_per_h", "flags"]


def per_h(v, dur):
    return round(v / (dur / 3600.0), 1) if v is not None and dur else ""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("paths", nargs="+", help="replay.sh 세션 폴더 또는 로그 파일")
    ap.add_argument("--csv", help="CSV 출력 경로")
    ap.add_argument("--fps", type=float, default=30.0, help="T0_FRAME 계산용 출력 fps (기본 30 = FRAME_FPS)")
    a = ap.parse_args()

    logs, tsv = [], {}
    for p in a.paths:
        if os.path.isdir(p):
            tsv.update(read_tsv(os.path.join(p, "runs.tsv")))
            names = sorted(n for n in os.listdir(p) if n.endswith(".log") and n != "drain.log")
            logs += [os.path.join(p, n) for n in names]
            if os.path.exists(os.path.join(p, "drain.log")):
                logs.append(os.path.join(p, "drain.log"))
        elif os.path.isfile(p):
            logs.append(p)
        else:
            sys.exit(f"not found: {p}")
    if not logs:
        sys.exit("no logs")

    rows = []
    for path in logs:
        r = summarize(path, a.fps)
        d = r["duration_s"] if r["run_id"] != "drain" else None
        r["clip_mb"] = round(r["clip_mb"], 1)
        r["accepted_per_h"] = per_h(r["accepted"], d)
        r["transits_per_h"] = per_h(r["transits"], d)
        r["clips_per_h"] = per_h(r["clip_completed"], d)
        r["clip_mb_per_h"] = per_h(r["clip_mb"], d)
        r["flags"] = flags(r, tsv.get(r["run_id"]))
        if r["run_id"] == "drain":
            r["duration_s"] = None   # 비우기 실행은 영상이 아님
        rows.append(r)

    # 시간당 합계는 끝까지 정상 종료한(transmit totals 가 찍힌) 런만 — 강제 종료 런은 수가 빠져 있어 분모만 키운다
    play = [r for r in rows if r["run_id"] != "drain" and r["accepted"] is not None]
    skipped = [r["run_id"] for r in rows if r["run_id"] != "drain" and r["accepted"] is None]
    dur = sum(r["duration_s"] or 0 for r in play)

    def tot(k):
        vals = [r[k] for r in play if isinstance(r[k], (int, float)) and not isinstance(r[k], bool)]
        return sum(vals) if vals else None

    total = {k: "" for k in COLS}
    total["run_id"] = "TOTAL(play)"
    total["duration_s"] = round(dur, 1)
    for k in ("accepted", "transits", "f2_continues", "clip_requested", "clip_completed", "clip_truncated",
              "upload_sent"):
        total[k] = tot(k)
    total["clip_mb"] = round(tot("clip_mb") or 0, 1)
    total["accepted_per_h"] = per_h(total["accepted"], dur)
    total["transits_per_h"] = per_h(total["transits"], dur)
    total["clips_per_h"] = per_h(total["clip_completed"], dur)
    total["clip_mb_per_h"] = per_h(total["clip_mb"], dur)
    drain = [r for r in rows if r["run_id"] == "drain"]
    total["flags"] = (f"drain store_pending={drain[-1]['store_pending']} spool_pending={drain[-1]['spool_pending']}"
                      if drain else "no drain run")
    if skipped:
        total["flags"] += f";excluded (no totals): {','.join(skipped)}"
    rows.append(total)

    show = ["run_id", "duration_s", "accepted", "transits", "clip_completed", "clip_truncated", "clip_mb",
            "accepted_per_h", "clips_per_h", "clip_mb_per_h", "T0_lead_s", "flags"]
    fmt = lambda v: "-" if v is None or v == "" else (f"{v:.1f}" if isinstance(v, float) else str(v))
    width = {k: max(len(k), *(len(fmt(r.get(k))) for r in rows)) for k in show}
    print("  ".join(k.ljust(width[k]) for k in show))
    for r in rows:
        print("  ".join(fmt(r.get(k)).ljust(width[k]) for k in show))
    print("note: 종류별 수는 서버 DB(camera_id + wall_time ∈ [T0_FRAME, 끝])가 정답 — accepted 합과 교차 확인. "
          "transits 는 debug 줄 추정.")

    if a.csv:
        with open(a.csv, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in COLS})
        print(f"csv: {a.csv}")


if __name__ == "__main__":
    main()
