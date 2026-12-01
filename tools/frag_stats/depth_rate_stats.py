#!/usr/bin/env python3
"""엣지 로그에서 추론 처리율과 depth 결합 통계를 센다 (서버 불필요).

입력: edge_capture 로그 (info 이상). 다음 주기 로그를 쓴다.
  yolo: inferred=N, fps=F, ..., drop_yolo_frame=D ...
  depth: inferred=N, depth_frame_q=.., drop_depth_frame=D, depth_q=..
  orchestrator: joined=J, miss=M, stale=S, best_diff=Bms, ...

출력: 실행 구간, YOLO·depth 처리율(초당), 프레임 버림 비율, graph 갱신율(joined/s),
      depth 결과 중 YOLO 짝이 없어 버린 비율(miss), YOLO 프레임 중 depth 가 300 ms 넘게 멀어
      위치 없이 처리한 비율(stale), best_diff 분포.
설계상 depth 결과는 1:1 로만 쓰인다(같은 depth 재사용 없음, main.cpp orchestrator 주석).

사용: depth_rate_stats.py LOG [LOG ...]
"""
import re
import statistics
import sys
from datetime import datetime

TS = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+)\]")
YOLO = re.compile(r"yolo: inferred=(\d+), fps=([\d.]+).*drop_yolo_frame=(\d+)")
DEPTH = re.compile(r"depth: inferred=(\d+), .*drop_depth_frame=(\d+)")
ORCH = re.compile(r"orchestrator: joined=(\d+), miss=(\d+), stale=(\d+), best_diff=(\d+)ms")


def ts(line):
    m = TS.match(line)
    return datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S.%f") if m else None


def pct(a, b):
    return 100.0 * a / b if b else 0.0


def analyze(path):
    yolo, depth, orch = [], [], []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            t = ts(line)
            if not t:
                continue
            if (m := YOLO.search(line)):
                yolo.append((t, int(m.group(1)), float(m.group(2)), int(m.group(3))))
            elif (m := DEPTH.search(line)):
                depth.append((t, int(m.group(1)), int(m.group(2))))
            elif (m := ORCH.search(line)):
                orch.append((t, int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))))
    print(f"== {path}")
    if len(depth) < 2 or len(orch) < 2:
        print("  not enough periodic lines")
        return
    # 처리율: 첫 주기 로그 ~ 마지막 주기 로그 사이 증가분 / 시간 (기동 구간 제외)
    def rate(rows, idx):
        dt = (rows[-1][0] - rows[0][0]).total_seconds()
        return (rows[-1][idx] - rows[0][idx]) / dt if dt > 0 else 0.0, dt

    d_rate, d_dt = rate(depth, 1)
    d_drop = depth[-1][2] - depth[0][2]
    d_inf = depth[-1][1] - depth[0][1]
    j_rate, _ = rate(orch, 1)
    last = orch[-1]
    joined, miss, stale = last[1], last[2], last[3]
    print(f"  span {d_dt:.0f}s (periodic lines)")
    if len(yolo) >= 2:
        y_rate, _ = rate(yolo, 1)
        y_drop = yolo[-1][3] - yolo[0][3]
        y_inf = yolo[-1][1] - yolo[0][1]
        print(f"  yolo : {y_rate:.2f}/s inferred, frames dropped before yolo {pct(y_drop, y_drop + y_inf):.0f}%")
    print(f"  depth: {d_rate:.2f}/s inferred, frames dropped before depth {pct(d_drop, d_drop + d_inf):.0f}%")
    print(f"  graph updates (joined): {j_rate:.2f}/s")
    print(f"  depth results without a yolo partner (miss): {miss} / {joined + miss} = {pct(miss, joined + miss):.1f}%")
    print(f"  joined frames whose depth was >300ms away (stale -> no 3D that frame): {stale} / {joined} = "
          f"{pct(stale, joined):.2f}%")
    bd = [r[4] for r in orch]
    print(f"  best_diff (sampled every 30 joins) ms: p50 {statistics.median(bd):.0f}, max {max(bd)}")
    # stale 가 늘어난 구간 (30 joins 단위) — 떠남 시각과 겹치는지 대조용
    windows = []
    for a, b in zip(orch, orch[1:]):
        if b[3] > a[3]:
            windows.append((a[0], b[0], b[3] - a[3]))
    print(f"  windows (30-join steps) where stale increased: {len(windows)}")
    for a, b, n in windows:
        print(f"    {a.strftime('%H:%M:%S')}-{b.strftime('%H:%M:%S')} +{n}")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        analyze(p)
