#!/usr/bin/env python3
"""LOG_LEVEL=debug 엣지 로그만으로 머무름·이동 파편화를 센다 (서버·목 서버 불필요).

쓰는 줄 (spatio_temporal_graph.cpp):
  graph: trk=N 3D|2D disp=D r=R Z=Z dwell=Ss      checkSettle 이 기존 구간을 판정할 때마다 1줄
  graph: transit cand 3D dist=D (thr T)           Transit 후보 (dist >= thr 이면 Transit 발생)
  graph: transit cand 2D dist=DW (thr TW)
  graph settle: ... dwell=3s ...                   dwell 임계 (info, 기동 시 1줄)

재구성 규칙 (현재 checkSettle 과 같은 순서):
  - 트랙별로 dwell 이 줄어들면 새 구간(떠남 또는 정착 전 리셋).
  - 구간 안에서 처음으로 dwell >= 임계 이고 disp <= r 인 줄 = episode 시작(Started).
  - episode 가 열린 구간이 끝나면(새 구간 또는 트랙 줄이 끝남) = Ended. 총 체류 = 마지막 반경 내 줄의 dwell.
  - Transit = transit cand 줄 중 dist >= thr. (같은 프레임 Fall 에 밀린 경우까지 포함 — 드묾)
  한계: 구간의 첫 프레임(새 트랙·새 구간 시작)은 줄을 남기지 않는다. 같은 프레임 arbitration 은 무시.
  F2(episode 이어 붙이기)가 들어간 빌드에서는 이 재구성이 맞지 않는다 → 그 빌드는 목 서버 events CSV 로 센다.

Z 지터 (episode 가 열린 = 정지 구간, 3D 줄만, Z 는 1 s 창 median 평활값):
  - 연속 갱신 간 |dZ| 분포 (짧은 시간 지터)
  - 구간 안 Z 범위(max - min) 분포 (몇 초 단위 drift)
  - 시간 간격별 |Z(t+lag) - Z(t)| 중앙값 (lag 0.2 / 1 / 2 / 5 s) — 간격이 길수록 커지면 느린 drift(스케일 흔들림),
    간격과 무관하면 짧은 노이즈.

사용: frag_from_debug_log.py LOG [--dwell 3.0]
"""
import argparse
import bisect
import collections
import re
import statistics
from datetime import datetime

TS = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+)\]")
G = re.compile(r"graph: trk=(\d+) (3D|2D) disp=([\d.]+) r=([\d.]+) Z=(-?[\d.]+) dwell=([\d.]+)s"
               r"(?: d2=([\d.]+)/([\d.]+)px)?")
TR = re.compile(r"graph: transit cand (3D|2D) dist=([\d.]+)W? \(thr ([\d.]+)W?\)")
# F1 빌드: 3D 거리는 넘었지만 2D 미달로 기각된 후보는 바로 다음 줄에 이렇게 남는다 → 3D 발생 수에서 뺀다
TR_REJ = re.compile(r"graph: transit cand rejected: 2D dist=")
SETTLE = re.compile(r"graph settle: .*dwell=([\d.]+)s")
SWITCH = re.compile(r"tracker summary|class switch|switch", re.I)


def ts(line):
    m = TS.match(line)
    return datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S.%f") if m else None


def q(v, p):
    if not v:
        return float("nan")
    v = sorted(v)
    return v[min(len(v) - 1, int(round(p * (len(v) - 1))))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--dwell", type=float, default=None, help="dwell 임계(s). 기본 = 로그의 graph settle 값, 없으면 3")
    a = ap.parse_args()

    rows = collections.defaultdict(list)   # trk -> [(t, mode, disp, r, z, dwell)]
    transits = {"3D": [0, 0], "2D": [0, 0]}  # [후보, 발생]
    dwell_thr = a.dwell
    t_first = t_last = None
    switch_lines = []
    with open(a.log, encoding="utf-8", errors="replace") as f:
        for line in f:
            t = ts(line)
            if not t:
                continue
            if (m := G.search(line)):
                rows[int(m.group(1))].append((t, m.group(2), float(m.group(3)), float(m.group(4)),
                                              float(m.group(5)), float(m.group(6)),
                                              float(m.group(7)) if m.group(7) else None,
                                              float(m.group(8)) if m.group(8) else None))
                t_first = t_first or t
                t_last = t
            elif (m := TR.search(line)):
                k = m.group(1)
                transits[k][0] += 1
                if float(m.group(2)) >= float(m.group(3)):
                    transits[k][1] += 1
            elif TR_REJ.search(line):
                transits["3D"][1] -= 1   # 직전 3D 후보가 F1(2D 미달)로 기각됨
            elif dwell_thr is None and (m := SETTLE.search(line)):
                dwell_thr = float(m.group(1))
            elif "tracker summary" in line or "class switch" in line:
                switch_lines.append(line.rstrip())
    dwell_thr = dwell_thr if dwell_thr is not None else 3.0
    if not t_first:
        print("no 'graph: trk=' debug lines (LOG_LEVEL=debug?)")
        return
    minutes = (t_last - t_first).total_seconds() / 60.0

    episodes, ended_dwell = 0, []
    per_track_eps = {}
    dz_step, z_range, z_series = [], [], []   # z_series: 정지 구간별 [(t, z)]
    gaps = []   # 같은 트랙 연속 줄 간격 (graph 갱신 주기)
    merges = 0
    ended_by = collections.Counter()   # leave / track_lost / run_end
    for trk, rs in rows.items():
        n_eps = 0
        prev_dwell = None
        prev_t = None
        fired = False
        last_inside_dwell = None
        seg = []
        held = None   # 방금 닫힌 episode (F2 빌드: 이어 붙이면 되살림) — (ended_dwell 인덱스, 닫힌 시각)
        for i, (t, mode, disp, r, z, dwell, d2, r2) in enumerate(rs):
            if i:
                gaps.append((t - rs[i - 1][0]).total_seconds())
            dt = (t - prev_t).total_seconds() if prev_t else 0.0
            new_seg = prev_dwell is not None and dwell < prev_dwell - 1e-6
            # F2 이어 붙이기: 새 구간이 이전 episode 의 시작 시각을 물려받아 dwell 이 경과 시간보다 크게 뛴다
            merged = (prev_dwell is not None and not new_seg and dwell > prev_dwell + dt + 0.5 and held is not None)
            if merged:
                ended_dwell.pop(held[0])
                ended_by["leave"] -= 1
                fired, held = True, None
                merges += 1
            if new_seg:
                if fired:
                    ended_dwell.append(last_inside_dwell)
                    ended_by["leave"] += 1
                    held = (len(ended_dwell) - 1, t)
                    if len(seg) >= 3:
                        z_series.append(seg)
                else:
                    held = held if held and (t - held[1]).total_seconds() < 15 else None
                fired, last_inside_dwell, seg = False, None, []
            # 반경 안: F1 빌드는 3D 가 반경 밖이어도 2D 가 반경 안이면 안 (z 만 흐른 것)
            inside = disp <= r or (mode == "3D" and d2 is not None and d2 <= r2)
            if inside:
                last_inside_dwell = dwell
            if not fired and inside and dwell >= dwell_thr:
                fired = True
                episodes += 1
                n_eps += 1
            if fired and mode == "3D" and inside:
                seg.append((t, z))
            prev_dwell, prev_t = dwell, t
        if fired:
            ended_dwell.append(last_inside_dwell)
            # 로그 끝 2 s 안에서 끝난 트랙 = 종료(endObservation), 아니면 트랙 소멸로 닫힘
            ended_by["run_end" if (t_last - rs[-1][0]).total_seconds() < 2.0 else "track_lost"] += 1
            if len(seg) >= 3:
                z_series.append(seg)
        per_track_eps[trk] = n_eps

    for seg in z_series:
        zs = [z for _, z in seg]
        z_range.append(max(zs) - min(zs))
        dz_step.extend(abs(b - a) for a, b in zip(zs, zs[1:]))

    def lag_med(lag):
        vals = []
        for seg in z_series:
            tsec = [(t - seg[0][0]).total_seconds() for t, _ in seg]
            for i, t0 in enumerate(tsec):
                j = bisect.bisect_left(tsec, t0 + lag)
                if j < len(tsec) and tsec[j] - (t0 + lag) < 0.2:
                    vals.append(abs(seg[j][1] - seg[i][1]))
        return (statistics.median(vals) if vals else float("nan")), len(vals)

    tr_total = transits["3D"][1] + transits["2D"][1]
    print(f"== {a.log}")
    print(f"  span {minutes:.2f} min (graph debug lines), tracks with lines: {len(rows)}, dwell threshold {dwell_thr}s")
    print(f"  graph update interval per track: p50 {q(gaps, .5)*1000:.0f} ms, p90 {q(gaps, .9)*1000:.0f} ms")
    print(f"  loitering episodes: {episodes} ({episodes / minutes:.1f}/min), F2 merges detected: {merges}")
    closed = sum(ended_by.values())
    print(f"  episodes closed by: leave {ended_by['leave']}, track lost {ended_by['track_lost']} "
          f"({100.0 * ended_by['track_lost'] / closed if closed else 0:.0f}%), run end {ended_by['run_end']}")
    top = sorted(per_track_eps.items(), key=lambda kv: -kv[1])[:5]
    print("  episodes per track (top): " + ", ".join(f"trk {k}={v}" for k, v in top))
    print(f"  ENDED dwell s: n={len(ended_dwell)} p10 {q(ended_dwell, .1):.1f} p50 {q(ended_dwell, .5):.1f} "
          f"p90 {q(ended_dwell, .9):.1f} max {max(ended_dwell) if ended_dwell else float('nan'):.1f}")
    print(f"  transits: {tr_total} ({tr_total / minutes:.1f}/min) "
          f"[3D {transits['3D'][1]}/{transits['3D'][0]} cand, 2D {transits['2D'][1]}/{transits['2D'][0]} cand]")
    print(f"  clip-target events (loitering STARTED+ENDED + transit, fall not counted): "
          f"{2 * episodes + tr_total}")
    print(f"  Z jitter in open episodes (smoothed Z, {len(z_series)} segments):")
    print(f"    per-update |dZ| p50 {q(dz_step, .5):.3f} p90 {q(dz_step, .9):.3f}")
    print(f"    Z range per segment p50 {q(z_range, .5):.3f} p90 {q(z_range, .9):.3f}")
    for lag in (0.2, 1.0, 2.0, 5.0):
        m, n = lag_med(lag)
        print(f"    |Z(t+{lag:g}s)-Z(t)| median {m:.3f} (n={n})")
    if switch_lines:
        print(f"  tracker class-switch / summary lines: {len(switch_lines)} (last 3 below)")
        for l in switch_lines[-3:]:
            print("    " + l[:200])


if __name__ == "__main__":
    main()
