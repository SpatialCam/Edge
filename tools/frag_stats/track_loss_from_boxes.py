#!/usr/bin/env python3
"""트랙 소실 원인과 정지 중 박스 흔들림을 박스 로그로 센다 (TRACKER_LOG_BOXES=1 + LOG_LEVEL=debug 로그).

쓰는 줄:
  trkbox: on frame=WxH ...                                   좌표계 (경계 판정)
  trkbox: ts=MS id=N c=C b=x,y,w,h cf=F h=H iou=V            매칭된 대상 클래스 트랙 (매 update)
  trkbox: spawn ts=MS id=N c=C b=... near=ID|- near_iou=V near_cd=D near_dt=MS dup=ID|- dup_iou=V
  trkbox: prune ts=MS id=N c=C last=x,y,w,h hits=H age=MS [seen=MS] since=MS   (seen = 관측 누적, 예전 로그에는 없음)
  trkbox: clear n=K
  graph: trk=N 3D|2D disp=... r=... Z=... dwell=Ss d2=D/Rpx   (frag_from_debug_log.py 와 같은 줄, episode 판정)

트랙 제거(prune) 하나의 분류 (먼저 맞는 것):
  replaced   제거 전에 이 트랙을 near 로 가리킨 spawn 이 있음 = 검출은 있었는데 IoU 미달로 새 트랙이 됨
             (near_dt <= 250 ms: 즉시 / 그 이상: 짧게 놓친 뒤)
  dup        이 트랙이 매칭된 프레임에 이 트랙을 dup(IoU >= 0.3)으로 가리킨 spawn 이 있고 그 새 트랙이 이 트랙보다 오래 삶
  exit       마지막 박스가 좌·우 경계(margin px) 에 닿음 — 실제 이탈. 위·아래 경계 접촉은 열로만 센다
             (근접 카메라는 하체가 늘 아래로 잘리고, 클로즈업이면 머리가 위로 잘림 — 이탈 근거가 아님)
  reappear   제거 뒤 15 s 안에 마지막 박스 근처(중심 거리 <= 박스 높이)에 같은 클래스 그룹 spawn — 가림·긴 미검출 후 재등장
  gone       그 밖 (화면 밖으로 나갔지만 경계 판정에 안 걸림, 다시 안 나타남 등)

정지 중 흔들림 (크기 비례 2D 반경 k 보정용):
  episode 가 열린 동안(반경 안 graph 줄) 같은 프레임의 박스로, 구간 중심 median 에서의 거리 / 구간 박스 높이 median 분포를
  박스 높이 구간(< 300, 300–600, >= 600 px)별로. 구간이 실제로 끝난(떠남) 순간의 같은 값도 따로.

사용: track_loss_from_boxes.py LOG [--dwell 3.0] [--margin 10] [--cases N]
"""
import argparse
import collections
import re
import statistics
from datetime import datetime

TS = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+)\]")
ON = re.compile(r"trkbox: on frame=(\d+)x(\d+)")
BOX = re.compile(r"trkbox: ts=(\d+) id=(\d+) c=(-?\d+) b=(-?\d+),(-?\d+),(\d+),(\d+) cf=([\d.]+) h=(\d+) iou=(-?[\d.]+)")
SPAWN = re.compile(r"trkbox: spawn ts=(\d+) id=(\d+) c=(-?\d+) b=(-?\d+),(-?\d+),(\d+),(\d+) cf=([\d.]+) "
                   r"near=(\d+|-) near_iou=([\d.]+) near_cd=([\d.]+) near_dt=(\d+) dup=(\d+|-) dup_iou=([\d.]+)")
PRUNE = re.compile(r"trkbox: prune ts=(\d+) id=(\d+) c=(-?\d+) last=(-?\d+),(-?\d+),(\d+),(\d+) hits=(\d+) "
                   r"age=(\d+)(?: seen=\d+)? since=(\d+)")
G = re.compile(r"graph: trk=(\d+) (3D|2D) disp=([\d.]+) r=([\d.]+) Z=(-?[\d.]+) dwell=([\d.]+)s"
               r"(?: d2=([\d.]+)/([\d.]+)px)?")
SETTLE = re.compile(r"graph settle: .*dwell=([\d.]+)s")
PERSON_GROUP = {0}
PET_GROUP = {15, 16}


def group(c):
    return 0 if c in PERSON_GROUP else 1 if c in PET_GROUP else 1000 + c


def q(v, p):
    if not v:
        return float("nan")
    v = sorted(v)
    return v[min(len(v) - 1, int(round(p * (len(v) - 1))))]


def center(b):
    return (b[0] + b[2] / 2.0, b[1] + b[3] / 2.0)


def hbin(h):
    return "<300" if h < 300 else "300-600" if h < 600 else ">=600"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--dwell", type=float, default=None)
    ap.add_argument("--margin", type=int, default=10)
    ap.add_argument("--cases", type=int, default=0, help="print N prunes per class")
    a = ap.parse_args()

    W = H = None
    boxes = collections.defaultdict(list)    # id -> [(ms, box, wall)]
    spawns = []                              # (ms, id, c, box, near, near_iou, near_cd, near_dt, dup, dup_iou)
    prunes = []                              # (ms, id, c, box, hits, age, since)
    glines = collections.defaultdict(list)   # trk -> [(wall, mode, disp, r, dwell, d2, r2)]
    dwell_thr = a.dwell
    clears = 0
    with open(a.log, encoding="utf-8", errors="replace") as f:
        for line in f:
            m0 = TS.match(line)
            wall = datetime.strptime(m0.group(1), "%Y-%m-%d %H:%M:%S.%f") if m0 else None
            if (m := BOX.search(line)):
                boxes[int(m.group(2))].append((int(m.group(1)), tuple(int(m.group(i)) for i in range(4, 8)), wall))
            elif (m := SPAWN.search(line)):
                spawns.append((int(m.group(1)), int(m.group(2)), int(m.group(3)),
                               tuple(int(m.group(i)) for i in range(4, 8)),
                               None if m.group(9) == "-" else int(m.group(9)), float(m.group(10)),
                               float(m.group(11)), int(m.group(12)),
                               None if m.group(13) == "-" else int(m.group(13)), float(m.group(14))))
            elif (m := PRUNE.search(line)):
                prunes.append((int(m.group(1)), int(m.group(2)), int(m.group(3)),
                               tuple(int(m.group(i)) for i in range(4, 8)), int(m.group(8)), int(m.group(9)),
                               int(m.group(10))))
            elif (m := G.search(line)):
                glines[int(m.group(1))].append((wall, m.group(2), float(m.group(3)), float(m.group(4)),
                                                float(m.group(6)),
                                                float(m.group(7)) if m.group(7) else None,
                                                float(m.group(8)) if m.group(8) else None))
            elif (m := ON.search(line)):
                W, H = int(m.group(1)), int(m.group(2))
            elif dwell_thr is None and (m := SETTLE.search(line)):
                dwell_thr = float(m.group(1))
            elif "trkbox: clear" in line:
                clears += 1
    if W is None:
        print("no 'trkbox: on' line (TRACKER_LOG_BOXES=1?)")
        return
    dwell_thr = dwell_thr if dwell_thr is not None else 3.0
    spawn_by_id = {s[1]: s for s in spawns}
    last_ms = {k: v[-1][0] for k, v in boxes.items()}
    first_ms = {k: v[0][0] for k, v in boxes.items()}
    for s in spawns:
        first_ms.setdefault(s[1], s[0])

    # ---- episode 재구성 (frag_from_debug_log.py 와 같은 규칙, 요약판) ----
    def inside(r):
        _, mode, disp, rad, _, d2, r2 = r
        return disp <= rad or (mode == "3D" and d2 is not None and d2 <= r2)

    open_at_end = set()        # 마지막까지 episode 가 열려 있던 트랙 (소멸이 episode 를 닫음)
    ep_frames = []             # (trk, seg_no, wall) — 열린 episode 의 반경 안 프레임
    leave_walls = []           # (trk, seg_no, wall) — episode 가 떠남으로 끝난 순간 (seg_no = 끝난 구간)
    for trk, rs in glines.items():
        fired, prev_dwell, seg_no = False, None, 0
        for r in rs:
            if prev_dwell is not None and r[4] < prev_dwell - 1e-6:
                if fired:
                    leave_walls.append((trk, seg_no, r[0]))
                fired, seg_no = False, seg_no + 1
            if not fired and inside(r) and r[4] >= dwell_thr:
                fired = True
            if fired and inside(r):
                ep_frames.append((trk, seg_no, r[0]))
            prev_dwell = r[4]
        if fired:
            open_at_end.add(trk)

    # ---- prune 분류 ----
    m = a.margin
    cls = collections.Counter()
    cls_ep = collections.Counter()
    tb = collections.Counter()   # (class, 'T'|'B') 위·아래 경계 접촉
    examples = collections.defaultdict(list)
    replaced_iou, replaced_cd, reappear_s = [], [], []
    for (ms, tid, c, b, hits, age, since) in prunes:
        x, y, w, h = b
        side = x <= m or x + w >= W - m
        edge_tb = ("T" if y <= m else "") + ("B" if y + h >= H - m else "")
        last = ms - since
        why, info = "gone", ""
        rep = [s for s in spawns if s[4] == tid and last < s[0] <= ms]
        dup = [s for s in spawns if s[8] == tid and s[9] >= 0.3 and first_ms.get(tid, 0) <= s[0] <= last
               and last_ms.get(s[1], s[0]) > last]
        if rep:
            s = rep[0]
            why = "replaced_now" if s[7] <= 250 else "replaced_gap"
            replaced_iou.append(s[5])
            replaced_cd.append(s[6])
            info = f"new={s[1]} near_iou={s[5]:.2f} near_cd={s[6]:.2f} dt={s[7]}ms"
        elif dup:
            why = "dup"
            info = f"new={dup[0][1]} dup_iou={dup[0][9]:.2f}"
        elif side:
            why = "exit"
        else:
            # 마지막 관측 뒤 15 s 안, 마지막 박스 근처의 같은 그룹 새 트랙 (near 로 이 트랙을 안 가리킨 것)
            cx, cy = center(b)
            for s in spawns:
                if s[0] <= last or s[0] > last + 15000 or group(s[2]) != group(c):
                    continue
                sx, sy = center(s[3])
                if ((sx - cx) ** 2 + (sy - cy) ** 2) ** 0.5 <= max(h, s[3][3]):
                    why = "reappear"
                    reappear_s.append((s[0] - last) / 1000.0)
                    info = f"new={s[1]} after {(s[0] - last) / 1000.0:.1f}s"
                    break
        cls[why] += 1
        ep = tid in open_at_end
        if ep:
            cls_ep[why] += 1
        for e in edge_tb:
            tb[(why, e)] += 1
        examples[why].append((tid, round(last / 1000.0, 1), ep, b, edge_tb or "-", info))

    order = ["exit", "replaced_now", "replaced_gap", "dup", "reappear", "gone"]
    tot, tot_ep = sum(cls.values()), sum(cls_ep.values())
    print(f"== {a.log}  frame {W}x{H}  dwell {dwell_thr}s  prunes {tot} (episode open at prune {tot_ep}), clears {clears}")
    print(f"  {'class':13s} {'all':>9s} {'episode':>11s}  top/bottom-edge")
    for k in order:
        print(f"  {k:13s} {cls[k]:3d} ({100 * cls[k] / tot if tot else 0:3.0f}%) {cls_ep[k]:3d} "
              f"({100 * cls_ep[k] / tot_ep if tot_ep else 0:3.0f}%)  {tb[(k, 'T')]}/{tb[(k, 'B')]}")
    ne = tot_ep - cls_ep["exit"]
    print(f"  episode closed by loss excluding exits: {ne}")
    if replaced_iou:
        print(f"  replaced: near_iou p50 {q(replaced_iou, .5):.2f} max {max(replaced_iou):.2f}, "
              f"near_cd p50 {q(replaced_cd, .5):.2f} p90 {q(replaced_cd, .9):.2f}")
    if reappear_s:
        print(f"  reappear after: p50 {q(reappear_s, .5):.1f}s p90 {q(reappear_s, .9):.1f}s "
              f"(<=10s: {sum(1 for v in reappear_s if v <= 10)}/{len(reappear_s)})")

    # ---- 정지 중 흔들림 (d / h) ----
    by_wall = collections.defaultdict(dict)   # trk -> wall -> box
    for tid, rs in boxes.items():
        for (_, b, wall) in rs:
            by_wall[tid][wall] = b
    segs = collections.defaultdict(list)
    for trk, seg_no, wall in ep_frames:
        b = by_wall.get(trk, {}).get(wall)
        if b:
            segs[(trk, seg_no)].append(b)
    dev = collections.defaultdict(list)
    seg_ref = {}
    for key, bs in segs.items():
        if len(bs) < 5:
            continue
        mx = statistics.median(center(b)[0] for b in bs)
        my = statistics.median(center(b)[1] for b in bs)
        mh = statistics.median(b[3] for b in bs)
        seg_ref[key] = (mx, my, mh)
        for b in bs:
            cx, cy = center(b)
            dev[hbin(mh)].append(((cx - mx) ** 2 + (cy - my) ** 2) ** 0.5 / mh)
    print("  stationary center deviation / box height (open episodes, inside radius):")
    for k in ("<300", "300-600", ">=600"):
        v = dev[k]
        if v:
            print(f"    h {k:7s} n={len(v):5d}  p50 {q(v, .5):.3f}  p90 {q(v, .9):.3f}  p95 {q(v, .95):.3f}  "
                  f"p99 {q(v, .99):.3f}")
    lv = []
    for trk, seg_no, wall in leave_walls:
        b = by_wall.get(trk, {}).get(wall)
        ref = seg_ref.get((trk, seg_no))
        if b and ref:
            mx, my, mh = ref
            cx, cy = center(b)
            lv.append(((cx - mx) ** 2 + (cy - my) ** 2) ** 0.5 / mh)
    if lv:
        print(f"  at leave (episode ended by moving): n={len(lv)} d/h p10 {q(lv, .1):.3f} p50 {q(lv, .5):.3f}")

    if a.cases:
        print("  cases (trk, last_seen_s, episode, last_box, top/bottom, info):")
        for k in order:
            for e in [e for e in examples[k] if e[2]][: a.cases]:
                print(f"    {k:13s} {e}")


if __name__ == "__main__":
    main()
