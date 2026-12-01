#!/usr/bin/env python3
"""LOG_LEVEL=debug 엣지 로그의 가구 기준 위치 판정 줄을 집계한다 (보정·Jetson 비용 확인용).

쓰는 줄 (spatio_temporal_graph.cpp judgeSubject):
  graph: place trk=T furn=K(cls) ov=O gap=G zr=Z -> REL        REL = ON / IN_FRONT / behind / screen / none
  graph place summary: judged=.. pairs=.. (...) judge time mean=..us max=..us   (종료 시 1줄)

출력: 가구 클래스 × 관계별 프레임 수, 관계별 깊이비(zr) 분위, 깊이 없는 판정 비율, 종료 요약(판정 비용).
사용: place_stats.py LOG [LOG ...]
"""
import collections
import re
import sys

P = re.compile(r"graph: place trk=(\d+) furn=(\d+)\(([^)]*)\) ov=([\d.]+) gap=(-?[\d.]+) zr=(-?[\d.]+) -> (\S+)")
S = re.compile(r"graph place summary: .*")


def q(v, p):
    if not v:
        return float("nan")
    v = sorted(v)
    return v[min(len(v) - 1, int(round(p * (len(v) - 1))))]


for path in sys.argv[1:]:
    by = collections.Counter()
    zr = collections.defaultdict(list)
    nodepth = collections.Counter()
    summary = None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = P.search(line)
            if m:
                cls, rel, z = m.group(3), m.group(7), float(m.group(6))
                by[(cls, rel)] += 1
                if z > 0:
                    zr[rel].append(z)
                else:
                    nodepth[rel] += 1
            elif (s := S.search(line)):
                summary = s.group(0)
    print(f"== {path}")
    if not by:
        print("  no place debug lines (LOG_LEVEL=debug? furniture in view?)")
    for (cls, rel), n in sorted(by.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"  {cls:<14} {rel:<9} {n}")
    for rel, v in sorted(zr.items()):
        print(f"  zr[{rel}] n={len(v)} p10 {q(v, .1):.2f} p50 {q(v, .5):.2f} p90 {q(v, .9):.2f}"
              f" (no depth: {nodepth[rel]})")
    if summary:
        print("  " + summary)
