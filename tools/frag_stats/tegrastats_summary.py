#!/usr/bin/env python3
"""tegrastats 로그 → RAM / CPU(코어 평균) / GPU(GR3D) / 전력(VDD_IN) / 온도(tj) 의 평균·최대.

--skip-idle: GR3D 가 0% 인 앞뒤 구간(기동·종료)을 뺀다 (측정 구간만).
사용: tegrastats_summary.py LOG [--skip-idle]
"""
import argparse
import re
import statistics

RAM = re.compile(r"RAM (\d+)/(\d+)MB")
CPU = re.compile(r"CPU \[([^\]]*)\]")
GPU = re.compile(r"GR3D_FREQ (\d+)%")
PWR = re.compile(r"VDD_IN (\d+)mW")
TJ = re.compile(r"tj@([\d.]+)C")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--skip-idle", action="store_true")
    a = ap.parse_args()
    rows = []
    for line in open(a.log, encoding="utf-8", errors="replace"):
        r, c, g = RAM.search(line), CPU.search(line), GPU.search(line)
        if not (r and c and g):
            continue
        cores = [int(x.split("%")[0]) for x in c.group(1).split(",") if "%" in x]
        p, t = PWR.search(line), TJ.search(line)
        rows.append(dict(ram=int(r.group(1)), ram_total=int(r.group(2)), cpu=statistics.mean(cores) if cores else 0,
                         cpu_max_core=max(cores) if cores else 0, gpu=int(g.group(1)),
                         pwr=int(p.group(1)) if p else None, tj=float(t.group(1)) if t else None))
    if a.skip_idle:
        busy = [i for i, x in enumerate(rows) if x["gpu"] > 0]
        if busy:
            rows = rows[busy[0]:busy[-1] + 1]
    if not rows:
        print("no tegrastats lines")
        return

    def s(key, unit=""):
        v = [x[key] for x in rows if x[key] is not None]
        return f"avg {statistics.mean(v):.0f}{unit} max {max(v):.0f}{unit}" if v else "n/a"

    print(f"== {a.log} ({len(rows)} samples{', busy window' if a.skip_idle else ''})")
    print(f"  RAM used MB: {s('ram')} (of {rows[0]['ram_total']})")
    print(f"  CPU % (mean of cores): {s('cpu', '%')}, busiest core {s('cpu_max_core', '%')}")
    print(f"  GPU GR3D %: {s('gpu', '%')}")
    print(f"  VDD_IN mW: {s('pwr')}, tj C: {s('tj')}")


if __name__ == "__main__":
    main()
