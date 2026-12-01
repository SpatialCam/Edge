#!/usr/bin/env python3
"""가구 기준 위치 보정 평가: run_place_check.sh 로 모은 debug 로그를 정답표(LABELS.csv)와 대조한다.

판정 단위 = 프레임 × (주체, 가구) 판정 줄 1개 ("graph: place trk=.. furn=K(cls) ov=.. gap=.. zr=.. -> REL").
정답표 열: file, furniture(COCO 영문 이름 또는 any), expected, note
  expected: ON / IN_FRONT / NONE(ON·IN_FRONT 가 없어야) / NOT_ON / NOT_FRONT / EXCLUDE(평가 제외)
판정 기준(프레임 비율): ON·IN_FRONT 는 그 관계가 판정 줄의 50 % 이상, NONE·NOT_* 는 해당 관계가 10 % 미만.
출력: 영상별 관계 비율·통과 여부, 정답 관계별 깊이비(zr) 분포(τ_front·τ_behind 보정용), 발끝 gap 분포.
한계: 프레임 단위라 이벤트(1 s 다수결)보다 엄격하다. 정답은 영상 전체에 하나 — 구간별 정답이 아니다.

사용: place_check.py <로그 폴더> <LABELS.csv>
"""
import collections
import csv
import math
import os
import re
import sys

NUM = r"(-?(?:[\d.]+|inf|nan))"   # spdlog {:.2f} 는 inf/nan 을 그대로 찍는다
P = re.compile(r"graph: place trk=(\d+) furn=(\d+)\(([^)]*)\) ov=" + NUM + " gap=" + NUM + " zr=" + NUM + r" -> (\S+)")
SUMMARY = re.compile(r"graph place summary: .*")


def q(v, p):
    v = sorted(x for x in v if math.isfinite(x))
    if not v:
        return float("nan")
    return v[min(len(v) - 1, int(round(p * (len(v) - 1))))]


def load(path):
    rows = []
    summ = None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = P.search(line)
            if m:
                rows.append(dict(cls=m.group(3), ov=float(m.group(4)), gap=float(m.group(5)), zr=float(m.group(6)),
                                 rel=m.group(7)))
            elif (s := SUMMARY.search(line)):
                summ = s.group(0)
    return rows, summ


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    logdir, labels = sys.argv[1], sys.argv[2]
    with open(labels, encoding="utf-8") as f:
        label_rows = list(csv.DictReader(f))
    by_expected_zr = collections.defaultdict(list)
    by_expected_gap = collections.defaultdict(list)
    passed = total = 0
    print(f"{'file':<22} {'furn':<13} {'expect':<10} {'n':>5} {'ON':>5} {'FRONT':>6} {'behind':>6} {'none':>5} verdict")
    for lab in label_rows:
        name = os.path.splitext(lab["file"])[0]
        exp = lab["expected"]
        log = os.path.join(logdir, name + ".log")
        if exp == "EXCLUDE":
            print(f"{name:<22} {lab['furniture']:<13} {exp:<10} (excluded)")
            continue
        if not os.path.exists(log):
            print(f"{name:<22} {lab['furniture']:<13} {exp:<10} (no log)")
            continue
        rows, _ = load(log)
        if lab["furniture"] != "any":
            rows = [r for r in rows if r["cls"] == lab["furniture"]]
        n = len(rows)
        c = collections.Counter(r["rel"] for r in rows)
        frac = {k: (c[k] / n if n else 0.0) for k in ("ON", "IN_FRONT", "behind", "none")}
        if exp == "ON":
            ok = frac["ON"] >= 0.5
        elif exp == "IN_FRONT":
            ok = frac["IN_FRONT"] >= 0.5
        elif exp == "NONE":
            ok = frac["ON"] < 0.1 and frac["IN_FRONT"] < 0.1
        elif exp == "NOT_ON":
            ok = frac["ON"] < 0.1
        elif exp == "NOT_FRONT":
            ok = frac["IN_FRONT"] < 0.1
        else:
            ok = False
        if exp in ("ON", "IN_FRONT") and n == 0:
            ok = False   # 판정 줄이 없으면(가구 미인정·미검출) 실패로 센다
        total += 1
        passed += ok
        for r in rows:
            if math.isfinite(r["zr"]) and r["zr"] > 0:   # -1 = 깊이 없음
                by_expected_zr[exp].append(r["zr"])
            if math.isfinite(r["gap"]):
                by_expected_gap[exp].append(r["gap"])
        print(f"{name:<22} {lab['furniture']:<13} {exp:<10} {n:>5} {frac['ON']:>5.2f} {frac['IN_FRONT']:>6.2f} "
              f"{frac['behind']:>6.2f} {frac['none']:>5.2f} {'PASS' if ok else 'FAIL'}")
    print(f"\npassed {passed}/{total}")
    print("\nzr (z_subject / z_furniture) by expected relation — tau_front separates IN_FRONT (low) from ON:")
    for exp, v in sorted(by_expected_zr.items()):
        print(f"  {exp:<10} n={len(v):>5} p10 {q(v, .1):.2f} p25 {q(v, .25):.2f} p50 {q(v, .5):.2f} "
              f"p75 {q(v, .75):.2f} p90 {q(v, .9):.2f}")
    print("foot gap ((furniture bottom - subject bottom) / furniture height) by expected relation:")
    for exp, v in sorted(by_expected_gap.items()):
        print(f"  {exp:<10} n={len(v):>5} p10 {q(v, .1):.2f} p50 {q(v, .5):.2f} p90 {q(v, .9):.2f}")


if __name__ == "__main__":
    main()
