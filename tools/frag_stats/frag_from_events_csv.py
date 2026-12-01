#!/usr/bin/env python3
"""목 서버(--events-csv) 이벤트 CSV 로 파편화 지표를 센다 (서버 DB 불필요).

지표: 분당 Loitering episode(Started 와 서로 다른 episode_id 수), 분당 Transit(Settled / ExitedFrame),
      ENDED dwell 분포, 클립 대상 이벤트 수(기본 CLIP_EVENT_TYPES = fall,loitering,transit), 트랙별 episode 수.
구간 길이는 --minutes 로 주거나(재생 길이), 없으면 첫·마지막 이벤트 사이.

사용: frag_from_events_csv.py EVENTS.csv [--minutes M] [--label NAME]
"""
import argparse
import collections
import csv


def q(v, p):
    if not v:
        return float("nan")
    v = sorted(v)
    return v[min(len(v) - 1, int(round(p * (len(v) - 1))))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--minutes", type=float)
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.csv, encoding="utf-8")))
    if not rows:
        print("no events")
        return
    walls = [int(r["wall_ms"]) for r in rows if r["wall_ms"]]
    minutes = a.minutes or max(1e-9, (max(walls) - min(walls)) / 60000.0)
    by_type = collections.Counter(r["type"] for r in rows)
    started = [r for r in rows if r["type"] == "LOITERING" and r["phase"] == "STARTED"]
    ended = [r for r in rows if r["type"] == "LOITERING" and r["phase"] == "ENDED"]
    episodes = {r["episode_id"] for r in rows if r["type"] == "LOITERING" and r["episode_id"]}
    transits = [r for r in rows if r["type"] == "TRANSIT"]
    tend = collections.Counter(r["transit_end"] for r in transits)
    dwell = [float(r["dwell_sec"]) for r in ended if r["dwell_sec"]]
    cut = sum(1 for r in ended if "camera input stopped" in r["semantic_tag"])   # describe() 의 관측 단절 문장
    clips = sum(by_type[t] for t in ("LOITERING", "FALL", "TRANSIT"))
    per_track = collections.Counter(r["track_id"] for r in started)
    print(f"== {a.label or a.csv}  ({minutes:.2f} min)")
    print(f"  events by type: " + ", ".join(f"{k}={v}" for k, v in sorted(by_type.items())))
    print(f"  loitering episodes: {len(episodes)} ({len(episodes) / minutes:.1f}/min), STARTED {len(started)}, "
          f"ENDED {len(ended)}")
    print(f"  transits: {len(transits)} ({len(transits) / minutes:.1f}/min) "
          f"[settled {tend.get('SETTLED', 0)}, exited {tend.get('EXITED_FRAME', 0)}]")
    print(f"  ENDED dwell s: p10 {q(dwell, .1):.1f} p50 {q(dwell, .5):.1f} p90 {q(dwell, .9):.1f} "
          f"max {max(dwell) if dwell else float('nan'):.1f} (input-stopped: {cut})")
    print(f"  clip-target events (fall+loitering+transit): {clips} ({clips / minutes:.1f}/min)")
    print("  episodes per track (top): " + ", ".join(f"trk {k}={v}" for k, v in per_track.most_common(5)))


if __name__ == "__main__":
    main()
