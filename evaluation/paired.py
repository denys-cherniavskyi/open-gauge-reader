"""Two runs of the same set side by side, photo by photo: how many each gets
right, how many the second fixes and breaks, and the same for each half of
the set (first and second half by photo order, and odd and even photos: MeasureBench is ordered by kind) so a gain that lives in one half shows up.

Sets are told apart by their answers: MeasureBench (hit_rounded), the drawn
set and RPM-10K (error as a share of the scale span; thresholds 2% and 5%
for drawn, 1/2/5/10% for RPM-10K). No answer counts as wrong.

usage: paired.py <run A> <run B>   (folders with answers.jsonl)
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "src"))  # the reader lives in src/

import argparse
import json
from pathlib import Path


def load(run):
    return {r["id"]: r for r in map(json.loads, (Path(run) / "answers.jsonl").read_text().splitlines()) if r}


def checks(r):
    if "hit_rounded" in r:
        return {"right": bool(r["hit_rounded"])}
    e = r.get("error")
    ok = lambda t: e is not None and r.get("value") is not None and e <= t
    if "reading" in r:
        return {f"within {int(t * 100)}%": ok(t) for t in (0.01, 0.02, 0.05, 0.10)}
    return {f"within {int(t * 100)}%": ok(t) for t in (0.02, 0.05)}


def main() -> None:
    ap = argparse.ArgumentParser(description="two runs of the same set side by side, photo by photo")
    ap.add_argument("run_a")
    ap.add_argument("run_b")
    args = ap.parse_args()
    a, b = load(args.run_a), load(args.run_b)
    ids = [i for i in a if i in b]
    print(f"{Path(args.run_a).name} vs {Path(args.run_b).name}: {len(ids)} photos in both")
    for name in checks(a[ids[0]]):
        ra = [checks(a[i])[name] for i in ids]
        rb = [checks(b[i])[name] for i in ids]
        fixed = sum(y and not x for x, y in zip(ra, rb))
        broke = sum(x and not y for x, y in zip(ra, rb))
        h = len(ids) // 2
        halves = [(sum(rb[s]) - sum(ra[s])) for s in (slice(0, h), slice(h, None), slice(0, None, 2), slice(1, None, 2))]
        print(f"  {name:>10}: {sum(ra)} -> {sum(rb)} ({sum(ra) / len(ids):.1%} -> {sum(rb) / len(ids):.1%});"
              f" fixed {fixed}, broke {broke}; halves {halves[0]:+d} / {halves[1]:+d}, odd/even {halves[2]:+d} / {halves[3]:+d}")


if __name__ == "__main__":
    main()
