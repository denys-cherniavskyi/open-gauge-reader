"""Backlog N1: the pivot from the scale numbers instead of the points head.

On real photos the number-map head finds scale numbers well, while the pivot
and tip from the points head are often off. Printed scale numbers sit on an
arc around the pivot, so a circle through their places gives the pivot. The
reading then uses that pivot, the tip from the points head and the numbers,
with the same rule as the reader (scale rules v2, multiplier).

Works on a finished run of the reader with the number head (raw data kept),
no models. Circle: algebraic least squares (Kasa), on
  numbers  places of the scale numbers the reader used (>= 3 needed)
  marks    places the number head marked (read or not)
Kept only when the circle is believable: radius 0.15-0.7 of the cut-out,
mean distance off the circle under 8% of its radius, and the numbers spread
over at least 60 degrees of the arc. Otherwise the points head's pivot.

usage: geometry_from_numbers.py runs/<run with raw> [--rpm]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from rescore import hit, rounded
from scale_reader import read_v2


def circle(pts):
    """Centre and radius of the least-squares circle through the points, and
    the mean distance off it as a share of the radius."""
    p = np.asarray(pts, float)
    a = np.c_[2 * p[:, 0], 2 * p[:, 1], np.ones(len(p))]
    b = (p ** 2).sum(1)
    (cx, cy, c), *_ = np.linalg.lstsq(a, b, rcond=None)
    r = math.sqrt(max(c + cx * cx + cy * cy, 1e-9))
    off = float(np.mean(np.abs(np.hypot(p[:, 0] - cx, p[:, 1] - cy) - r))) / r
    return (float(cx), float(cy)), r, off


def arc_span(pts, c):
    """Largest angular extent (degrees) covered by the points around c."""
    a = sorted(math.degrees(math.atan2(y - c[1], x - c[0])) % 360 for x, y in pts)
    gaps = [b - a_ for a_, b in zip(a, a[1:])] + [a[0] + 360 - a[-1]]
    return 360 - max(gaps)


def believable(c, r, off, pts):
    return 0.15 * 512 <= r <= 0.7 * 512 and off < 0.08 and arc_span(pts, c) >= 60


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--rpm", action="store_true", help="RPM-10K run: right = within 1%% of the range")
    args = ap.parse_args()
    run = Path(args.run)
    rows = [json.loads(l) for l in (run / "answers.jsonl").read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r.get("raw")]
    variants = ("as run", "pivot from numbers", "pivot from marks", "pivot from numbers, else marks")
    hits = {v: [] for v in variants}
    errs = {v: [] for v in variants}
    used = {v: 0 for v in variants}
    moved = []
    for r in rows:
        p4 = r["raw"]["p4"]
        center, tip = tuple(p4[2]), tuple(p4[3])
        mult = r["raw"].get("multiplier", 1.0) or 1.0
        nums = [(v, x, y) for v, x, y in r["steps"]["numbers"]]
        marks = [(a, b) for a, b, _ in (r["raw"].get("marks") or [])]
        cands = {}
        if len(nums) >= 3:
            c, rad, off = circle([(x, y) for _, x, y in nums])
            if believable(c, rad, off, [(x, y) for _, x, y in nums]):
                cands["numbers"] = c
        if len(marks) >= 3:
            c, rad, off = circle(marks)
            if believable(c, rad, off, marks):
                cands["marks"] = c
        for v in variants:
            if v == "as run":
                cen = center
            elif v == "pivot from numbers":
                cen = cands.get("numbers", center)
            elif v == "pivot from marks":
                cen = cands.get("marks", center)
            else:
                cen = cands.get("numbers", cands.get("marks", center))
            used[v] += cen is not center
            val = read_v2(cen, tip, nums) if len(nums) >= 2 else None
            val = None if val is None else val * mult
            if args.rpm:
                e = None if val is None else abs(val - r["reading"]) / r["range"]
                errs[v].append(e)
                hits[v].append(e is not None and e <= 0.01)
            else:
                hits[v].append(hit(rounded(val, [a * mult for a, *_ in nums]), r["intervals"]))
        if "numbers" in cands:
            moved.append(math.dist(cands["numbers"], center) / 512)
    out = {"run": str(run), "photos": len(rows), "right": {v: round(float(np.mean(hits[v])), 4) for v in variants},
           "pivot_replaced_on": {v: used[v] for v in variants},
           "pivot_moved_median_share_of_cutout": round(float(np.median(moved)), 3) if moved else None}
    if args.rpm:
        out["right_means"] = "within 1% of the range"
        out["within"] = {v: {f"{t}pct": round(float(np.mean([e is not None and e <= t / 100 for e in errs[v]])), 3) for t in (1, 2, 5, 10)}
                         for v in variants}
    print(json.dumps(out, indent=2))
    (run / "geometry_from_numbers.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
