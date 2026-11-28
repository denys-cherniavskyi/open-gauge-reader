"""Fuel gauges read by their own marks. On MeasureBench every fuel gauge is answered wrong (0 of 14):
the scale is 0 - 1/2 - 1 (or E - F), the text recognition reads "1/2" as 1, 2, 12
or 22, numbers of the speedometer next to it ("26", "20", "1000") get in, and the
pivot sits above the arc. Re-scored on saved runs, applied only when the question
names a fuel gauge (units.question_kind) and the scale is not printed in
percent:
- marks from the recognised text, exact words only: "0", "E", "R" -> 0; "1", "F" -> 1;
  "1/2", "½" -> 0.5; "1/4" -> 0.25; "3/4" -> 0.75; anything else is ignored;
- a value with no text mark takes the scale end the points head found (min end 0,
  max end 1);
- the reading: the needle's angle about the pivot, interpolated between the marks
  along the arc from 0 to 1 (the long way round when 1/2 says so), clamped to 0-1.
Designed after looking at 8 of the 14 photos, so these 14 are no independent check.

usage: fuel_read.py --run runs/2026-11-25_V5-measurebench
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "reader"))  # the reader's modules

import argparse
import json
import math
from pathlib import Path

import pyarrow.parquet as pq
from units import question_kind

ROOT = Path(__file__).resolve().parent.parent
MARKS = {"0": 0.0, "e": 0.0, "r": 0.0, "1": 1.0, "f": 1.0, "1/2": 0.5, "½": 0.5, "1/4": 0.25, "¼": 0.25, "3/4": 0.75, "¾": 0.75}


def ang(c, p):
    return math.degrees(math.atan2(p[1] - c[1], p[0] - c[0]))


def wrap(d):
    return (d + 180) % 360 - 180


def fuel_value(r):
    s = r["steps"]
    c = s["center"]
    marks = {}
    for t in (r.get("raw") or {}).get("ocr") or []:
        v = MARKS.get(t["text"].strip().lower().replace(" ", ""))
        if v is not None:
            x, y, w, h = t["box"]
            marks.setdefault(v, (x + w / 2, y + h / 2))
    p4 = (r.get("raw") or {}).get("p4")
    if 0.0 not in marks and s.get("min_end"):
        marks[0.0] = tuple(s["min_end"])
    if 1.0 not in marks and p4:
        marks[1.0] = tuple(p4[0])
    if 0.0 not in marks or 1.0 not in marks:
        return None
    a0 = ang(c, marks[0.0])
    d = wrap(ang(c, marks[1.0]) - a0)
    if 0.5 in marks:  # the half mark says which way the arc runs
        h = wrap(ang(c, marks[0.5]) - a0)
        if not (0 < h < d or d < h < 0):
            d = d - 360 * (1 if d > 0 else -1)
    if abs(d) < 1:
        return None
    pts = sorted((wrap(ang(c, p) - a0) * (1 if d > 0 else -1) % 360 if v > 0 else 0.0, v) for v, p in marks.items())
    pts = [(a if v < 1 else abs(d), v) for a, v in pts]
    t = wrap(ang(c, s["tip"]) - a0) * (1 if d > 0 else -1) % 360
    if t > abs(d) + (360 - abs(d)) / 2:  # past 0 on the short side: below the 0 mark
        t -= 360
    pts = sorted(pts)
    if t <= pts[0][0]:
        return 0.0
    for (ta, va), (tb, vb) in zip(pts, pts[1:]):
        if t <= tb:
            return round(va + (vb - va) * (t - ta) / max(tb - ta, 1e-6), 4)
    return 1.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    q = {r["question_id"]: r["question"] for r in pq.read_table(ROOT / "data/MeasureBench/real_world.parquet", columns=["question_id", "question"]).to_pylist()}
    rows = [json.loads(l) for l in (Path(args.run) / "answers.jsonl").read_text().splitlines() if l.strip()]
    before = after = n = 0
    per = []
    for r in rows:
        if question_kind(q[r["id"]]) != "fuel_gauge":
            continue
        n += 1
        texts = [t["text"] for t in (r.get("raw") or {}).get("ocr") or []]
        percent = any("%" in t for t in texts) and len(r.get("numbers_read") or []) >= 2
        v = r["rounded"] if r.get("rounded") is not None else r["value"]
        nv = v if percent else fuel_value(r)
        hit = lambda x: x is not None and any(lo <= x <= hi for lo, hi in r["intervals"] if not isinstance(lo, str))
        before += hit(v)
        after += hit(nv)
        per.append({"id": r["id"], "truth": r["intervals"], "before": v, "after": nv, "percent_scale": percent})
        print(per[-1])
    print(f"fuel gauges {n}: right {before} -> {after}")
    (ROOT / "runs" / f"fuel_read_{Path(args.run).name}.json").write_text(json.dumps({"before": before, "after": after, "photos": per}, indent=1) + "\n")


if __name__ == "__main__":
    main()
