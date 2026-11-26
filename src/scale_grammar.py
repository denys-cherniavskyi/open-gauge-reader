"""Scale grammar: pick, from all numbers the text recognition read, the longest
row that looks like a real printed scale.

A printed linear scale is a row of numbers whose angle around the pivot grows
evenly with the value: one straight line "angle -> value". Its step is round
(1, 2, 2.5, 5 x 10^n). Text recognition adds foreign numbers (model, class,
second scale) and loses decimal points ("2.5" -> "25", "0.5" -> "5"). So:

  - every candidate number may also be read as /10 or /100 (a lost point);
  - every pair of candidates, in both directions around the dial, proposes a
    line; a candidate agrees with it if, in one of its readings, it sits within
    6 degrees of where the line puts that value;
  - the line with most agreeing numbers wins; ties: a round step, then fewer
    changed readings, then clockwise;
  - the needle is read on the line refitted to the agreeing numbers.

Non-linear scales (log ammeters, some ohm scales) do not fit one line; there
the row is short and the result no better than before.

usage: scale_grammar.py runs/<real-photo run with raw data> [--extra second_pass_texts.json]
"""

from __future__ import annotations

import itertools
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from geometry import angle
from rescore import hit, rounded

_NUMBER = re.compile(r"^[-+]?\d+(?:[.,]\d+)?$")
NICE = (1.0, 2.0, 2.5, 5.0)
TOL_DEG = 6.0


def candidates(texts, center, radius, inner=0.25, outer=2.5):
    out = []
    for t in texts:
        for tok in t["text"].replace("−", "-").replace("–", "-").split():
            if not _NUMBER.match(tok) or len(tok.lstrip("-+")) > 5:
                continue
            x, y, w, h = t["box"]
            cx, cy = x + w / 2, y + h / 2
            d = math.dist((cx, cy), center) / max(radius, 1.0)
            if inner <= d <= outer:
                v = float(tok.replace(",", "."))
                readings = [(v, 0)]
                if "." not in tok and "," not in tok and abs(v) >= 1:
                    readings += [(v / 10, 1), (v / 100, 1)] if abs(v) >= 10 else [(v / 10, 1)]
                out.append({"x": cx, "y": cy, "angle": angle((cx, cy), center), "readings": readings})
    return out


def is_round_step(values):
    vals = sorted(set(round(v, 6) for v in values))
    if len(vals) < 2:
        return False
    diffs = [b - a for a, b in zip(vals, vals[1:])]
    step = min(diffs)
    if step <= 0:
        return False
    k = 10 ** math.floor(math.log10(step))
    if not any(abs(step / k - n) < 1e-6 for n in NICE + (10.0,)):
        return False
    return all(abs(d / step - round(d / step)) < 1e-3 for d in diffs)


def best_row(cands):
    """(slope, intercept, direction, start angle, chosen [(position, value)], changed) or None."""
    best, best_key = None, None
    for direction in (-1.0, 1.0):
        for i, j in itertools.permutations(range(len(cands)), 2):
            ci, cj = cands[i], cands[j]
            start = ci["angle"]
            pos = lambda c: ((direction * (c["angle"] - start)) % 360.0)  # noqa: E731
            pj = pos(cj)
            if pj < 3 or pj > 345:
                continue
            for (vi, chi), (vj, chj) in itertools.product(ci["readings"], cj["readings"]):
                if vj <= vi:
                    continue
                a = (vj - vi) / pj  # value per degree from ci
                chosen, changed = [], 0
                for c in cands:
                    p = pos(c)
                    if p > 345:
                        p -= 360.0
                    fits = [(abs((v - vi) / a - p), v, ch) for v, ch in c["readings"]]
                    err, v, ch = min(fits)
                    if err <= TOL_DEG:
                        chosen.append((p, v))
                        changed += ch
                vals = [v for _, v in chosen]
                if len(set(vals)) < 2:
                    continue
                key = (len(set(vals)), is_round_step(vals), -changed, direction == -1.0)
                if best_key is None or key > best_key:
                    best_key, best = key, (direction, start, chosen, changed)
    return best


def grammar_read(texts, center, tip, radius):
    cands = candidates(texts, center, radius)
    if len(cands) < 2:
        return None, []
    row = best_row(cands)
    if row is None:
        return None, []
    direction, start, chosen, _ = row
    # The grammar picks the numbers and their readings; the needle is read as
    # before, between the two picked numbers around it (local, so a tilted
    # photo or a slightly wrong pivot bends the result less than one line).
    by_value = {}
    for p, v in chosen:
        by_value.setdefault(round(v, 6), (p, v))
    marks = sorted(by_value.values(), key=lambda m: m[0])
    clean = []
    for p, v in marks:
        if clean and p - clean[-1][0] < 0.5:
            continue
        clean.append((p, v))
    if len(clean) < 2:
        return None, chosen
    t = (direction * (angle(tip, center) - start)) % 360.0
    lo, hi = clean[0][0], clean[-1][0]
    if t > hi + (360 - (hi - lo)) / 2:  # in the gap below the first number
        t -= 360.0
    if all(b[1] > a[1] for a, b in zip(clean, clean[1:])):
        for k in range(len(clean) - 1):
            if t <= clean[k + 1][0] or k == len(clean) - 2:
                (p0, v0), (p1, v1) = clean[k], clean[k + 1]
                return float(v0 + (t - p0) / (p1 - p0) * (v1 - v0)), chosen
    pos = np.array([p for p, _ in clean])
    val = np.array([v for _, v in clean])
    a_, b_ = np.polyfit(pos, val, 1)
    return float(a_ * t + b_), chosen


def main() -> None:
    run = Path(sys.argv[1])
    extra = {}
    if len(sys.argv) > 3 and sys.argv[2] == "--extra":
        extra = json.loads(Path(sys.argv[3]).read_text())
    rows = [json.loads(l) for l in (run / "answers.jsonl").read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r.get("raw")]
    hits, by_kind, answered = [], {}, []
    for r in rows:
        p4 = r["raw"]["p4"]
        texts = r["raw"]["ocr"] + extra.get(r["id"], [])
        v, chosen = grammar_read(texts, tuple(p4[2]), tuple(p4[3]), r["raw"]["radius"])
        h = hit(rounded(v, [c[1] for c in chosen]), r["intervals"])
        hits.append(h)
        answered.append(v is not None)
        by_kind.setdefault(r["kind"], []).append(h)
    base = np.mean([r["hit_rounded"] for r in rows])
    print(f"{len(rows)} photos: as stored {base:.1%}  ->  scale grammar {np.mean(hits):.1%}   (answered {np.mean(answered):.0%})")
    for k, v in sorted(by_kind.items(), key=lambda kv: -len(kv[1])):
        stored = np.mean([r["hit_rounded"] for r in rows if r["kind"] == k])
        print(f"  {k:<18} {stored:.1%} -> {np.mean(v):.1%}")
    name = "scale_grammar" + ("_with_second_pass" if extra else "") + ".json"
    (run / name).write_text(json.dumps({"photos": len(rows), "stored": round(float(base), 3), "grammar": round(float(np.mean(hits)), 3),
                                        "by_kind": {k: round(float(np.mean(v)), 3) for k, v in by_kind.items()}}, indent=2) + "\n")


if __name__ == "__main__":
    main()
