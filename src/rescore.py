"""Re-score a finished real-photo run with other scale rules and router signals,
without running any model: everything needed is stored per photo in the run's
answers.jsonl ("raw": both heads' points, all OCR text, fallback reads, the
rotation self-check).

Ideas tried here (borrowed from related work, see docs/story.md, section 2):
  ring    how far out from the pivot printed numbers are looked for:
          1.05 x scale radius (as the reader does) or wider - on panel meters
          the numbers sit above the arc, outside the tick ring
  fit     piecewise: interpolate between the two numbers around the needle
          (as the reader does); line: one straight line "number <- angle"
          fitted with outliers dropped (GAUREAD, ETH use RANSAC); auto: the
          line when most numbers agree with it, else piecewise
  router  5-fold cross-validated logistic regression on this run's own photos,
          with the old self-checks, then with the rotation self-check added
          (uhyon's three-read agreement)

Right = MeasureBench's rule (value inside the labelled interval), the number
rounded to a tenth of the step between printed numbers, as in
eval_measurebench.py.

usage: rescore.py runs/<real-photo run with raw data>
"""

from __future__ import annotations

import itertools
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from geometry import angle, read_value
from keypoints import mirror
from router import FEATURES, auc, fit

SHARES = (1.0, 0.5, 0.3, 0.2, 0.1, 0.05)


def curve(score, ok, _unused=None):
    """Right share among the photos with the highest scores, for small shares too
    (on real photos only a few percent are right, so the top matters)."""
    order = np.argsort(-score)
    return [{"answered_alone": c, "within_2pct": round(float(ok[order[: max(1, int(round(c * len(score))))]].mean()), 3)} for c in SHARES]

from scale_reader import anchors

_NUMBER = re.compile(r"^[-+]?\d+(?:[.,]\d+)?$")


def numbers(texts, center, radius, inner=0.25, outer=1.05):
    """Same rule as scale_reader.numbers_with_confidence, with the ring as a parameter."""
    kept, seen = [], set()
    for t in texts:
        for token in t["text"].replace("−", "-").replace("–", "-").split():
            if not _NUMBER.match(token) or len(token.lstrip("-+")) > 4:
                continue
            x, y, w, h = t["box"]
            cx, cy = x + w / 2, y + h / 2
            r = math.dist((cx, cy), center)
            v = float(token.replace(",", "."))
            if inner * radius <= r <= outer * radius and v not in seen:
                seen.add(v)
                kept.append((v, cx, cy))
    return kept


def needle_position(marks, direction, start, center, tip):
    t = (direction * (angle(tip, center) - start)) % 360
    last = marks[-1][0]
    if t > last + (360 - last) / 2:
        t -= 360
    return t


def piecewise(marks, t):
    for i in range(len(marks) - 1):
        if t <= marks[i + 1][0] or i == len(marks) - 2:
            (p0, v0), (p1, v1) = marks[i], marks[i + 1]
            return v0 + (t - p0) / (p1 - p0) * (v1 - v0)
    return None


def line(marks, t, need_share=0.0):
    """value = a * position + b over the marks, outliers dropped. Returns
    (value, share of marks on the line) or (None, 0)."""
    if len(marks) < 3:
        return None, 0.0
    pos = np.array([p for p, _ in marks])
    val = np.array([v for _, v in marks])
    span = val.max() - val.min()
    tol = 0.03 * span if span else 1e-6
    best = None
    for i, j in itertools.combinations(range(len(marks)), 2):
        if pos[j] == pos[i]:
            continue
        a = (val[j] - val[i]) / (pos[j] - pos[i])
        b = val[i] - a * pos[i]
        inl = np.abs(a * pos + b - val) <= tol
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < 3:
        return None, 0.0
    a, b = np.polyfit(pos[best], val[best], 1)
    share = float(best.mean())
    if share < need_share:
        return None, share
    return float(a * t + b), share


def value_for(row, ring, rule):
    raw = row["raw"]
    p4 = np.array(raw["p4"])
    min_end, center, tip = tuple(p4[1]), tuple(p4[2]), tuple(p4[3])
    found = numbers(raw["ocr"], center, raw["radius"], outer=ring)
    result = anchors(found, center) if len(found) >= 2 else None
    if result and len(result[0]) >= 2:
        marks, direction, start = result
        t = needle_position(marks, direction, start, center, tip)
        if rule == "piecewise":
            return piecewise(marks, t), [v for v, *_ in found]
        v, share = line(marks, t, need_share=0.75 if rule == "auto" else 0.0)
        return (v if v is not None else piecewise(marks, t)), [v for v, *_ in found]
    if raw.get("fallback_low_high"):
        low, high = raw["fallback_low_high"]
        if low is not None and high is not None:
            return read_value(center, tip, min_end, mirror(center, min_end), low, high), [v for v, *_ in found]
    return None, [v for v, *_ in found]


def rounded(value, nums):
    vals = sorted(set(nums))
    gaps = [b - a for a, b in zip(vals, vals[1:]) if b > a]
    if value is None or not gaps:
        return value
    q = float(np.median(gaps)) / 10
    return round(round(value / q) * q, 6)


def hit(value, intervals):
    return value is not None and any(lo <= value <= hi for lo, hi in intervals)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="re-score a finished real-photo run with other scale rules and router signals")
    ap.add_argument("run", help="a folder with answers.jsonl (eval_measurebench.py output)")
    run = Path(ap.parse_args().run)
    rows = [json.loads(l) for l in (run / "answers.jsonl").read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r.get("raw")]
    out = {"run": str(run), "photos": len(rows), "scale_rules": {}, "router": {}}

    print(f"{len(rows)} photos with raw data")
    same = [
        (v is None and r["value"] is None) or (v is not None and r["value"] is not None and abs(v - r["value"]) <= 0.005 * max(1.0, abs(r["value"])))  # points are stored rounded
        for r in rows for v in [value_for(r, 1.05, "piecewise")[0]]
    ]
    out["reproduces_stored_values"] = round(float(np.mean(same)), 3)
    print(f"ring 1.05 / piecewise reproduces the stored value on {np.mean(same):.1%} of photos (must be ~100%)\n")
    print("ring  rule       right   (as stored in the run: %.3f)" % np.mean([r["hit_rounded"] for r in rows]))
    for ring in (1.05, 1.25, 1.4, 1.6):
        for rule in ("piecewise", "line", "auto"):
            hits = []
            for r in rows:
                v, nums = value_for(r, ring, rule)
                hits.append(hit(rounded(v, nums), r["intervals"]))
            share = float(np.mean(hits))
            out["scale_rules"][f"ring {ring} / {rule}"] = round(share, 3)
            print(f"{ring:<5} {rule:<10} {share:.3f}")

    # Router on this run's photos, cross-validated, label = right as stored.
    y = np.array([float(r["hit_rounded"]) for r in rows])
    radius_med = float(np.median([r["signals"]["radius_share"] for r in rows]))

    def base(r):
        s = dict(r["signals"])
        s["radius_off"] = abs(s["radius_share"] - radius_med) / radius_med
        s["fallback"] = float(s.get("fallback", False))
        return [float(s.get(k, 0.0)) for k in FEATURES]

    def rot(r):
        q = r["raw"].get("rotation") or {}
        spread = q.get("rot_spread")
        return [1.0 if spread is None else min(float(spread), 5.0), float(q.get("rot_tip", 1.0)), float(q.get("rot_center", 1.0))]

    stored = np.array([r["confidence"] for r in rows])
    out["router"]["stored_confidence_auc"] = round(auc(stored, y), 3)
    out["router"]["stored_curve"] = curve(stored, y, y)
    rng = np.random.default_rng(0)
    folds = rng.permutation(len(rows)) % 5
    for name, feats in (("old self-checks", lambda r: base(r)), ("old + rotation", lambda r: base(r) + rot(r)), ("rotation only", rot)):
        x = np.array([feats(r) for r in rows])
        score = np.zeros(len(rows))
        if y.sum() < 5:
            out["router"][name] = "too few right answers to train"
            continue
        for k in range(5):
            tr, te = folds != k, folds == k
            predict, _ = fit(x[tr], y[tr])
            score[te] = predict(x[te])
        out["router"][name] = {"auc": round(auc(score, y), 3), "curve": curve(score, y, y)}
    print("\nrouter (right/wrong separation, 0.5 = chance):")
    print("  stored confidence (router trained on the drawn gauge):", out["router"]["stored_confidence_auc"])
    for name in ("old self-checks", "old + rotation", "rotation only"):
        v = out["router"][name]
        print(f"  {name:<16}", v if isinstance(v, str) else v["auc"], "" if isinstance(v, str) else
              " | right when answering alone on " + ", ".join(f"{c['answered_alone']:.0%}: {c['within_2pct']:.2f}" for c in v["curve"]))
    (run / "rescore.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
