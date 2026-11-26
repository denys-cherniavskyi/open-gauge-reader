"""A wider rule for the printed scale multiplier ("x1000" on tachometers).

On MeasureBench (config WR) 16 tachometers are answered exactly 1000 times
too small: the text recognition sees the multiplier, but as "Х1000г/min"
(Cyrillic Х), "к1000гpm", "*1000", "a1000", or "1/min" with "1000" apart, and
number_marks.MULT only takes a Latin x or ×. Rule v2, offline on saved runs:
  1. [x X × х Х к К *] then 10, 100 or 1000 (or the number then x/×), anywhere;
  2. else, when the scale numbers stop at 12 or below and a text says rpm
     (rpm, r/min, 1/min, U/min, об/мин and misreads гpm, грм) - x1000;
     a lone "1000" or "000" next to any "min" text counts the same.
Bare "/min" alone is not enough (flow meters read l/min on 0-10 scales).

usage: mult_rule.py --mb runs/<run> --rpm runs/<run> --drawn runs/<run>
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from rescore import hit, rounded

MULT2 = re.compile(r"(?:[xX×хХкК*](10{1,3})(?!\d))|(?:(10{1,3})[xX×хХ])")
RPM = re.compile(r"(rpm|r/min|1/min|u/min|об/мин|гpm|грм|г/min)", re.I)


def texts_of(r):
    out = []
    for t in (r.get("raw") or {}).get("ocr") or []:
        out.append(t.get("text", "") if isinstance(t, dict) else (t[0] if isinstance(t, (list, tuple)) else str(t)))
    return out


MULT1 = re.compile(r"(?:[x×X](10{1,3})(?!\d))|(?:(10{1,3})[x×])")  # number_marks.MULT, unchanged


def multiplier2(texts, top):
    for t in texts:  # the old rule first, as before
        m = MULT1.search(t.replace(" ", ""))
        if m:
            return float(m.group(1) or m.group(2))
    small = top is not None and top <= 20  # new spellings only for small scale numbers ("* 100" also labels 0-300 meters)
    for t in texts:
        m = MULT2.search(t.replace(" ", ""))
        if m and small:
            return float(m.group(1) or m.group(2))
    if top is not None and top <= 12:
        joined = " ".join(texts)
        if RPM.search(joined.replace(" ", "")):
            return 1000.0
        if "min" in joined.lower() and any(t.strip() in ("1000", "000") for t in texts):
            return 1000.0
    return 1.0


def main() -> None:
    ap = argparse.ArgumentParser()
    for k in ("mb", "rpm", "drawn"):
        ap.add_argument("--" + k)
    args = ap.parse_args()
    for kind in ("mb", "rpm", "drawn"):
        run = getattr(args, kind)
        if not run:
            continue
        rows = [json.loads(l) for l in (Path(run) / "answers.jsonl").read_text().splitlines() if l.strip()]
        old_hits, new_hits, changed = [], [], []
        for r in rows:
            raw = r.get("raw") or {}
            m1 = raw.get("multiplier") or 1.0
            nums = [v for v, *_ in (r.get("steps") or {}).get("numbers", [])]
            m2 = multiplier2(texts_of(r), max(nums) if nums else None)
            v1 = r.get("value")
            v2 = None if v1 is None else v1 / m1 * m2
            if m2 != m1:
                changed.append((r["id"], m1, m2))
            for v, m, out in ((v1, m1, old_hits), (v2, m2, new_hits)):
                if kind == "mb":
                    out.append(hit(rounded(v, [a * m for a in nums]) if v is not None else None, r["intervals"]))
                elif kind == "rpm":
                    out.append(v is not None and abs(v - r["reading"]) / r["range"] <= 0.05)
                else:
                    out.append(v is not None and abs(v - r["truth"]) / (r["high"] - r["low"]) <= 0.02)
        fixed = sum(b and not a for a, b in zip(old_hits, new_hits))
        broke = sum(a and not b for a, b in zip(old_hits, new_hits))
        print(f"{kind}: {np.mean(old_hits):.1%} -> {np.mean(new_hits):.1%}  multiplier changed on {len(changed)}, fixed {fixed}, broke {broke}")
        print("   ", changed[:12])


if __name__ == "__main__":
    main()
