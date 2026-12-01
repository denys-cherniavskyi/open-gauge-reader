"""Rules that use the question asked about a dial (MeasureBench asks one with every photo) on top of a reader's
answer. Picture-only reading stays as it was; these run only when a question is given (eval_measurebench.py
--question-hints).

- M1, tachometer: when the question names a tachometer or rpm, the printed multiplier is set by the highest read scale
  number before it: up to 20 -> x1000, up to 200 -> x100, up to 2000 -> x10, else x1 (a tachometer's full scale is
  thousands of rpm; the text recognition often misses or misreads "x1000 r/min").
- M2, a negative power: a multiplier text with a minus, an apostrophe or a superscript minus after "10" ("x10^-1 MPa")
  is x0.1, not x10.
- M3, a unit note: a multiplier text with "=" ("bar=kPa x100") converts units, it is not the scale's multiplier: x1.
- T, fuel gauges: when the question names fuel, only the 0 and 1 marks (or E and F) count; the value is the tip's
  share of the short arc from 0 to 1 around the pivot, clipped to [0, 1] (the text recognition reads "1/2" as 1, 2, 12
  or 22, and the pivot often sits above the arc).
- R1, fuel gauges T cannot read (no 0 or no 1 mark): the printed marks by word (0/E, 1/F, 1/2, 1/4, 3/4), a missing end
  from the points head (the rule of evaluation/fuel_read.py), unless the scale is printed in percent.

On MeasureBench's 546 single-needle photos (saved answers of v1.5): 253 -> 267 right; M1-M3 fixed only photos that had
been looked at while finding the causes, and changed none of the others (58 tachometers, 43 printed multipliers);
T fixed 3 of the others and 3 looked at; R1 then 1 of the others and 2 looked at. The synthetic test set (330) does
not change.
"""

from __future__ import annotations

import itertools
import math
import re

# the multiplier spellings the reader takes (Latin and Cyrillic x, *)
from mult_rule import MULT2 as MULT

NEG = re.compile("[xX×\u0445\u0425*]10[-'’′⁻^]")  # x, X, ×, Cyrillic small and capital ha, *; then 10 and a minus
TACH = re.compile(r"tachometer|rpm|r/min|1/min", re.IGNORECASE)
FUEL = re.compile(r"fuel", re.IGNORECASE)
MARKS = {"0": 0.0, "e": 0.0, "r": 0.0, "1": 1.0, "f": 1.0, "1/2": 0.5, "½": 0.5, "1/4": 0.25, "¼": 0.25, "3/4": 0.75, "¾": 0.75}


def _ang(c, p):
    return math.degrees(math.atan2(p[1] - c[1], p[0] - c[0]))


def _wrap(d):
    return (d + 180) % 360 - 180


def fuel_by_marks(r):
    """R1: a fuel gauge by its printed marks (0/E/R, 1/F, 1/2, 1/4, 3/4 by exact word; a missing end from the points
    head), interpolated along the arc from 0 to 1 (the long way round when 1/2 says so), clamped to 0-1; or None.
    The rule of evaluation/fuel_read.py (v1.2), moved here unchanged."""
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
    a0 = _ang(c, marks[0.0])
    d = _wrap(_ang(c, marks[1.0]) - a0)
    if 0.5 in marks:  # the half mark says which way the arc runs
        h = _wrap(_ang(c, marks[0.5]) - a0)
        if not (0 < h < d or d < h < 0):
            d = d - 360 * (1 if d > 0 else -1)
    if abs(d) < 1:
        return None
    pts = sorted((_wrap(_ang(c, p) - a0) * (1 if d > 0 else -1) % 360 if v > 0 else 0.0, v) for v, p in marks.items())
    pts = [(a if v < 1 else abs(d), v) for a, v in pts]
    t = _wrap(_ang(c, s["tip"]) - a0) * (1 if d > 0 else -1) % 360
    if t > abs(d) + (360 - abs(d)) / 2:  # past 0 on the short side: below the 0 mark
        t -= 360
    pts = sorted(pts)
    if t <= pts[0][0]:
        return 0.0
    for (ta, va), (tb, vb) in itertools.pairwise(pts):
        if t <= tb:
            return round(va + (vb - va) * (t - ta) / max(tb - ta, 1e-6), 4)
    return 1.0



def _texts(r: dict) -> list[dict]:
    return [t for t in (r.get("raw") or {}).get("ocr") or [] if isinstance(t, dict)]


def _angle(p, c) -> float:
    """Degrees clockwise from up, in image coordinates."""
    return math.degrees(math.atan2(p[0] - c[0], -(p[1] - c[1]))) % 360


def _signed(a: float, b: float) -> float:
    return (b - a + 540) % 360 - 180


def m1(r: dict, question: str, mult: float) -> float:
    if not TACH.search(question or "") or not r.get("numbers_read"):
        return mult
    top = max(r["numbers_read"]) / mult
    return 1000.0 if top <= 20 else 100.0 if top <= 200 else 10.0 if top <= 2000 else 1.0


def m2(r: dict, question: str, mult: float) -> float:
    return 0.1 if any(NEG.search(t["text"].replace(" ", "")) for t in _texts(r)) else mult


def m3(r: dict, question: str, mult: float) -> float:
    found = [t["text"] for t in _texts(r) if MULT.search(t["text"].replace(" ", ""))]
    return 1.0 if mult != 1.0 and found and all("=" in t for t in found) else mult


def fuel(r: dict, question: str) -> float | None:
    """T: the fuel level 0..1, or None where the rule does not apply (no fuel in the question, or no 0 and 1 marks)."""
    if not FUEL.search(question or ""):
        return None
    s = r.get("steps") or {}
    if not s.get("center") or not s.get("tip"):
        return None
    marks = {}
    for v, x, y, *_ in s.get("numbers") or []:
        if v in (0.0, 1.0) and v not in marks:
            marks[v] = (x, y)
    if len(marks) < 2:
        for t in _texts(r):
            x, y, w, h = t["box"]
            k = {"E": 0.0, "F": 1.0}.get(t["text"].strip().upper())
            if k is not None and k not in marks:
                marks[k] = (x + w / 2, y + h / 2)
    if len(marks) < 2:
        return None
    c = s["center"]
    a0, a1, at = _angle(marks[0.0], c), _angle(marks[1.0], c), _angle(s["tip"], c)
    d = _signed(a0, a1)
    if abs(d) < 1:
        return None
    return min(1.0, max(0.0, _signed(a0, at) / d))


def fuel_fallback(r: dict, question: str) -> float | None:
    """R1: where T does not apply to a fuel question, the gauge by its printed marks, unless the scale is in percent."""
    if not FUEL.search(question or "") or fuel(r, question) is not None:
        return None
    texts = [t["text"] for t in (r.get("raw") or {}).get("ocr") or []]
    if any("%" in t for t in texts) and len(r.get("numbers_read") or []) >= 2:
        return None
    return fuel_by_marks(r)


RULES = ("M1", "M2", "M3", "T", "R1")


def with_question(r: dict, question: str, rules: tuple[str, ...] = RULES) -> dict:
    """The answer `r` (a reader result: value, numbers_read, raw.multiplier, raw.ocr, steps) with the rules applied;
    "question_rule" names what changed it (empty when nothing did)."""
    out = dict(r)
    out["question_rule"] = []
    f = fuel(r, question) if "T" in rules else None
    if f is not None:
        out.update(value=f, numbers_read=[0.0, 1.0], question_rule=["T"])
        return out
    f = fuel_fallback(r, question) if "R1" in rules else None
    if f is not None:
        out.update(value=f, numbers_read=[0.0, 1.0], question_rule=["R1"])
        return out
    mult = (r.get("raw") or {}).get("multiplier") or 1.0
    new = mult
    for name, rule in (("M2", m2), ("M3", m3), ("M1", m1)):
        if name not in rules:
            continue
        before, new = new, rule(r, question, new)
        if new != before:
            out["question_rule"].append(name)
    if r.get("value") is not None and new != mult:
        out["value"] = r["value"] / mult * new
        out["numbers_read"] = [n / mult * new for n in r.get("numbers_read") or []]
    else:
        out["question_rule"] = []
    return out
