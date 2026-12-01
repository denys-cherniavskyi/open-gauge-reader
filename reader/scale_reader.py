"""Scale stage: read every number printed on the dial, sort them,
tie each to its place on the scale, and read the needle against all of them.

  1. Text with positions comes from macOS's built-in text recognition
     (the `ocr` program built from ocr.swift, Vision framework), or RapidOCR. Only short numeric tokens inside the dial
     ring are kept; serial numbers, "bar" and the like drop out.
  2. Each number's place on the scale is its angle around the needle's pivot.
  3. The numbers are ordered by value and walked around the dial; the walking
     direction is the one in which the angles grow together with the values.
     Numbers that break that order (misreads) are dropped, keeping the
     longest consistent run.
  4. The needle's angle is interpolated between the two numbers it falls
     between (extrapolated past the ends from the nearest pair).

Nothing here assumes how many numbers there are, that they are evenly spaced,
or that the scale is symmetric.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path

from geometry import angle

# the text recognition helpers (ocr_rapid.py, ocr.swift and the `ocr` program built from it): in ocr/ next to
# this file in the public package, in tools/ in the original project
_HERE = Path(__file__).resolve().parent
OCR_DIR = _HERE / "ocr" if (_HERE / "ocr").is_dir() else _HERE.parent / "tools"
OCR = OCR_DIR / "ocr"
_NUMBER = re.compile(r"^[-+−–]?\d+(?:[.,]\d+)?$")


_RAPID = None


def run_ocr(paths: list[Path]) -> dict[str, list[dict]]:
    """Text with boxes for many images in one call of the OCR tool. GAUGE_OCR=rapid: RapidOCR
    (open, ocr_rapid.py in .venv-ocr; on 546 MeasureBench dials its numbers alone read
    191 right against 159 for macOS Vision, same pivot and tip), one process kept."""
    import os
    if os.environ.get("GAUGE_OCR") == "rapid":
        global _RAPID
        root = Path(__file__).resolve().parent.parent
        if _RAPID is None:
            _RAPID = subprocess.Popen(
                [os.environ.get("GAUGE_OCR_PYTHON", str(root / ".venv-ocr" / "bin" / "python")), str(OCR_DIR / "ocr_rapid.py"), "--serve"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
        found = {}
        for p in paths:
            _RAPID.stdin.write(f"{p}\n")
            _RAPID.stdin.flush()
            item = json.loads(_RAPID.stdout.readline())
            found[str(p)] = item["texts"]
        return found
    out = subprocess.run([str(OCR), *map(str, paths)], capture_output=True, text=True, check=True).stdout
    found = {}
    for line in out.splitlines():
        item = json.loads(line)
        found[item["image"]] = item["texts"]
    return found


def numbers(texts: list[dict], center, radius: float) -> list[tuple[float, float, float]]:
    """(value, x, y) for short numeric tokens inside the dial ring."""
    return [(v, x, y) for v, x, y, _ in numbers_with_confidence(texts, center, radius)]


def numbers_with_confidence(texts: list[dict], center, radius: float) -> list[tuple[float, float, float, float]]:
    """(value, x, y, recognizer confidence) for short numeric tokens inside the dial ring."""
    kept = []
    for t in texts:
        for token in t["text"].replace("−", "-").replace("–", "-").split():
            if not _NUMBER.match(token) or len(token.lstrip("-+")) > 4:
                continue
            x, y, w, h = t["box"]
            cx, cy = x + w / 2, y + h / 2
            # A token split from "-2 bar" keeps the box of the whole text; use it anyway.
            r = math.dist((cx, cy), center)
            if 0.25 * radius <= r <= 1.05 * radius:
                kept.append((float(token.replace(",", ".")), cx, cy, float(t.get("confidence", 0.0))))
    # The same value read twice: keep the first.
    seen, unique = set(), []
    for v, x, y, c in kept:
        if v not in seen:
            seen.add(v)
            unique.append((v, x, y, c))
    return unique


def _longest_increasing(positions: list[float]) -> list[int]:
    """Indices of the longest strictly increasing subsequence."""
    best: list[list[int]] = []
    for i, p in enumerate(positions):
        chain = [i]
        for prev in best:
            if positions[prev[-1]] < p and len(prev) + 1 > len(chain):
                chain = prev + [i]
        best.append(chain)
    return max(best, key=len) if best else []


def anchors(found: list[tuple[float, float, float]], center) -> list[tuple[float, float]]:
    """(position along the scale in degrees, value), ordered, misreads removed."""
    if len(found) < 2:
        return []
    found = sorted(found, key=lambda item: item[0])
    angles = [angle((x, y), center) for _, x, y in found]
    choice = []
    for direction in (-1.0, 1.0):
        pos = [(direction * (a - angles[0])) % 360 for a in angles]
        keep = _longest_increasing(pos)
        # Ties go to clockwise (direction -1 with these angles): nearly every
        # dial's values grow clockwise. A longest-span rule instead lost 6
        # points, because adjacent numbers tie as well and sit the short way.
        choice.append((len(keep), direction == -1.0, direction, keep, pos))
    _, _, direction, keep, pos = max(choice)
    return [(pos[i], found[i][0]) for i in keep], direction, angles[0]


def read(center, tip, found) -> float | None:
    result = anchors(found, center)
    if not result or len(result[0]) < 2:
        return None
    marks, direction, start = result
    t = (direction * (angle(tip, center) - start)) % 360
    last = marks[-1][0]
    if t > last + (360 - last) / 2:  # in the gap below the lowest number
        t -= 360
    for i in range(len(marks) - 1):
        if t <= marks[i + 1][0] or i == len(marks) - 2:
            (p0, v0), (p1, v1) = marks[i], marks[i + 1]
            return v0 + (t - p0) / (p1 - p0) * (v1 - v0)
    return None


# ---------------------------------------------------------------- rules v2
# Chosen on real photos (MeasureBench) after reading the stored text
# recognition of ammeters: on panel meters the numbers
# sit above the arc, at 1.1-1.4 x the scale radius; labels such as
# "BP - 670", "CLASS 2.5", "SD- 50" put foreign numbers inside the ring.

import itertools as _itertools  # noqa: E402

import numpy as _np  # noqa: E402


def numbers_v2(texts, center, radius, inner=0.25, outer=1.6, whole_number_texts=True, one_arc=True):
    """(value, x, y, confidence) like numbers_with_confidence, with three rules:
    a wider ring; only texts made of numbers alone (no letters around them);
    only the numbers that share one distance from the pivot (+-15%)."""
    kept, seen = [], set()
    for t in texts:
        tokens = t["text"].replace("−", "-").replace("–", "-").split()
        nums = [k for k in tokens if _NUMBER.match(k) and len(k.lstrip("-+")) <= 4]
        if not nums or (whole_number_texts and len(nums) != len(tokens)):
            continue
        x, y, w, h = t["box"]
        cx, cy = x + w / 2, y + h / 2
        d = math.dist((cx, cy), center) / max(radius, 1.0)
        if inner <= d <= outer:
            for k in nums:
                v = float(k.replace(",", "."))
                if v not in seen:
                    seen.add(v)
                    kept.append((v, cx, cy, float(t.get("confidence", 0.0)), d))
    if one_arc and len(kept) >= 3:
        best = None
        for ref in (d for *_, d in kept):
            keep = [k for k in kept if abs(k[4] - ref) <= 0.15 * ref]
            if best is None or len(keep) > len(best):
                best = keep
        kept = best
    return [(v, x, y, c) for v, x, y, c, _ in kept]


def _needle_position(marks, direction, start, center, tip):
    t = (direction * (angle(tip, center) - start)) % 360
    last = marks[-1][0]
    if t > last + (360 - last) / 2:
        t -= 360
    return t


def _piecewise(marks, t):
    for i in range(len(marks) - 1):
        if t <= marks[i + 1][0] or i == len(marks) - 2:
            (p0, v0), (p1, v1) = marks[i], marks[i + 1]
            return v0 + (t - p0) / (p1 - p0) * (v1 - v0)
    return None


def _line(marks, t, need_share):
    """value = a * position + b over the marks, outliers dropped (3% of the
    read span); None if fewer than 3 marks or too few on the line."""
    if len(marks) < 3:
        return None
    pos = _np.array([p for p, _ in marks])
    val = _np.array([v for _, v in marks])
    tol = 0.03 * (val.max() - val.min()) or 1e-6
    best = None
    for i, j in _itertools.combinations(range(len(marks)), 2):
        if pos[j] == pos[i]:
            continue
        a = (val[j] - val[i]) / (pos[j] - pos[i])
        inl = _np.abs(a * pos + (val[i] - a * pos[i]) - val) <= tol
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < 3 or best.mean() < need_share:
        return None
    a, b = _np.polyfit(pos[best], val[best], 1)
    return float(a * t + b)


def read_v2(center, tip, found, fit="auto"):
    """Like read(); fit "auto": one straight line through the numbers when at
    least 75% of them lie on it (a linear scale with a misread number dropped),
    otherwise interpolate between the two numbers around the needle."""
    result = anchors(found, center)
    if not result or len(result[0]) < 2:
        return None
    marks, direction, start = result
    t = _needle_position(marks, direction, start, center, tip)
    if fit in ("auto", "line"):
        v = _line(marks, t, need_share=0.75 if fit == "auto" else 0.0)
        if v is not None:
            return v
    return _piecewise(marks, t)


# ---------------------------------------------------------------- one row of scale numbers
# (moved here from scale_grammar.py and build_reader_windows.py, unchanged)

import itertools  # noqa: E402

NICE = (1.0, 2.0, 2.5, 5.0)
TOL = 6.0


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


def scale_row(cands):
    """The longest row of candidates on one straight angle -> value line, or []."""
    best = []
    for direction in (-1.0, 1.0):
        for i, j in itertools.permutations(range(len(cands)), 2):
            ci, cj = cands[i], cands[j]
            pos = lambda c: (direction * (c["angle"] - ci["angle"])) % 360.0  # noqa: E731
            pj = pos(cj)
            if pj < 3 or pj > 345 or cj["value"] <= ci["value"]:
                continue
            a = (cj["value"] - ci["value"]) / pj
            row = []
            for c in cands:
                p = pos(c)
                if p > 345:
                    p -= 360.0
                if abs((c["value"] - ci["value"]) / a - p) <= TOL:
                    row.append(c)
            vals = [c["value"] for c in row]
            if len(set(vals)) >= 3 and is_round_step(vals) and len(row) > len(best):
                best = row
    return best


# ---------------------------------------------------------------- a needle beyond the read numbers (v1.5)
# (finding v1.5-8; designed on 277 photos with full labels, scripts/scale_fix.py; checked on RPM-10K 162 -> 165 of 600
# and once on MeasureBench 250 -> 253 of 546). Applied to the reader's final answer only; everywhere else the value
# stands as read.


def _read_at(marks, t):
    """read_v2's rule (fit "auto") at scale position t (degrees from the lowest number)."""
    v = _line(marks, t, need_share=0.75)
    return v if v is not None else _piecewise(marks, t)


def beyond_numbers(center, tip, numbers, min_end=None):
    """The scale value (before the printed multiplier) of a needle beyond the read numbers, or None where nothing
    changes. numbers: (value, x, y) in the cut-out; min_end: the points head's low scale end in the cut-out.
    1) The side of the gap between the scale's ends: a needle past the highest number goes to the low side when it
       is past the middle of the gap, the gap's low edge being where read_v2's rule puts 0 below the lowest number
       (when that number is above 0), not the lowest number itself.
    2) The zero at the scale's low end: when the needle is below the lowest number v0 > 0, v0 is one or two scale
       steps, and the low scale end lies in the gap at least 2 degrees below the lowest number and no further than
       1.5 x the straight-line distance to 0, 0 is put at the scale end and the needle is read on the straight line
       from there to v0 (not when the needle is more than 3 degrees below the scale end)."""
    res = anchors([tuple(n) for n in numbers], center)
    if not res or len(res[0]) < 2:
        return None
    marks, direction, start = res
    last, v0 = marks[-1][0], marks[0][1]
    t0 = (direction * (angle(tip, center) - start)) % 360
    built = t0 - 360 if t0 > last + (360 - last) / 2 else t0  # read_v2's own gap rule
    z = None
    if v0 > 0:
        a, b = _read_at(marks, 0.0), _read_at(marks, -10.0)
        z = None if a == b else -a * 10.0 / (a - b)
    t = built
    if t0 > last and z is not None and last < 360 + z < 360:
        t = t0 - 360 if t0 > (last + 360 + z) / 2 else t0
    if min_end is not None and z is not None and t < 0:
        vals = sorted({v for _, v in marks})
        step = min(q - p for p, q in itertools.pairwise(vals))
        zm0 = (direction * (angle(min_end, center) - start)) % 360
        if v0 <= 2 * step * 1.000001 and zm0 > last:
            zm = zm0 - 360
            if 2 <= -zm <= 1.5 * -z and t >= zm - 3:
                return v0 * (t - zm) / (-zm)
    return None if t == built else _read_at(marks, t)


def apply_beyond_numbers(answer: dict) -> dict:
    """The reader's answer with beyond_numbers applied: the value replaced (times the printed multiplier, rounded as
    the reader rounds) where it applies, the value before kept in raw["beyond_numbers"]; else the answer as it is."""
    st, raw = answer.get("steps") or {}, answer.get("raw") or {}
    if answer.get("value") is None or not st.get("numbers") or st.get("center") is None or st.get("tip") is None:
        return answer
    p4 = raw.get("p4")
    v = beyond_numbers(st["center"], st["tip"], st["numbers"], p4[1] if p4 and len(p4) > 1 else None)
    if v is None:
        return answer
    out = dict(answer)
    out["value"] = round(v * (raw.get("multiplier") or 1.0), 3)
    out["raw"] = {**raw, "beyond_numbers": {"value_before": answer["value"]}}
    return out


# ---------------------------------------------------------------- no negative answer on a scale without minus (v1.6, R2)
# (notes/v1.6/TODO.md, rule R2, written before counting; on v1.5's saved answers: MeasureBench +3 on photos looked at
# while finding the causes, none of the other 448 changed to wrong; synthetic test 185 -> 186; RPM-10K 157 -> 158 within 2%).


def past_the_last_number(answer: dict) -> dict:
    """An answer below 0 by more than 5% of the read number span, while every read number is >= 0, is read past the
    highest number instead (the same line through the numbers, not across the scale's gap: a needle beyond the last
    read number, as on a 0-300 dial read only to 140); the value before is kept in raw["past_the_last_number"]."""
    st, raw = answer.get("steps") or {}, answer.get("raw") or {}
    nums = [tuple(n[:3]) for n in st.get("numbers") or []]
    if answer.get("value") is None or len(nums) < 2 or st.get("center") is None or st.get("tip") is None:
        return answer
    mult = raw.get("multiplier") or 1.0
    vals = [v for v, *_ in nums]
    span = max(vals) - min(vals)
    if min(vals) < 0 or span <= 0 or answer["value"] / mult >= -0.05 * span:
        return answer
    res = anchors(nums, st["center"])
    if not res or len(res[0]) < 2:
        return answer
    marks, direction, start = res
    v = _read_at(marks, (direction * (angle(st["tip"], st["center"]) - start)) % 360)
    if v is None:
        return answer
    out = dict(answer)
    out["value"] = round(v * mult, 3)
    out["raw"] = {**raw, "past_the_last_number": {"value_before": answer["value"]}}
    return out
