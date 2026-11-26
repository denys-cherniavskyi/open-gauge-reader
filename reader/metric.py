"""Scoring for gauge reading.

A prediction is the first number in the model's answer. Its error is measured
as a share of the gauge's full range, so a 0.1 miss on a 0..1 gauge counts the
same as a 10 miss on a 0..100 gauge.
"""

from __future__ import annotations

import re
import statistics

import numpy as np

_NUMBER = re.compile(r"[-+]?\d+(?:[.,]\d+)?")

# A reading within 2% of the range is "read correctly"; 5% is "roughly right".
THRESHOLDS = (0.02, 0.05)


def parse_number(text: str) -> float | None:
    match = _NUMBER.search(text.replace("−", "-"))
    return float(match.group(0).replace(",", ".")) if match else None


def relative_error(pred: float, true: float, low: float, high: float) -> float:
    return abs(pred - true) / (high - low)


def summarize(rows: list[dict]) -> dict:
    """rows: dicts with ``error`` (float, or None when no number was found)."""
    errors = [r["error"] for r in rows if r["error"] is not None]
    summary = {
        "n": len(rows),
        "answered_with_a_number": len(errors),
        "median_error": round(statistics.median(errors), 4) if errors else None,
    }
    for threshold in THRESHOLDS:
        hits = sum(1 for e in errors if e <= threshold)
        summary[f"within_{int(threshold * 100)}pct"] = round(hits / len(rows), 4)
    return summary


def rounded(value, nums):
    vals = sorted(set(nums))
    gaps = [b - a for a, b in zip(vals, vals[1:]) if b > a]
    if value is None or not gaps:
        return value
    q = float(np.median(gaps)) / 10
    return round(round(value / q) * q, 6)


def hit(value, intervals):
    return value is not None and any(lo <= value <= hi for lo, hi in intervals)
