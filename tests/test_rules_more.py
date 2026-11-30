"""The smaller rules the reader and its scorers lean on, case by case: COCO masks (reader/geometry.py), errors and
summaries (reader/metric.py), fuel gauges by their marks (evaluation/fuel_read.py), rounding to the scale step and the
clock rows (evaluation/eval_units.py), printed multipliers (reader/mult_rule.py), units (reader/unit_rule.py), a pivot
from the printed numbers (reader/geometry_from_numbers.py) and the router's measures (reader/router.py)."""

from __future__ import annotations

import json
import math
import sys

import numpy as np
import pytest
from conftest import at, text


def rle(mask: np.ndarray) -> str:
    """COCO's compressed RLE of a mask (column by column, runs from 0), as pycocotools writes it: a reference to check
    the reader's decoder against."""
    flat = mask.T.reshape(-1)
    counts, value, run = [], False, 0
    for v in flat:
        if bool(v) != value:
            counts.append(run)
            value, run = bool(v), 0
        run += 1
    counts.append(run)
    out = []
    for i, x in enumerate(counts):
        if i > 2:
            x -= counts[i - 2]
        more = True
        while more:
            c = x & 0x1F
            x >>= 5
            more = (x != -1) if (c & 0x10) else (x != 0)
            out.append(chr((c | 0x20 if more else c) + 48))
    return "".join(out)


@pytest.mark.parametrize("seed", range(4))
def test_coco_masks_decode_as_they_were_encoded(seed):
    from geometry import decode_rle
    rng = np.random.default_rng(seed)
    mask = np.zeros((37, 53), bool)
    for _ in range(4):
        y, x = rng.integers(0, 30), rng.integers(0, 45)
        mask[y:y + rng.integers(1, 8), x:x + rng.integers(1, 40)] = True
    assert (decode_rle(rle(mask), 37, 53) == mask).all()


def test_numbers_errors_and_the_summary():
    from metric import parse_number, relative_error, summarize
    assert parse_number("reads −1,5 bar") == -1.5 and parse_number("none") is None
    assert relative_error(3.0, 2.0, 0.0, 10.0) == pytest.approx(0.1)
    s = summarize([{"error": 0.01}, {"error": 0.04}, {"error": None}, {"error": 0.3}])
    assert s == {"n": 4, "answered_with_a_number": 3, "median_error": 0.04, "within_2pct": 0.25, "within_5pct": 0.5}
    assert summarize([{"error": None}])["median_error"] is None


def fuel(tip_value, marks=("E", "1/2", "F"), clockwise=True, p4=None, min_end=None):
    """A fuel gauge as the reader saves it: pivot, tip and the texts read, on a 90-degree arc from E to F."""
    kw = {"low": 0.0, "high": 1.0, "start": 135.0, "sweep": 90.0, "radius": 150.0, "clockwise": clockwise}
    where = {"E": 0.0, "R": 0.0, "0": 0.0, "1/4": 0.25, "1/2": 0.5, "½": 0.5, "3/4": 0.75, "F": 1.0, "1": 1.0, "20": 0.3}
    texts = [text(m, *at(where[m], **kw)) for m in marks]
    return {"steps": {"center": [256, 256], "tip": list(at(tip_value, **kw)), "min_end": min_end},
            "raw": {"ocr": texts, "p4": p4}}


@pytest.mark.parametrize("value", [0.0, 0.2, 0.5, 0.77, 1.0])
def test_a_fuel_gauge_read_between_its_marks(value):
    from fuel_read import fuel_value
    assert fuel_value(fuel(value)) == pytest.approx(value, abs=1e-3)
    assert fuel_value(fuel(value, marks=("0", "1/4", "3/4", "1"))) == pytest.approx(value, abs=1e-3)


def test_fuel_gauge_ends_the_way_round_and_missing_marks():
    from conftest import at as point
    from fuel_read import fuel_value
    kw = {"low": 0.0, "high": 1.0, "start": 135.0, "sweep": 90.0, "radius": 150.0}
    assert fuel_value(fuel(0.6, clockwise=False)) == pytest.approx(0.6, abs=1e-3)  # a scale running counter-clockwise
    assert fuel_value(fuel(-0.3)) == 0.0 and fuel_value(fuel(1.3)) == 1.0  # past the ends: clamped
    # no F read: the points head's scale end stands in; no E read: its lowest end
    assert fuel_value(fuel(0.4, marks=("E",), p4=[list(point(1.0, **kw))])) == pytest.approx(0.4, abs=1e-3)
    assert fuel_value(fuel(0.4, marks=("F",), min_end=list(point(0.0, **kw)))) == pytest.approx(0.4, abs=1e-3)
    assert fuel_value(fuel(0.4, marks=("F", "20"))) is None  # no low end at all ("20" is not a mark)
    same = fuel(0.4, marks=("E",), p4=[list(point(0.0, **kw))])  # both ends at one place
    assert fuel_value(same) is None


def test_rounding_to_a_tenth_of_the_printed_step_and_no_clock_folder():
    from eval_units import clock_rows, rounded_to_step
    assert rounded_to_step(3.44, [0, 2, 4, 6]) == pytest.approx(3.4)
    assert rounded_to_step(3.44, [0, 1, 3, 4]) == pytest.approx(3.4)  # the median step of 1, 2, 1 is 1
    assert rounded_to_step(3.47, [0, 1, 2, 3.5, 5]) == pytest.approx(3.5)  # four gaps: the middle two, 1 and 1.5, give 1.25
    assert rounded_to_step(7.0, [5]) == 7.0
    assert clock_rows(None) == []


def test_printed_multipliers_and_the_rescoring_script(tmp_path, capsys, monkeypatch):
    import mult_rule
    from mult_rule import multiplier2, texts_of
    assert multiplier2(["*100"], 10) == 100.0 and multiplier2(["*100"], 300) == 1.0  # new spellings only on small scales
    assert multiplier2(["1/min", "x"], 10) == 1000.0 and multiplier2(["U/MIN 1000"], 12) == 1000.0
    assert multiplier2(["min", "1000"], 8) == 1000.0 and multiplier2([], None) == 1.0
    assert texts_of({"raw": {"ocr": [{"text": "a"}, ["b", 0.9], "c"]}}) == ["a", "b", "c"]
    rows = [{"id": "x", "value": 3.2, "intervals": [[3100, 3300]], "steps": {"numbers": [[0, 1, 1], [8, 2, 2]]},
             "raw": {"multiplier": 1.0, "ocr": [{"text": "r/min"}]}}]
    (tmp_path / "answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(sys, "argv", ["mult_rule.py", "--mb", str(tmp_path)])
    mult_rule.main()
    assert "0.0% -> 100.0%  multiplier changed on 1, fixed 1, broke 0" in capsys.readouterr().out


def test_units_by_size_order_and_accepted_spellings():
    from unit_rule import unit_of, unit_ok
    c = (256, 256)
    assert unit_of([text("kPa", y=330), text("MPa", y=300), text("0"), text("100", 300, 260)], c, read=[0, 0.5, 1.0]) == "MPa"
    assert unit_of([text("kPa", y=330), text("MPa", y=300), text("0.1"), text("0.5", 300, 260)], c, read=[0, 50, 100]) == "kPa"
    assert unit_of([], c, tach=True) == "rpm" and unit_of([], c, circular=True) == "degree" and unit_of([], c) is None
    assert unit_ok("bar", [["bar", "BAR"]]) and not unit_ok("psi", [["bar"]]) and unit_ok("V", [""])


def test_a_pivot_from_the_numbers_and_from_the_marks(tmp_path, capsys, monkeypatch):
    import geometry_from_numbers as g
    pts = [at(v, radius=150.0) for v in (0, 2, 4, 6, 8, 10)]
    (cx, cy), r, off = g.circle(pts)
    assert (cx, cy) == pytest.approx((256.0, 256.0), abs=1e-6) and r == pytest.approx(150.0) and off < 1e-9
    assert g.arc_span(pts, (256, 256)) == pytest.approx(270.0) and g.believable((cx, cy), r, off, pts)
    assert not g.believable((cx, cy), 30.0, off, pts)  # a circle too small for a dial cut-out
    nums = [[v, *at(v, radius=150.0)] for v in (0, 2, 4, 6, 8, 10)]
    row = {"id": "a", "reading": 3.0, "range": 10.0, "intervals": [[2.9, 3.1]], "steps": {"numbers": nums},
           "raw": {"p4": [[0, 0], [0, 0], [250.0, 262.0], list(at(3.0, radius=120.0))], "multiplier": 1.0,
                   "marks": [[*at(v, radius=170.0), 0.9] for v in (1, 3, 5, 7, 9)]}}
    (tmp_path / "answers.jsonl").write_text(json.dumps(row) + "\n" + json.dumps({"id": "b", "raw": None}) + "\n")
    monkeypatch.setattr(sys, "argv", ["geometry_from_numbers.py", str(tmp_path)])
    g.main()
    out = json.loads((tmp_path / "geometry_from_numbers.json").read_text())
    assert out["photos"] == 1 and out["pivot_replaced_on"] == {"as run": 0, "pivot from numbers": 1, "pivot from marks": 1,
                                                                 "pivot from numbers, else marks": 1}
    assert out["right"]["pivot from numbers"] == 1.0  # the pivot moved to the numbers' centre reads 3.0
    assert out["pivot_moved_median_share_of_cutout"] == pytest.approx(math.dist((250, 262), (256, 256)) / 512, abs=1e-3)


def test_router_measures():
    from router import auc, curve, fit
    y = np.array([1, 1, 0, 0, 1, 0], float)
    assert auc(np.array([0.9, 0.8, 0.1, 0.2, 0.7, 0.3]), y) == 1.0 and auc(np.array([0.5] * 6), y) == 0.5
    assert math.isnan(auc(np.array([0.1, 0.2]), np.array([1.0, 1.0])))
    c = curve(np.array([0.9, 0.1, 0.8, 0.2]), np.array([1.0, 0.0, 1.0, 0.0]), np.array([1.0, 1.0, 1.0, 0.0]))
    assert c[0] == {"answered_alone": 1.0, "within_2pct": 0.5, "within_5pct": 0.75} and c[-1]["within_2pct"] == 1.0
    x = np.column_stack([y + 0.1 * np.arange(6), np.ones(6)])
    predict, weights = fit(x, y, steps=500)
    assert (predict(x)[y == 1] > 0.5).all() and (predict(x)[y == 0] < 0.5).all() and set(predict.params) >= {"mean", "std", "weights", "bias"}
