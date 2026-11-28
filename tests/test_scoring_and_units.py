"""Rounding and scoring (reader/metric.py, reader/unit_rule.py), the unit step (reader/units.py) and the
printed multipliers (reader/mult_rule.py)."""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest
from metric import hit, rounded
from mult_rule import multiplier2
from unit_rule import mb_right, unit_of, unit_ok
from units import UnitPicker, question_kind, tach_thousands


def test_rounding_to_a_tenth_of_the_scale_step():
    assert rounded(3.44, [0, 2, 4, 6, 8, 10]) == pytest.approx(3.4)
    assert rounded(0.437, [0, 0.5, 1.0]) == pytest.approx(0.45)
    assert rounded(7.0, [5]) == 7.0  # one number: no step, the value as it is
    assert rounded(None, [0, 1]) is None


def test_a_value_inside_any_interval_is_right():
    assert hit(3.4, [[3.3, 3.5]])
    assert hit(7.0, [[3.3, 3.5], [6.9, 7.1]])
    assert not hit(3.6, [[3.3, 3.5]])
    assert not hit(None, [[3.3, 3.5]])


@pytest.mark.parametrize("question, kind", [
    ("What is the reading of the voltmeter?", "voltmeter"),
    ("Read the lower scale of the voltmeter in amperes", "voltmeter"),  # the first match wins
    ("How many rpm does the gauge show?", "tachometer"),
    ("What is the blood pressure?", "sphygmomanometer"),
    ("What does the dial show?", None),
    (None, None),
])
def test_the_instrument_the_question_names(question, kind):
    assert question_kind(question) == kind


def test_a_tachometer_printed_to_twelve_reads_in_thousands():
    r = {"value": 3.2, "numbers_read": [0, 2, 4, 6, 8], "raw": {}}
    assert tach_thousands(r, "tachometer") == (3200.0, [0, 2000, 4000, 6000, 8000])
    assert tach_thousands(r, "speedometer") == (3.2, [0, 2, 4, 6, 8])
    printed = {**r, "raw": {"multiplier": 1000.0}}
    assert tach_thousands(printed, "tachometer")[0] == 3.2
    assert tach_thousands({**r, "numbers_read": [0, 20, 40]}, "tachometer")[0] == 3.2


def text(s, x=250, y=300):
    return {"text": s, "box": [x, y, 20, 10]}


@pytest.mark.parametrize("printed, unit", [("V", "V"), ("mA", "mA"), ("kgf/cm2", "kgf/cm²"), ("\u041c\u041f\u0430", "MPa"), ("km/h", "km/h"),
                                           ("BAR", "bar"), ("CLASS 1.5", None)])
def test_the_unit_printed_on_the_dial(printed, unit):  # "\u041c\u041f\u0430": MPa in Cyrillic
    assert unit_of([text(printed)], (256, 256)) == unit


def test_two_units_on_one_dial_follow_the_numbers_read():
    texts = [text("psi", y=330), text("bar", y=300), text("0"), text("2"), text("4")]
    assert unit_of(texts, (256, 256), read=[0, 20, 40, 60]) == "psi"  # bigger numbers: the smaller unit


def test_measurebench_rule():
    kw = {"interval": [3.3, 3.5], "units": ["V", "volt"]}
    assert mb_right(3.4, "V", kw)
    assert not mb_right(3.4, "A", kw)
    assert not mb_right(3.6, "V", kw)
    assert mb_right(6.5, "A", {"interval": [6, 7], "units": []})  # no unit asked
    # the benchmark matches a unit as a substring of the answer: a compass read in "°F" passes "°"
    assert mb_right(281.4, "°F", {"interval": [278, 282], "units": ["degree", "°"]})
    assert unit_ok("kgf/cm²", ["kg/cm²"]) and not unit_ok(None, ["V"]) and unit_ok(None, [])


@pytest.fixture
def picker(monkeypatch):
    """A UnitPicker with a fixed head (it says "A") and no encoder, to test the order of the rules."""
    backend = types.SimpleNamespace(numpy=lambda x: x, mean_max=lambda f: np.zeros(4))
    monkeypatch.setitem(sys.modules, "backend", backend)
    p = object.__new__(UnitPicker)
    p.classes = ["A", "V", "none", "rpm", "kg"]
    p.head = lambda feats: np.array([[3.0, 2.0, 0.0, 1.0, 0.5]])
    p.kinds = {"kinds": {"weighing_scale": {"mu": [0.0] * 4, "sd": [1.0] * 4, "w": [0.0] * 4, "b": 5.0, "threshold": 0.5}},
               "unit_of_kind": {"tachometer": "rpm", "weighing_scale": "kg"}}
    p.kind_mask, p.vision = "no-panel", None
    p.features = lambda photo, box: None
    return p


def answer(ocr=()):
    return {"steps": {"center": [256, 256], "dial_box": [0, 0, 512, 512]}, "raw": {"ocr": list(ocr)}, "numbers_read": [0, 2, 4]}


def test_unit_order_text_first(picker):
    assert picker.unit(answer([text("V")]), None, qk="voltmeter") == ("V", "text")


def test_unit_order_the_question_kind_next(picker):
    assert picker.unit(answer(), None, qk="tachometer") == ("rpm", "question kind")


def test_unit_order_the_head_within_the_question_kind(picker):
    assert picker.unit(answer(), None, qk="voltmeter") == ("V", "head within question kind")


def test_unit_order_a_confident_kind_when_the_question_names_none(picker):
    assert picker.unit(answer(), None) == ("kg", "kind")
    assert picker.unit(answer(), None, use_kinds=False) == ("A", "head")


def test_multipliers_printed_on_the_dial():
    assert multiplier2(["x100"], 10) == 100.0
    assert multiplier2(["×1000"], 8) == 1000.0
    assert multiplier2(["r/min"], 8) == 1000.0  # a tachometer printed to 8
    assert multiplier2(["r/min"], 80) == 1.0
    assert multiplier2(["0", "20", "40"], 40) == 1.0
