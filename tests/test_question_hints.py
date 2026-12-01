"""Rules on the question text (reader/question_hints.py): a tachometer's multiplier (M1), a negative power of ten
(M2), a unit note that is not a multiplier (M3) and fuel gauges by their 0 and 1 marks (T)."""

from __future__ import annotations

import pytest
from question_hints import fuel, with_question


def ocr(*texts):
    return [{"text": t, "box": [0, 0, 20, 10]} for t in texts]


def answer(value, numbers, mult=1.0, texts=(), steps=None):
    return {"value": value, "numbers_read": [n * mult for n in numbers], "raw": {"multiplier": mult, "ocr": ocr(*texts)},
            "steps": steps or {}}


@pytest.mark.parametrize("numbers, mult, value, expected", [
    ([0, 2, 4, 6, 8], 1.0, 3.2, 3200.0),         # printed 0-8, no x1000 read
    ([0, 1, 2, 3, 4, 5], 100.0, 325.0, 3250.0),  # "x1000" read as "x100"
    ([0, 10, 20, 30], 1.0, 5.7, 570.0),          # 0-30 x100 (a diesel engine)
    ([0, 2000, 4000, 6000], 1.0, 3200.0, 3200.0),  # printed in rpm: unchanged
])
def test_m1_a_tachometer_reads_thousands_of_rpm(numbers, mult, value, expected):
    r = with_question(answer(value, numbers, mult), "What is the reading of the tachometer in rpm?")
    assert r["value"] == pytest.approx(expected)
    assert r["question_rule"] == ([] if expected == value else ["M1"])


def test_m1_needs_the_question():
    r = with_question(answer(3.2, [0, 2, 4, 6, 8]), "What is the reading of the instrument?")
    assert r["value"] == 3.2 and r["question_rule"] == []


@pytest.mark.parametrize("printed", ["x10'MPa", "X10-MPa", "×10⁻¹MPa", "x10^-1 MPa"])
def test_m2_a_negative_power_of_ten(printed):
    r = with_question(answer(76.5, [0, 7, 9.8], mult=10.0, texts=(printed,)), "What is the reading on the instrument?")
    assert r["value"] == pytest.approx(0.765) and r["question_rule"] == ["M2"]


def test_m3_a_unit_note_is_not_a_multiplier():
    r = with_question(answer(174.0, [1, 2, 3, 4], mult=100.0, texts=("bar=kPax100",)), "What is the reading on the instrument?")
    assert r["value"] == pytest.approx(1.74) and r["question_rule"] == ["M3"]
    kept = with_question(answer(500.0, [1, 2, 3], mult=100.0, texts=("x100",)), "What is the reading on the instrument?")
    assert kept["value"] == 500.0 and kept["question_rule"] == []


def fuel_steps(tip, marks=((0.0, 100, 300), (1.0, 300, 300))):
    """A fuel gauge with the pivot above the arc: 0 lower left, 1 lower right, half straight down."""
    return {"center": [200, 200], "tip": list(tip), "numbers": [list(m) for m in marks]}


@pytest.mark.parametrize("tip, level", [((200, 340), 0.5), ((100, 300), 0.0), ((300, 300), 1.0), ((60, 200), 0.0)])
def test_t_fuel_level_along_the_short_arc(tip, level):
    r = answer(12.0, [0, 1, 12], steps=fuel_steps(tip))
    assert fuel(r, "What's the reading on the car's fuel gauge?") == pytest.approx(level, abs=1e-6)
    assert with_question(r, "fuel gauge?")["question_rule"] == ["T"]


def test_t_fuel_by_the_letters_and_only_for_fuel():
    r = answer(3.0, [3], steps={"center": [200, 200], "tip": [200, 340], "numbers": [[3.0, 150, 100]]})
    r["raw"]["ocr"] = [{"text": "E", "box": [90, 295, 20, 10]}, {"text": "F", "box": [290, 295, 20, 10]}]
    assert fuel(r, "How much fuel is left?") == pytest.approx(0.5, abs=0.02)
    assert fuel(r, "What is the reading of the voltmeter?") is None
    assert fuel(answer(3.0, [3], steps={"center": [200, 200], "tip": [200, 340], "numbers": []}), "fuel?") is None


def test_r1_fuel_by_its_printed_marks_where_t_cannot():
    """No 0 among the read numbers and no E (T needs 0 or E, and 1 or F): the marks the text recognition read as words
    (R for reserve, 1/2, F) decide."""
    from question_hints import fuel_fallback
    c = [200.0, 200.0]
    r = answer(12.0, [1, 12], steps={"center": c, "tip": [200, 340], "numbers": [[1.0, 300, 300], [12.0, 200, 345]]})
    r["raw"]["ocr"] = [{"text": "R", "box": [90, 295, 20, 10]}, {"text": "1/2", "box": [190, 340, 20, 10]},
                       {"text": "F", "box": [290, 295, 20, 10]}]
    assert fuel(r, "fuel gauge?") is None
    assert fuel_fallback(r, "What's the reading on the car's fuel gauge?") == pytest.approx(0.5, abs=0.02)
    w = with_question(r, "What's the reading on the car's fuel gauge?")
    assert w["question_rule"] == ["R1"] and w["value"] == pytest.approx(0.5, abs=0.02)
    assert with_question(r, "fuel?", rules=("M1", "M2", "M3", "T"))["question_rule"] == []  # R1 left out
    r["raw"]["ocr"].append({"text": "%", "box": [0, 0, 5, 5]})  # a scale in percent is read as printed
    assert fuel_fallback(r, "fuel?") is None


def test_r2_no_answer_below_zero_on_a_scale_without_minus():
    """A 0-300 dial read only to 140, the needle at 300: across the gap it would read below 0; past 140 it reads 300."""
    from conftest import at, numbers
    from scale_reader import past_the_last_number, read_v2
    kw = {"low": 0.0, "high": 300.0}
    nums = numbers([0, 20, 40, 60, 80, 100, 120, 140], **kw)
    tip = at(300.0, **kw)
    v = read_v2(at(150, radius=0, **kw), tip, nums)
    assert v < -0.05 * 140  # the gap rule takes the needle as below 0
    r = {"value": v, "steps": {"center": list(at(150, radius=0, **kw)), "tip": list(tip), "numbers": [list(n) for n in nums]}, "raw": {}}
    out = past_the_last_number(r)
    assert out["value"] == pytest.approx(300.0, abs=1.0) and out["raw"]["past_the_last_number"]["value_before"] == v
    slight = {**r, "value": -2.0}  # 2 below 0 on a 140 span: a needle resting under zero, left as it is
    assert past_the_last_number(slight) is slight
    vacuum = {**r, "steps": {**r["steps"], "numbers": [list(n) for n in numbers([-100, -50, 0], **kw)]}}
    assert past_the_last_number(vacuum) is vacuum  # minus printed: negative answers are real
