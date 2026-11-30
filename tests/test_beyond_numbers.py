"""The scale step for a needle beyond the read numbers (v1.5): scale_reader.beyond_numbers and
apply_beyond_numbers on a drawn dial: 0-100 over 270 degrees, clockwise from lower left, the 0 not read."""

import math

from scale_reader import apply_beyond_numbers, beyond_numbers

C = (256.0, 256.0)


def at(value, r=200.0):
    """The point of a scale value: 0 at 225 degrees, 100 at -45 (counter-clockwise from the right, y down)."""
    a = math.radians(225.0 - 2.7 * value)
    return (C[0] + r * math.cos(a), C[1] - r * math.sin(a))


NUMBERS = [(v, *at(v, 160.0)) for v in (20, 40, 60, 80, 100)]  # 0 not read


def test_needle_inside_the_numbers_is_left_alone():
    assert beyond_numbers(C, at(50), NUMBERS, min_end=at(0)) is None


def test_needle_at_zero_reads_zero_with_the_scale_end():
    v = beyond_numbers(C, at(0), NUMBERS, min_end=at(0))
    assert v is not None and abs(v) < 0.5


def test_needle_between_zero_and_the_lowest_number():
    v = beyond_numbers(C, at(10), NUMBERS, min_end=at(0))
    assert v is not None and abs(v - 10) < 0.5


def test_apply_keeps_the_value_before_and_the_multiplier():
    answer = {"value": 3.7, "steps": {"center": list(C), "tip": list(at(0)), "numbers": NUMBERS},
              "raw": {"p4": [list(at(100)), list(at(0)), list(C), list(at(0))], "multiplier": 10.0}}
    out = apply_beyond_numbers(answer)
    assert out is not answer and abs(out["value"]) < 5 and out["raw"]["beyond_numbers"]["value_before"] == 3.7
    inside = {**answer, "steps": {**answer["steps"], "tip": list(at(50))}}
    assert apply_beyond_numbers(inside) is inside


def test_no_answer_no_change():
    answer = {"value": None, "steps": {}, "raw": {}}
    assert apply_beyond_numbers(answer) is answer
