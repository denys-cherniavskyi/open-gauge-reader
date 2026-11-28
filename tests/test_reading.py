"""From points and printed numbers to a value: the geometry the reader ends with (reader/geometry.py,
reader/scale_reader.py, reader/head_math.py)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from conftest import CENTER, at, numbers
from geometry import angle, arc_position, read_value
from head_math import CHARS, END, decode, mirror, to_corners
from scale_reader import anchors, is_round_step, read, read_v2, scale_row


def test_angle_counts_counter_clockwise_from_the_right():
    assert angle((300, 256), CENTER) == pytest.approx(0)
    assert angle((256, 200), CENTER) == pytest.approx(90)  # up: image y points down
    assert angle((200, 256), CENTER) == pytest.approx(180)
    assert angle((256, 300), CENTER) == pytest.approx(270)


@pytest.mark.parametrize("value", [0.0, 0.5, 3.4, 5.0, 9.9, 10.0])
def test_read_value_between_the_scale_ends(value):
    got = read_value(CENTER, at(value), at(0), at(10), 0.0, 10.0)
    assert got == pytest.approx(value, abs=1e-9)


def test_a_needle_just_below_the_first_tick_reads_below_the_low_end():
    assert read_value(CENTER, at(-0.2), at(0), at(10), 0.0, 10.0) == pytest.approx(-0.2, abs=1e-9)
    assert arc_position(at(-0.2), CENTER, at(0), at(10)) < 0


def test_ticks_between_the_ends_split_the_scale_evenly():
    marks = [at(v) for v in (2.5, 5.0, 7.5)]
    assert read_value(CENTER, at(6.1), at(0), at(10), 0.0, 10.0, marks) == pytest.approx(6.1, abs=1e-9)


@pytest.mark.parametrize("reader", [read, read_v2])
@pytest.mark.parametrize("clockwise", [True, False])
def test_the_value_comes_from_the_printed_numbers(reader, clockwise):
    found = numbers([0, 2, 4, 6, 8, 10], clockwise=clockwise)
    assert reader(CENTER, at(3.4, clockwise=clockwise), found) == pytest.approx(3.4, abs=1e-6)


@pytest.mark.parametrize("reader", [read, read_v2])
def test_a_misread_number_is_dropped(reader):
    found = numbers([0, 2, 4, 8, 10]) + [(9.0, *at(6))]  # "6" read as "9"
    assert reader(CENTER, at(3.4), found) == pytest.approx(3.4, abs=1e-6)
    marks, _, _ = anchors(found, CENTER)
    assert 9.0 not in [v for _, v in marks]


def test_fewer_than_two_numbers_give_no_value():
    assert read(CENTER, at(3.4), numbers([4])) is None
    assert read_v2(CENTER, at(3.4), []) is None


def test_one_row_of_numbers_keeps_the_scale_and_drops_a_label():
    cands = [{"value": v, "angle": angle(at(v), CENTER)} for v in (0, 2, 4, 6, 8, 10)]
    cands.append({"value": 2.5, "angle": 95.0})  # "CLASS 2.5" printed on the face
    row = scale_row(cands)
    assert sorted(c["value"] for c in row) == [0, 2, 4, 6, 8, 10]


@pytest.mark.parametrize("values, round_step", [([0, 2, 4, 6], True), ([0, 25, 50, 100], True), ([0.0, 0.5, 1.5], True),
                                                ([0, 3, 7], False), ([5], False)])
def test_a_round_step(values, round_step):
    assert is_round_step(values) is round_step


def test_the_upper_scale_end_mirrors_the_lower_one():
    assert mirror((256, 256), (100, 400)) == (412, 400)


def test_the_dial_box_from_centre_and_log_side():
    np.testing.assert_allclose(to_corners(np.array([256.0, 250.0, math.log(100.0)])), [[206, 200], [306, 300]], atol=1e-4)


def test_number_reader_slots_stop_at_the_end_mark():
    ids = [CHARS.index(c) for c in "12.5"] + [END, CHARS.index("7")]
    assert decode(ids) == "12.5"
