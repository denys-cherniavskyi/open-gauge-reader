"""Clocks: the time from hand angles (reader/clock_math.py), the generator's labels (generator/synth_clocks.py) and
the labelling page's clock tasks (labeling/make_tasks.py --kind clock)."""

from __future__ import annotations

import json
import math
import random
import subprocess
import sys

import numpy as np
import pytest
from clock_math import angles_of, apply, dial_points, frontal, hand_angle, homography, minutes_apart, time_by_length, time_joint
from conftest import ROOT


@pytest.mark.parametrize("seed", range(3))
def test_exact_angles_give_the_time(seed):
    rng = random.Random(seed)
    for _ in range(500):
        h, m, s = rng.randrange(12), rng.randrange(60), rng.randrange(60)
        ah, am, as_ = angles_of(h, m, s)
        assert time_joint([(ah, 0.5), (am, 0.8), (as_, 0.9)], True)[0] == (h, m, s)
        t, _, _ = time_joint([(ah, 0.5), (am, 0.8)], False)  # no second hand: the minute within one
        assert minutes_apart(t, (h, m, s)) <= 1


def test_the_minute_carries_into_the_hour():
    ah, am, _ = angles_of(3, 59, 59)
    assert time_joint([(ah, 0.5), (am, 0.8)], False)[0][:2] == (4, 0)


def test_rotated_roles_are_told_apart_by_length():
    # at 10:10:00 the three angles also read as 1:59:51 with the roles turned round; lengths decide
    ah, am, as_ = angles_of(10, 10, 0)
    t, _, margin = time_joint([(ah, 0.5), (am, 0.8), (as_, 0.9)], True)
    assert t == (10, 10, 0) and margin > 1
    assert time_joint([(ah, 0.5), (am, 0.8), (as_, 0.9)], True, length_weight=0.0)[2] < 1  # without lengths: a near tie


def test_by_length_reads_the_shortest_hand_as_the_hour():
    ah, am, _ = angles_of(7, 25, 0)
    assert time_by_length([(am, 0.8), (ah, 0.5)])[:2] == (7, 25)


def test_tolerance_from_tip_noise_keeps_exact_answers():
    ah, am, as_ = angles_of(2, 47, 13)
    assert time_joint([(ah, 60.0), (am, 90.0), (as_, 95.0)], True, tip_sigma=4.0)[0] == (2, 47, 13)


def test_frontal_view_undoes_a_tilt():
    tilt = homography(np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float), np.array([[-0.7, -1.2], [1.25, -0.85], [0.9, 1.15], [-1.15, 0.8]]))
    ref = dial_points(0.85)
    seen = apply(tilt, ref) * 200
    h, m, s = 8, 41, 30
    ah, am, _ = angles_of(h, m, s)
    tips = np.array([[0.5 * math.sin(math.radians(a)), -0.5 * math.cos(math.radians(a))] for a in (ah, am)])
    tips_seen = apply(tilt, tips) * 200
    fmap, residual = frontal(seen[0], dict(zip((12, 3, 6, 9), map(tuple, seen[1:]))))
    assert residual < 1e-9
    c, back = apply(fmap, seen[:1])[0], apply(fmap, tips_seen)
    assert abs(((hand_angle(c, back[1]) - am) + 180) % 360 - 180) < 1e-6


@pytest.mark.parametrize("index", range(8))
def test_generated_clock_labels_read_back_as_their_time(index):
    from synth_clocks import make
    row = make(index, 11, "v2")
    p = {k: tuple(v) for k, v in row["points"].items()}
    fmap, _ = frontal(p["center"], {12: p["twelve"], 3: p["three"], 6: p["six"], 9: p["nine"]})
    c = apply(fmap, [p["center"]])[0]
    names = ["hour", "minute"] + (["second"] if row["second_hand"] else [])
    tips = apply(fmap, [p[n] for n in names])
    hands = [(hand_angle(c, q), float(np.linalg.norm(q - c))) for q in tips]
    t, _, _ = time_joint(hands, row["second_hand"])
    h, m, s = row["time"]
    assert minutes_apart(t, (h, m, s)) <= 1, (t, row["time"], row["style"])


def test_clock_scoring_helpers():
    from clock_scores import secs, ten_ten, wilson
    assert secs("11:15:59") == 11 * 3600 + 15 * 60 + 59 and secs("8:00") == 8 * 3600
    assert ten_ten("The time is 10:10.") and ten_ten("22:10:05") and not ten_ten("10:11")
    lo, hi = wilson(12, 118)
    assert 0.05 < lo < 0.102 < hi < 0.18
    assert wilson(0, 0) == [0.0, 0.0]


def test_clock_labelling_tasks_hold_every_point_the_page_asks_for(tmp_path):
    make = [sys.executable, str(ROOT / "labeling" / "make_tasks.py"), str(ROOT / "tests" / "photos"), "--out", str(tmp_path), "--kind", "clock"]
    subprocess.run(make, check=True, capture_output=True)
    tasks = json.loads((tmp_path / "site" / "tasks.json").read_text())
    page = (tmp_path / "site" / "index.html").read_text()
    assert tasks and all(t["kind"] == "clock" and t["box_from_marks"] for t in tasks)
    for t in tasks:
        assert t["place"] == ["center", "twelve", "three", "six", "nine", "hour", "minute", "second"]
        assert all(f'"{n}"' in page for n in t["place"])  # the page knows every point it is asked for
        pre = t["pre"]
        _, residual = frontal(pre["center"], {12: pre["twelve"], 3: pre["three"], 6: pre["six"], 9: pre["nine"]})
        assert residual < 1e-3 and len(pre["box"]) == 4  # the start marks are a frontal dial round the centre
    assert subprocess.run(make + ["--prelabel"], capture_output=True).returncode != 0  # no clock reader to propose points


def test_the_clock_head_loads_and_answers_in_shape():
    os_env = __import__("os").environ.get("GAUGE_BACKEND", "torch")
    if os_env != "torch":
        pytest.skip("the PyTorch twin is checked here; the MLX head by scripts/check_polar_parity.py")
    import torch
    from torch_heads import PolarHead
    head = PolarHead()
    head.load_weights(str(ROOT / "weights" / "clock_polar.safetensors"))
    pts, logits, lengths = head(torch.zeros(1, 1024, 768))
    assert pts.shape == (1, 5, 2) and logits.shape == (1, 360) and lengths.shape == (1, 360)
    assert float(pts.min()) >= 0 and float(pts.max()) <= 1 and float(lengths.max()) <= PolarHead.MAX_LEN


@pytest.mark.parametrize("h, m, s", [(10, 8, 37), (3, 59, 59), (12, 0, 5), (7, 25, None)])
def test_the_reader_tells_the_time_from_exact_hands(h, m, s):
    from clock_reader import answer, decide
    ah, am, as_ = angles_of(h % 12, m, s or 0)
    c = (256.0, 256.0)
    hands = [(ah, 0.25), (am, 0.4)] + ([(as_, 0.45)] if s is not None else [])  # angle, length share of the cut-out
    r = {"points": [list(c)] + [[256.0, 100.0], [412.0, 256.0], [256.0, 412.0], [100.0, 256.0]],
         "peaks": [(a, length, 1.0) for a, length in hands]}
    t, _ = decide(r, texts=[], source="numerals, else none")  # no numerals read: no correction
    assert answer(t) == (f"{h}:{m:02d}:{s:02d}" if s is not None else f"{h}:{m:02d}")
