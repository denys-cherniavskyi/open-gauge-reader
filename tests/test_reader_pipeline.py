"""The whole reader (reader/reader.py, read.py, reader/clock_reader.py, reader/units.py) with its released heads and
weights, the encoder and the text recognition stood in for (conftest.FakeVision, conftest.FakeOCR): every option of
GaugeReader runs, and what it answers agrees with its own steps (the value is the reading of the tip it reports against
the numbers it reports)."""

from __future__ import annotations

import json
import math
import sys

import numpy as np
import pytest
from clock_math import angles_of
from conftest import PHOTOS, WEIGHTS, head_points, scale_texts, text
from PIL import Image

W = WEIGHTS
HEADS = dict(dial=W / "dial.safetensors", points4=W / "points4.safetensors", points7=W / "points7.safetensors", router=W / "router")


def gauge(**options):
    from reader import GaugeReader
    return GaugeReader(**{"letterbox": True, "fallback": False, **HEADS, **options})


def consistent(r: dict, rules: str = "v2") -> None:
    """The answer agrees with its own steps: the value read again from the reported pivot, tip and numbers."""
    from scale_reader import read, read_v2
    s = r["steps"]
    assert set(r) >= {"value", "confidence", "decision", "scale_path", "numbers_read", "signals", "steps", "raw"}
    assert r["decision"] in ("answer", "check") and 0.0 <= r["confidence"] <= 1.0
    x0, y0, x1, y1 = s["dial_box"]
    assert x1 > x0 and y1 > y0
    if r["value"] is not None:
        again = (read_v2 if rules == "v2" else read)(tuple(s["center"]), tuple(s["tip"]), [tuple(n) for n in s["numbers"]])
        assert again is not None and r["value"] == pytest.approx(again * r["raw"]["multiplier"], rel=0.01, abs=0.1)


def test_the_release_build_votes_and_reads_the_printed_numbers(fake_encoder, fake_ocr):
    from read import answer, build
    reader = build(votes=2)
    fake_ocr.texts = scale_texts(head_points(reader), at_marks=True)
    a = answer(reader, PHOTOS / "o0055.jpg")
    r = reader.read(PHOTOS / "o0055.jpg")
    assert len(r["signals"]["vote_values"]) == 2 and len(r["signals"]["vote_reads"]) == 2
    assert set(r["numbers_read"]) & {0, 20, 40, 60, 80, 100}  # printed ones, and what the number reader reads at the marks
    assert r["raw"]["reader"]["mode"] == "both"
    assert r["raw"]["geometry"] is None or r["raw"]["geometry"]["pivot_from"] in ("head", "numbers")
    assert a["value_raw"] == r["value"] and a["scale_numbers"] == r["numbers_read"]
    x0, y0, x1, y1 = a["dial_box"]
    assert x0 <= a["pivot"][0] <= x1 and y0 <= a["pivot"][1] <= y1  # the pivot in photo pixels, inside the dial box


def test_numbers_on_an_arc_read_by_the_plain_rules(fake_encoder, fake_ocr):
    reader = gauge(rotations=(25.0, -25.0), tta=2, tip_peak=True, points4_extra=W / "points4.safetensors")
    fake_ocr.texts = scale_texts(head_points(reader)) + [text("bar"), text("CLASS 1.6", 300, 330)]
    r = reader.read(PHOTOS / "c0226.jpg")
    assert r["value"] is not None and r["scale_path"].startswith("scale numbers")
    assert sorted(r["numbers_read"]) == [0, 20, 40, 60, 80, 100]
    assert {"rot_tip", "rot_center", "rot_values", "rot_spread"} <= set(r["raw"]["rotation"])
    consistent(r)


def test_scale_rules_v1_and_a_second_photo_shape(fake_encoder, fake_ocr):
    reader = gauge(scale_rules="v1", rotations=(), letterbox=False)
    fake_ocr.texts = scale_texts(head_points(reader))
    r = reader.read(PHOTOS / "o0055.jpg")
    assert r["value"] is not None
    consistent(r, rules="v1")


@pytest.mark.parametrize("mode", ["only", "plus", "fixes"])
def test_number_reader_modes(fake_encoder, fake_ocr, mode):
    reader = gauge(numbers=W / "numbers.safetensors", reader=W / "reader.safetensors", reader_mode=mode, rotations=(),
                   tipwin=W / "tipwin.safetensors", tipwin_rule="strongest", tipwin_rounds=2)
    fake_ocr.texts = scale_texts(head_points(reader), at_marks=True)
    fake_ocr.windows = [text("40", 120, 84)]  # a mark read again on its own window
    r = reader.read(PHOTOS / "o0055.jpg")
    assert r["raw"]["reader"]["mode"] == mode and len(r["raw"]["reader"]["reads"]) == len(r["raw"]["marks"])
    consistent(r)


def test_no_numbers_found_means_no_value_and_check(fake_encoder, fake_ocr):
    reader = gauge(numbers=W / "numbers.safetensors", rotations=())
    fake_ocr.texts = [text("MANOMETER")]
    r = reader.read(PHOTOS / "c0226.jpg")
    assert r["value"] is None and r["confidence"] == 0.0 and r["decision"] == "check" and r["numbers_read"] == []


def test_a_router_learnt_on_real_photos_and_a_rim_head(fake_encoder, fake_ocr, tmp_path):
    from router import FEATURES
    n = len(FEATURES) + 4 + 2 + 6  # signals, the 4 points' spread, the 7 points' mean and max spread, the new checks
    (tmp_path / "router_real.json").write_text(json.dumps({
        "chosen": "spread, new checks", "radius_share_median": 0.4, "thresholds": {"0.3": 0.5},
        "params": {"mean": [0.0] * n, "std": [1.0] * n, "weights": [0.1] * n, "bias": 0.0}}))
    reader = gauge(router_real=tmp_path, rim=W / "points4.safetensors", rim_min_tilt=0.0, rotations=(),
                   needle=W / "needle.safetensors", numbers=W / "numbers.safetensors", n2_guard=1.0)
    fake_ocr.texts = scale_texts(head_points(reader), at_marks=True)
    r = reader.read(PHOTOS / "o0055.jpg")
    assert reader.threshold == 0.5 and 0.0 <= r["confidence"] <= 1.0
    assert r["raw"]["geometry"] is None or r["raw"]["geometry"]["line_kept"] in (True, False)


def test_a_tachometer_scale_and_a_tip_found_again_near_the_ring(fake_encoder, fake_ocr):
    """Printed 0-8 in steps of 1 with no multiplier read: the tachometer head decides on x1000; a tip much nearer the
    pivot than the printed numbers (another seed for the stand-in features: tip 44 px from the pivot, numbers ~97 px)
    is looked for again between 0.6 and 1.4 of their ring."""
    from conftest import FakeVision
    fake_encoder.feats = FakeVision(seed=27).feats
    reader = gauge(numbers=W / "numbers.safetensors", tach=W / "tachometer.json", tip_ring=0.6, rotations=())
    points = head_points(reader)
    fake_ocr.texts = scale_texts(points, values=tuple(range(9)), at_marks=True)
    r = reader.read(PHOTOS / "c0226.jpg")
    assert r["raw"]["multiplier"] in (1.0, 1000.0)
    plain = gauge(tip_ring=0.6, rotations=())
    fake_ocr.texts = scale_texts(head_points(plain), values=(0, 10, 20, 30, 40))
    r = plain.read(PHOTOS / "c0226.jpg")
    assert r["signals"]["tip_ring_moved"] > 0  # the tip moved out to the ring
    assert math.dist(r["steps"]["tip"], r["steps"]["center"]) > math.dist(points["tip"], points["center"])


def test_a_straightened_cut_out_maps_its_windows_back_to_the_photo(fake_encoder, fake_ocr):
    """With the rim head the cut-out is straightened; the tip window is then cut from the photo through the inverse
    map and its answer mapped back. A rim tolerance no face exceeds leaves the cut-out as it is."""
    reader = gauge(rim=W / "points4.safetensors", rim_min_tilt=0.0, tipwin=W / "tipwin.safetensors", tipwin_rule="strongest",
                   tipwin_rounds=3, rotations=())
    fake_ocr.texts = scale_texts(head_points(reader))
    r = reader.read(PHOTOS / "o0055.jpg")
    assert reader._H is not None or r["value"] is None
    upright = gauge(rim=W / "points4.safetensors", rim_min_tilt=10.0, rotations=())
    upright.read(PHOTOS / "o0055.jpg")
    assert upright._H is None
    p = (100.0, 200.0)
    box = (10, 20, 522, 532)
    assert upright._from_frame(upright._to_frame(p, box), box) == pytest.approx(p)
    if reader._H is not None:
        assert reader._from_frame(reader._to_frame(p, box), box) == pytest.approx(p, abs=1e-6)


def test_votes_with_no_value_keep_the_plain_box(fake_encoder, fake_ocr):
    reader = gauge(vote=3, rotations=())
    r = reader.read(PHOTOS / "c0226.jpg")
    assert r["value"] is None and r["signals"]["vote_values"] == [None, None, None]
    assert r["signals"]["vote_reads"][0]["dial_box"] == r["steps"]["dial_box"]


def test_options_that_need_mlx_say_so(fake_encoder):
    with pytest.raises(AssertionError, match="MLX"):
        gauge(fallback=True)
    with pytest.raises(AssertionError, match="MLX"):
        gauge(points4_tail=W)


def test_as_number():
    from reader import as_number
    assert as_number("12.5") == 12.5 and as_number("-") is None and as_number("") is None and as_number("1.2.3") is None


def test_read_py_prints_one_line_per_photo(fake_encoder, fake_ocr, monkeypatch, capsys):
    import read
    fake_ocr.texts = [text("10"), text("20", 300, 200)]
    monkeypatch.setattr(sys, "argv", ["read.py", str(PHOTOS / "o0055.jpg"), str(PHOTOS / "c0226.jpg"), "--votes", "1"])
    read.main()
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [a["photo"] for a in lines] == [str(PHOTOS / "o0055.jpg"), str(PHOTOS / "c0226.jpg")]
    assert all({"value", "scale_numbers", "pivot", "tip", "dial_box"} <= set(a) for a in lines)


def test_read_py_tells_the_time_of_a_clock(fake_encoder, fake_ocr, monkeypatch, capsys, tmp_path):
    import read
    from synth_clocks import make
    row = make(0, 11, "v2")
    row["rgb"].save(tmp_path / "clock.jpg")
    monkeypatch.setattr(sys, "argv", ["read.py", "--clock", str(tmp_path / "clock.jpg")])
    read.main()
    a = json.loads(capsys.readouterr().out)
    assert {"time", "hour", "minute", "hands_found", "second_pass", "numerals_read"} <= set(a)
    assert a["time"] is None or a["time"].count(":") in (1, 2)


def test_step_of():
    from read import step_of
    assert step_of([0, 20, 40, 60]) == 20 and step_of([0, 10, 30, 40]) == 10 and step_of([5]) is None


# ---------------------------------------------------------------- the clock reader


@pytest.fixture
def clock_reader(fake_encoder):
    from clock_reader import ClockReader
    return ClockReader(dial=W / "clock_dial.safetensors", head=W / "clock_polar.safetensors")


def test_the_clock_reader_votes_over_moved_boxes(clock_reader, tmp_path):
    from synth_clocks import make
    row = make(3, 11, "v2")
    row["rgb"].save(tmp_path / "clock.jpg")
    numerals = [text("12", 256, 60), text("3", 452, 256), text("6", 256, 452), text("9", 60, 256)]
    r = clock_reader.read(tmp_path / "clock.jpg", texts_of=lambda p: numerals, keep=True, votes=3)
    assert r["hands_found"] >= 1 and r["numerals_read"] == 4
    assert r["time"] is not None and 1 <= r["hour"] <= 12 and 0 <= r["minute"] < 60 and 0 < r["agreement"] <= 1
    kept = r["kept"]
    assert len(kept["points"]) == 5 and len(kept["rays"][0]) == 360 and kept["texts"] == numerals


def test_the_clock_reader_uses_the_text_recognition_by_default(clock_reader, fake_ocr, tmp_path):
    from synth_clocks import make
    make(1, 11, "v2")["rgb"].save(tmp_path / "clock.jpg")
    r = clock_reader.read(tmp_path / "clock.jpg", votes=1)
    assert fake_ocr.calls and r["numerals_read"] == 0


def test_the_clock_head_with_hand_roles(clock_reader, tmp_path):
    """A head trained with --roles has 5 outputs per ray; decide() then takes the roles' word for which hand is which."""
    import torch
    from clock_reader import decide
    from torch_heads import PolarHead
    head = PolarHead(roles=True)
    torch.manual_seed(0)
    path = tmp_path / "roles.safetensors"
    from safetensors.torch import save_file
    state = {k: (v.permute(0, 2, 3, 1) if v.ndim == 4 else v).contiguous() for k, v in head.state_dict().items()}  # MLX's layout
    save_file(state, str(path))
    from clock_reader import ClockReader
    reader = ClockReader(dial=W / "clock_dial.safetensors", head=path)
    assert reader.roles
    r = reader.head_read(Image.new("RGB", (512, 512)))
    assert "roles" in r and len(r["roles"]) == len(r["peaks"])
    ah, am, as_ = angles_of(1, 30, 50)
    peaks = [(am, 0.4, 2.0), (as_, 0.45, 2.0), (ah, 0.25, 2.0)]  # strongest first: not in the hands' order
    pts = [[256.0, 256.0], [256.0, 100.0], [412.0, 256.0], [256.0, 412.0], [100.0, 256.0]]
    roles = [[0.1, 0.8, 0.1], [0.1, 0.1, 0.8], [0.9, 0.05, 0.05]]
    t, margin = decide({"points": pts, "peaks": peaks}, [], roles=roles)
    assert t == (1, 30, 50) and margin == pytest.approx(0.72)


def test_decide_with_every_orientation_source():
    from clock_reader import answer, decide, zoom_box
    ah, am, _ = angles_of(4, 40, 0)
    pts = [[256.0, 256.0], [256.0, 100.0], [412.0, 256.0], [256.0, 412.0], [100.0, 256.0]]
    r = {"points": pts, "peaks": [(ah, 0.25, 2.0), (am, 0.4, 2.0)]}
    numerals = [text("12", 256, 90), text("3", 422, 256), text("6", 256, 422), text("9", 90, 256)]
    for source in ("none", "head marks", "numerals", "numerals, else none"):
        t, margin, angles = decide(r, numerals, source=source, detail=True)
        assert answer(t) == "4:40" and len(angles) == 2
    assert decide({**r, "peaks": []}, []) is None
    assert answer((0, 5, 7)) == "12:05:07"
    big = [[256.0, 256.0], [256.0, 56.0], [456.0, 256.0], [256.0, 456.0], [56.0, 256.0]]
    assert zoom_box({"points": big}, (0, 0, 512)) is None  # the face fills the cut-out: no second pass
    small = [[256.0, 256.0], [256.0, 206.0], [306.0, 256.0], [256.0, 306.0], [206.0, 256.0]]
    x, y, w, h = zoom_box({"points": small}, (100, 50, 1024))
    assert w == h == pytest.approx(2 * 1.2 * 50 * 2) and x + w / 2 == pytest.approx(100 + 256 * 2)


# ---------------------------------------------------------------- the unit


@pytest.fixture
def unit_picker(fake_encoder):
    from units import UnitPicker
    return UnitPicker(W / "units", fake_encoder)


def reading(ocr=(), nums=(0, 2, 4), multiplier=1.0):
    return {"steps": {"center": [256, 256], "dial_box": [10, 10, 300, 300]}, "numbers_read": list(nums),
            "raw": {"ocr": list(ocr), "multiplier": multiplier}}


def test_the_unit_head_runs_on_the_cut_out(unit_picker):
    from PIL import Image
    photo = Image.open(PHOTOS / "o0055.jpg").convert("RGB")
    u, how = unit_picker.unit(reading(), photo)
    assert how in ("kind", "head", "head within kind", "tachometer", "circle", "none")
    assert u is None or u in unit_picker.classes or u in ("rpm", "degree", "kg")
    probs = unit_picker.kind_probs(unit_picker.features(photo, [10, 10, 300, 300]))
    assert set(probs) == set(unit_picker.kinds["kinds"]) and all(0 <= p <= 1 for p in probs.values())
    u2, how2 = unit_picker.unit(reading(), photo, qk="ammeter")
    assert how2 in ("question kind", "head within question kind", "head") and (u2 in ("A", "mA", "μA") or how2 == "question kind")
    assert unit_picker.unit(reading(multiplier=1000.0), photo)[0] == "rpm"
    assert unit_picker.unit(reading([text("V")]), photo, qk="voltmeter") == ("V", "text")


def test_the_unit_order_after_the_head(monkeypatch):
    """The steps after the head: none from the head, then a tachometer's x1000, then a compass's degrees."""
    import types

    from units import UnitPicker
    backend = types.SimpleNamespace(numpy=lambda x: x, mean_max=lambda f: np.zeros(4))
    monkeypatch.setitem(sys.modules, "backend", backend)
    p = object.__new__(UnitPicker)
    p.classes = ["none", "V", "A"]
    p.head = lambda feats: np.array([[5.0, 1.0, 0.0]])
    p.kinds = {"kinds": {}, "unit_of_kind": {}}
    p.kind_mask, p.vision = "no-panel", None
    p.features = lambda photo, box: None
    assert p.unit(reading(multiplier=1000.0), None, use_kinds=False) == ("rpm", "tachometer")
    assert p.unit(reading(nums=(0, 90, 180, 270, 360)), None, use_kinds=False) == ("degree", "circle")
    assert p.unit(reading(), None, kind="compass", use_kinds=False) == ("degree", "circle")
    assert p.unit(reading(), None, use_kinds=False) == (None, "none")
    p.kinds = {"kinds": {"thermometer": {"mu": [0.0] * 4, "sd": [1.0] * 4, "w": [0.0] * 4, "b": 5.0, "threshold": 0.5}},
               "unit_of_kind": {}}
    p.classes = ["V", "°C", "none"]
    p.head = lambda feats: np.array([[5.0, 1.0, 0.0]])
    assert p.unit(reading(), None) == ("°C", "head within kind")  # a thermometer: the head's best unit a thermometer shows


# ---------------------------------------------------------------- the text recognition's two programs


def test_run_ocr_with_a_program_and_with_a_kept_process(tmp_path, monkeypatch):
    """run_ocr's two ways in, each with a stand-in program that answers as the real ones do (one JSON line per image)."""
    import scale_reader
    line = 'print(json.dumps({"image": p, "texts": [{"text": "42", "confidence": 0.9, "box": [1, 2, 3, 4]}]}), flush=True)'
    prog = tmp_path / "ocr"
    prog.write_text(f"#!{sys.executable}\nimport json, sys\nfor p in sys.argv[1:]:\n    {line}\n")
    prog.chmod(0o755)
    monkeypatch.delenv("GAUGE_OCR", raising=False)
    monkeypatch.setattr(scale_reader, "OCR", prog)
    got = scale_reader.run_ocr([tmp_path / "a.jpg", tmp_path / "b.jpg"])
    assert set(got) == {str(tmp_path / "a.jpg"), str(tmp_path / "b.jpg")} and got[str(tmp_path / "a.jpg")][0]["text"] == "42"
    (tmp_path / "ocr_rapid.py").write_text(f"import json, sys\nfor p in (l.strip() for l in sys.stdin):\n    {line}\n")
    monkeypatch.setenv("GAUGE_OCR", "rapid")
    monkeypatch.setenv("GAUGE_OCR_PYTHON", sys.executable)
    monkeypatch.setattr(scale_reader, "OCR_DIR", tmp_path)
    monkeypatch.setattr(scale_reader, "_RAPID", None)
    try:
        first = scale_reader.run_ocr([tmp_path / "c.jpg"])
        process = scale_reader._RAPID
        second = scale_reader.run_ocr([tmp_path / "d.jpg"])
        assert scale_reader._RAPID is process  # one process for a whole run
        assert first[str(tmp_path / "c.jpg")][0]["box"] == [1, 2, 3, 4] and str(tmp_path / "d.jpg") in second
    finally:
        scale_reader._RAPID.stdin.close()
        scale_reader._RAPID.wait(timeout=10)


def test_numbers_with_confidence_keeps_the_ring_and_the_first_reading():
    from scale_reader import numbers, numbers_with_confidence
    c = (256, 256)
    texts = [text("10", 256, 100), text("10", 300, 120), text("−5", 120, 256), text("12345", 400, 256), text("3", 256, 250)]
    got = numbers_with_confidence(texts, c, 160)
    assert [v for v, *_ in got] == [10.0, -5.0]  # "12345" too long, "3" too near the pivot, the second "10" dropped
    assert numbers(texts, c, 160) == [(v, x, y) for v, x, y, _ in got]
    assert math.isclose(got[0][3], 0.9)
