"""The generators (generator/synth_dials.py, generator/synth_clocks.py): every kind of dial they draw, labels that read
back as the value they were drawn for, and both command lines writing their train/valid/test splits."""

from __future__ import annotations

import json
import multiprocessing.dummy
import sys

import pytest
from PIL import Image


def run(module, *argv):
    saved = sys.argv
    sys.argv = [f"{module.__name__}.py", *map(str, argv)]
    try:
        module.main()
    finally:
        sys.argv = saved


@pytest.mark.parametrize("seed, panel, second, markers", [(0, 0.0, 0.0, False), (1, 1.0, 0.0, False), (2, 0.0, 1.0, False),
                                                          (3, 0.0, 1.0, True), (4, 1.0, 1.0, True)])
def test_generated_dials_read_back_as_their_value(tmp_path, seed, panel, second, markers):
    """The needle and the printed numbers the generator draws, read with the reader's own rule (scale_reader.read_v2),
    give the value it labels, within 5% of the scale (the tilt bends the angles a little)."""
    import synth_dials
    from scale_reader import read_v2
    (tmp_path / "images").mkdir()
    for index in range(3):
        row = synth_dials.work((index, seed, str(tmp_path), panel, second, markers))
        p = row["points"]
        got = read_v2(tuple(p["center"]), tuple(p["tip"]), [(v, x, y) for v, _, x, y in row["labels"]])
        assert got is not None and abs(got - row["value"]) <= 0.05 * (row["high"] - row["low"]), (row["id"], got, row["value"])
        assert row["low"] <= row["value"] <= row["high"] and len(row["ticks"]) >= len(row["labels"]) >= 3
        x, y, w, h = row["face_box"]
        assert w > 0 and h > 0 and Image.open(tmp_path / row["image"]).size == (synth_dials.FRAME, synth_dials.FRAME)
        if markers and row["marker_tips"]:
            assert all(len(t) == 2 for t in row["marker_tips"])
        assert row["rim"] is None or len(row["rim"]) == 4


def test_a_second_scale_reads_back_in_its_own_unit(tmp_path):
    """v1.6 (--two-scale-share): the second scale's numbers sit where its values fall, so the reader's own rule on
    them gives the needle's value in the second unit (value x factor + offset), within 5% of that scale; the main
    labels still give the main value."""
    import synth_dials
    from scale_reader import read_v2
    (tmp_path / "images").mkdir()
    found = 0
    for index in range(40):
        row = synth_dials.work((index, 5, str(tmp_path), 0.0, 0.0, False, 1.0))
        p = row["points"]
        main = read_v2(tuple(p["center"]), tuple(p["tip"]), [(v, x, y) for v, _, x, y in row["labels"]])
        assert main is not None and abs(main - row["value"]) <= 0.05 * (row["high"] - row["low"])
        second = row.get("second_scale")
        if not second:
            continue
        found += 1
        lab = second["labels"]
        assert len(lab) >= 3 and second["unit"] and second["ticks"]
        want = row["value"] * second["factor"] + second["offset"]
        span = abs(lab[-1][0] - lab[0][0])
        got = read_v2(tuple(p["center"]), tuple(p["tip"]), [(v, x, y) for v, _, x, y in lab])
        assert got is not None and abs(got - want) <= 0.05 * span + 1e-6, (row["id"], got, want)
    assert found >= 8


def test_the_scale_picker_and_its_printed_numbers():
    import random

    import synth_dials
    for seed in range(40):
        s = synth_dials.pick_scale(random.Random(seed))
        assert len(s["values"]) == len(s["printed"]) >= 4 and s["values"] == sorted(s["values"])
        assert all(abs(float(t) - v) <= 0.11 * (s["values"][1] - s["values"][0]) + 0.051 for t, v in zip(s["printed"], s["values"]))
    assert synth_dials.fmt(-0.0, 1, random.Random(0)) == "0"


def test_fonts_from_a_folder_a_list_or_pillows_own(tmp_path, monkeypatch):
    import synth_dials
    with pytest.raises(SystemExit, match="no .ttf"):
        synth_dials.find_fonts(str(tmp_path))
    if synth_dials.FONTS:
        one = synth_dials.FONTS[0]
        assert synth_dials.find_fonts(one) == [one]
    font = synth_dials.load_font(None, 24)  # no font files: Pillow's built-in scalable font
    assert synth_dials.text_size(font, "100")[0] > 0
    monkeypatch.setattr(synth_dials, "FONTS", [])
    import random
    assert synth_dials.font_file(random.Random(0)) is None
    synth_dials.set_fonts(["a.ttf"])
    assert synth_dials.FONTS == ["a.ttf"]


def test_the_dial_command_line_writes_the_splits_and_appends(tmp_path, monkeypatch, capsys):
    import synth_dials
    monkeypatch.setattr(synth_dials, "Pool", multiprocessing.dummy.Pool)  # the same pool, threads in this process
    monkeypatch.setattr(synth_dials, "FONTS", synth_dials.FONTS)
    out = tmp_path / "synth"
    run(synth_dials, "--out", out, "--count", 10, "--seed", 7, "--workers", 2, "--panel-share", 0.5, "--second-needle-share", 0.5,
        "--real-markers")
    split = {s: [json.loads(line) for line in (out / f"{s}.jsonl").read_text().splitlines()] for s in ("train", "valid", "test")}
    assert [len(v) for v in split.values()] == [8, 1, 1] and split["test"][0]["id"] == "s_7_00009"
    assert all((out / r["image"]).exists() for v in split.values() for r in v)
    run(synth_dials, "--out", out, "--count", 2, "--seed", 8, "--workers", 1, "--append")
    assert len((out / "train.jsonl").read_text().splitlines()) == 9  # 8 + 80% of 2
    assert "10/10 dials drawn" in capsys.readouterr().out


def test_the_clock_command_line(tmp_path, monkeypatch):
    import synth_clocks
    monkeypatch.setattr(synth_clocks, "Pool", multiprocessing.dummy.Pool)
    out = tmp_path / "clocks"
    for profile in ("v1", "v2"):
        run(synth_clocks, "--out", out, "--count", 5, "--seed", 1, "--workers", 2, "--profile", profile)
        rows = [json.loads(line) for s in ("train", "valid", "test") for line in (out / f"{s}.jsonl").read_text().splitlines()]
        assert [r["id"] for r in rows] == [f"k_1_{i:05d}" for i in range(5)]
        for r in rows:
            h, m, s = r["time"]
            assert 0 <= h < 12 and 0 <= m < 60 and 0 <= s < 60 and set(r["points"]) >= {"center", "twelve", "hour", "minute"}
