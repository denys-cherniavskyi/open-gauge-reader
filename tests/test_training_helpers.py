"""The parts of the training scripts (training/) and of the step scripts the heads came from (reader/find_dial.py,
read_scale.py) that need no MLX: the data readers, the target maps, the scores and the old fallback's number rules. They
run on any system, MLX or not, on a tiny data tree written here (no pictures beyond a few plain ones, no model). The
training itself, which needs MLX, is tests/test_training_mlx.py (slow, a Mac only)."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import sys
import types

import numpy as np
import pytest
from conftest import write_jsonl
from PIL import Image

NAMES = ("max_end", "min_end", "center", "tip", "label_min", "label_second", "label_max")
POINTS = {"max_end": (380.0, 380.0), "min_end": (132.0, 380.0), "center": (256.0, 256.0), "tip": (256.0, 90.0),
          "label_min": (160.0, 340.0), "label_second": (120.0, 250.0), "label_max": (352.0, 340.0)}


def part(lid: str) -> str:
    """The scripts' validation split: every 10th id by its md5."""
    return "valid" if int(hashlib.md5(lid.encode()).hexdigest(), 16) % 10 == 0 else "train"


def ids_in(split: str, prefix: str, n: int = 1) -> list[str]:
    """The first n ids `prefix`0000, `prefix`0001 ... that fall in `split`."""
    out = [f"{prefix}{k:04d}" for k in range(1000) if part(f"{prefix}{k:04d}") == split]
    return out[:n]


def annotation(face_box=(56, 56, 400, 400), labels=((160, 340), (120, 250), (256, 110), (352, 340))) -> list[dict]:
    """A Meter_Reading annotation: the face plate with its keypoints [max end, min end, centre, tip] (x, y, visible) and
    a box around each printed number."""
    kp = [c for k in ("max_end", "min_end", "center", "tip") for c in (*POINTS[k], 2)]
    return ([{"category_name": "face_plate", "bbox": list(face_box), "keypoints": kp}]
            + [{"category_name": "scale-label", "bbox": [x - 8, y - 8, 16, 16]} for x, y in labels])


def picture(path, size=(512, 512), colour=(200, 200, 200)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, colour).save(path)
    return path


@pytest.fixture
def tree(tmp_path, monkeypatch):
    """A data tree as the real one, every script's ROOT pointed at it."""
    import kind_head
    import train_clock_polar
    import train_heads
    import train_numbers
    import train_reader
    import train_tipwin
    for m in (train_heads, train_numbers, train_tipwin, train_reader, kind_head, train_clock_polar):
        monkeypatch.setattr(m, "ROOT", tmp_path)
    data = tmp_path / "data"
    meter = data / "Meter_Reading" / "data"
    for split, rids in (("train", ["m1", "m2"]), ("test", ["m3"])):
        for rid in rids:
            picture(meter / f"{rid}.png")
            (meter / f"{rid}.json").write_text(json.dumps(annotation()))
        for folder in ("sft", "sft-crop"):
            write_jsonl(data / folder / f"{split}.jsonl", [{"id": rid, "image": f"images/{rid}.jpg"} for rid in rids])
    synth = [{"id": "s1", "image": "images/s1.png", "face_box": [56, 56, 400, 400], "points": POINTS,
              "labels": [[0, "0", 160, 340], [5, "5", 256, 110], [10, "10", 352, 340]]}]
    for folder in ("synth", "synth2", "synth5"):
        write_jsonl(data / folder / "train.jsonl", synth)
    return tmp_path


# ---------------------------------------------------------------- step 0: the dial box (reader/find_dial.py)


def test_face_box_corners_and_overlap(tmp_path):
    import find_dial
    picture(tmp_path / "f1.png", size=(640, 480))
    (tmp_path / "f1.json").write_text(json.dumps(annotation(face_box=(100, 40, 320, 400))))
    box, size = find_dial.face_box(tmp_path, "f1")
    assert box == [100, 40, 320, 400] and size == (640, 480)
    assert np.allclose(find_dial.corners(box, size), [[100 / 640, 40 / 480], [420 / 640, 440 / 480]])
    a = np.array([[0.0, 0.0], [2.0, 2.0]])
    assert find_dial.iou(a, a) == 1.0
    assert find_dial.iou(a, np.array([[1.0, 1.0], [3.0, 3.0]])) == pytest.approx(1 / 7)
    assert find_dial.iou(a, np.array([[5.0, 5.0], [6.0, 6.0]])) == 0.0
    assert find_dial.iou(np.zeros((2, 2)), np.zeros((2, 2))) == 0.0  # no area: no overlap, not a division by zero


# ---------------------------------------------------------------- step 1: the old fallback's three numbers (reader/read_scale.py)


def test_first_number_and_the_sign_of_the_lowest():
    import read_scale
    assert read_scale.first_number("about −1,5 bar") == -1.5
    assert read_scale.first_number("x 20 and 40") == 20.0 and read_scale.first_number("none") is None
    assert read_scale.choose_low(1.0, 0.8, 6.0) == -1.0  # -1..6: the second number 0.75 is printed 0.8
    assert read_scale.choose_low(1.0, 2.2, 6.0) == 1.0  # 1..6: the second is 2.25
    assert read_scale.choose_low(2.0, None, 10.0) == 2.0 and read_scale.choose_low(12.0, None, 10.0) == -12.0
    assert read_scale.choose_low(0.0, 2.0, 10.0) == 0.0
    assert read_scale.choose_low(12.0, 3.0, 10.0) == -12.0  # +12 is above the high end: only -12 is left


def test_read_scale_reads_three_crops_per_dial(tmp_path, monkeypatch):
    """main() with the language model stood in for: each dial's three answers in turn (low, second, high)."""
    import read_scale
    answers = iter(["0", "2", "10", "1", "0.8", "6", "none", "3", "5"])
    asked = []

    def generate(model, processor, prompt, image, **kw):
        asked.append(Image.open(image[0]).size)
        return types.SimpleNamespace(text=next(answers))

    monkeypatch.setattr(read_scale, "load", lambda name: (types.SimpleNamespace(config=None), None), raising=False)
    monkeypatch.setattr(read_scale, "apply_chat_template", lambda *a, **k: "the question", raising=False)
    monkeypatch.setattr(read_scale, "generate", generate, raising=False)
    rows = [{"id": "a", "image": "images/a.jpg", "low": 0, "high": 10}, {"id": "b", "image": "images/b.jpg", "low": -1, "high": 6},
            {"id": "c", "image": "images/c.jpg", "low": 0, "high": 5}]
    for r in rows:
        picture(tmp_path / "crop" / r["image"])
    write_jsonl(tmp_path / "crop" / "test.jsonl", rows)
    pts = [list(POINTS[k]) for k in NAMES]
    write_jsonl(tmp_path / "points" / "answers.jsonl", [{"id": r["id"], "points_px": pts} for r in rows])
    monkeypatch.setattr(sys, "argv", ["read_scale.py", "--points", str(tmp_path / "points"), "--data", str(tmp_path / "crop" / "test.jsonl"),
                                      "--out", str(tmp_path / "out")])
    read_scale.main()
    got = [json.loads(line) for line in (tmp_path / "out" / "answers.jsonl").read_text().splitlines()]
    assert [g["range"] for g in got] == [[0.0, 10.0], [-1.0, 6.0], None]
    assert got[2]["read"] == ["none", "3", "5"] and not got[2]["low_ok"] and asked == [(256, 256)] * 9
    s = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert (s["n"], s["both_ends_right"], s["low_right"], s["high_right"]) == (3, 0.6667, 0.6667, 0.6667)


# ---------------------------------------------------------------- the gauge heads' data (training/train_heads.py)


def test_meter_and_generated_rows(tree):
    import train_heads as th
    rows = th.meter_rows("train")
    assert [r["id"] for r in rows] == ["m1", "m2"] and rows[0]["frame"] == tree / "data" / "Meter_Reading" / "data" / "m1.png"
    p = rows[0]["points"]
    assert p[:4] == [POINTS[k] for k in NAMES[:4]] and len(p) == 7
    assert p[4] == (160.0, 340.0) and p[6] == (352.0, 340.0)  # the lowest and the highest printed number along the arc
    s = th.synth_rows("train")
    assert len(s) == 1 and s[0]["points"] == [POINTS[k] for k in NAMES] and s[0]["frame"] == tree / "data" / "synth" / "images" / "s1.png"
    assert th.SOURCES["synth5"]("train")[0]["frame"] == tree / "data" / "synth5" / "images" / "s1.png"
    assert th.synth2_rows("train")[0]["face_box"] == [56, 56, 400, 400]


def test_rpm_and_tip_rows_are_optional(tree):
    import train_heads as th
    assert th.rpm_rows("train") == [] and th.rpmtip_rows("train") == []
    row = {"id": "1_img.jpg", "image": "RPM-10K/images/1_img.jpg", "face_box": [0, 0, 100, 100], "points": POINTS}
    write_jsonl(tree / "data" / "RPM-10K" / "pseudo" / "train.jsonl", [row])
    write_jsonl(tree / "data" / "RPM-10K" / "pseudo" / "valid.jsonl", [row])
    assert len(th.rpm_rows("train")) == 4 and len(th.rpm_rows("valid")) == 1  # the few real photos seen 4 times in training
    write_jsonl(tree / "data" / "rpm-tips" / "train.jsonl", [{"id": "1", "image": "/x/1.jpg", "face_box": [0, 0, 9, 9], "center": [5, 5], "tip": [5, 1]}])
    (t,) = th.rpmtip_rows("train")
    assert np.isnan(t["points"][0][0]) and t["points"][2:4] == [(5, 5), (5, 1)] and t["points"][4:] == [(5, 5)] * 3


def test_hand_rows_follow_their_filters(tree, monkeypatch):
    import train_heads as th
    good = {"status": "approved", "flags": {}, "box": [10, 10, 210, 210], "points": {k: POINTS[k] for k in NAMES[:4]}}
    tr, va = ids_in("train", "o")[0], ids_in("valid", "c")[0]
    labels = {tr: good, va: {**good, "status": "corrected"},
              "r0001": good,  # RPM-10K ids are not taken here
              "o9001": {**good, "status": "skipped"}, "o9002": {**good, "flags": {"unclear": True}},
              "o9003": {**good, "box": [0, 0, 100, 100]},  # a dial under 120 px
              "o9004": {**good, "points": {"center": POINTS["center"]}}}
    (tree / "data" / "labeling").mkdir(parents=True)
    (tree / "data" / "labeling" / "labels.json").write_text(json.dumps(labels))
    rows = th.hand_rows("train")
    assert [r["id"] for r in rows] == [tr] * 4 and rows[0]["face_box"] == [10, 10, 200, 200]
    assert rows[0]["points"][:4] == [POINTS[k] for k in NAMES[:4]] and rows[0]["points"][4:] == [POINTS["center"]] * 3
    assert [r["id"] for r in th.hand_rows("valid")] == [va]
    monkeypatch.setattr(th, "HAND_TIP_ONLY", True)
    assert np.isnan(th.hand_rows("valid")[0]["points"][0][0])


def test_round_two_and_three_rows(tree, monkeypatch):
    import train_heads as th
    gauge = {"mode": "gauge", "status": "claude", "confidence": "high", "box": [0, 0, 300, 300],
             "points": {"center": [150, 150], "tip": [150, 20]}}
    g_tr, g_va = ids_in("train", "g")[0], ids_in("valid", "g")[0]
    claude = {g_tr: gauge, g_va: gauge, "x1": {**gauge, "confidence": "low"}, "x2": {**gauge, "mode": "clock"},
              "x3": {**gauge, "flags": {"not_gauge": True}}, "x4": {**gauge, "points": {"center": [1, 1]}},
              "x5": {**gauge, "box": [0, 0, 50, 50]}}
    lab2, lab3 = tree / "data" / "labeling2", tree / "data" / "labeling3"
    lab2.mkdir(parents=True)
    lab3.mkdir(parents=True)
    (lab2 / "labels_claude.json").write_text(json.dumps(claude))
    (lab2 / "labels.json").write_text(json.dumps({g_tr: {**gauge, "status": "approved", "points": {"center": [140, 150], "tip": [150, 30]}}}))
    t_tr = ids_in("train", "t")[0]
    (lab3 / "labels_claude.json").write_text(json.dumps({t_tr: gauge, g_tr: {**gauge, "mode": "clock"}}))  # round 2 wins for g_tr
    monkeypatch.setattr(th, "HAND2_REPEAT", 2)
    rows = th.hand2_rows("train")
    assert [r["id"] for r in rows] == [g_tr, t_tr] * 2
    assert rows[0]["points"][2] == (140, 150) and rows[0]["frame"] == lab2 / "site" / "img" / f"{g_tr}.jpg"  # the person's label wins
    assert rows[1]["frame"] == lab3 / "images" / f"{t_tr}.jpg" and np.isnan(rows[1]["points"][0][0])
    assert [r["id"] for r in th.hand2_rows("valid")] == [g_va]


def test_open_dataset_rows_keep_the_test_photos_out(tree, monkeypatch):
    import train_heads as th
    ds = tree / "data" / "release" / "build" / "open-gauge-keypoints"
    tr, va = ids_in("train", "p")[0], ids_in("valid", "p")[0]
    write_jsonl(ds / "labels.jsonl", [
        {"id": tr, "file_name": f"images/{tr}.jpg", "dial_box_xyxy": [10, 20, 110, 220]},
        {"id": va, "file_name": f"images/{va}.jpg", "dial_box_xyxy": [0, 0, 50, 50]},
        {"id": "q1", "file_name": "images/q1.jpg", "dial_box_xyxy": [0, 0, 50, 50], "second_pointer": True},
        {"id": "q2", "file_name": "images/q2.jpg", "dial_box_xyxy": [0, 0, 50, 50], "two_scales": True},
        {"id": "q3", "file_name": "images/q3.jpg", "dial_box_xyxy": None}])
    monkeypatch.setattr(th, "OPEN_REPEAT", 3)
    rows = th.open_rows("train")
    assert [r["id"] for r in rows] == [tr] * 3 and rows[0]["face_box"] == [10, 20, 100, 200] and len(rows[0]["points"]) == 7
    assert [r["id"] for r in th.open_rows("valid")] == [va]
    assert [r["id"] for r in th.open_rows("test")] == ["q1", "q2"]


def test_jittered_boxes_stay_near_the_box():
    import train_heads as th
    rng = random.Random(0)
    for _ in range(50):
        x, y, w, h = th.jittered([100, 100, 200, 100], rng)
        assert 0.9 * 200 <= w <= 1.12 * 200 and w / h == pytest.approx(2.0)
        assert abs(x + w / 2 - 200) <= 0.06 * 200 + 1e-9 and abs(y + h / 2 - 150) <= 0.06 * 100 + 1e-9


def test_scores_of_the_dial_and_point_heads():
    import train_heads as th
    from head_math import to_corners
    p = np.array([[0.5, 0.5, math.log(0.4)], [0.3, 0.3, math.log(0.2)]], np.float32)
    extra = [to_corners(p[0]), to_corners(np.array([0.9, 0.9, math.log(0.2)], np.float32))]  # one box right, one far off
    assert th.score(lambda f: p, None, None, extra, "dial", 4) == "IoU median 0.500, >= 0.75: 50%"
    full = th.score(lambda f: p, None, None, extra, "dial", 4, full=True)
    assert full == {"n": 2, "iou_median": 0.5, "iou_share_ge_0.5": 0.5, "iou_share_ge_0.75": 0.5, "iou_share_lt_0.3": 0.5}
    t = np.full((2, 7, 2), 0.5, np.float32)
    off = t[:, :4].copy()
    off[:, 3, 0] += 20 / 512  # the tip 20 px off, the rest exact
    assert th.score(lambda f: off, None, t, None, "points", 4).startswith("px median max_end 0.0 min_end 0.0 center 0.0 tip 20.0")
    s = th.score(lambda f: off, None, t, None, "points", 4, full=True)
    assert s["n"] == 2 and s["median_px"]["tip"] == 20.0 and s["share_within_10px"] == {"max_end": 1.0, "min_end": 1.0, "center": 1.0, "tip": 0.0}


# ---------------------------------------------------------------- the number map, needle line and tip window (train_numbers.py, train_tipwin.py)


def test_target_maps():
    import train_numbers as tn
    t = tn.target_map([(104.0, 200.0), (392.0, 72.0)])  # two numbers, each in the middle of a grid cell
    assert t.shape == (32, 32) and t.max() == pytest.approx(1.0) and t[12, 6] == pytest.approx(1.0) and t[0, 31] < 1e-6
    assert tn.target_map([]).max() == 0.0
    n = tn.needle_map((256.0, 256.0), (256.0, 64.0))
    assert n[4:17, 15:17].min() > 0.4 and n[25:, 0:5].max() < 1e-3  # the cells along the needle, none far from it
    assert tn.needle_map((256.0, 256.0), (256.0, 256.0))[16, 16] > 0.4  # a needle of no length: the pivot's cell


def test_number_and_needle_items(tree):
    import train_numbers as tn
    m = tn.meter_items("train")
    assert len(m) == 2 and m[0]["center"] == POINTS["center"] and m[0]["tip"] == POINTS["tip"] and len(m[0]["numbers"]) == 4
    (s,) = tn.SOURCES["synth"]("train")
    assert s["numbers"] == [(160, 340), (256, 110), (352, 340)] and s["center"] == (256.0, 256.0)


def test_tip_window_items(tree):
    import train_tipwin as tw
    (s,) = tw.items("synth", "train")
    assert s["face_w"] == 400 and s["tip"] == list(POINTS["tip"]) and tw.items("synth", "train", "center")[0]["tip"] == list(POINTS["center"])
    d = tw.drawn_items("train")
    assert [x["tip"] for x in d] == [POINTS["tip"]] * 2 and tw.drawn_items("test", "center")[0]["tip"] == POINTS["center"]
    runs = tree / "runs"
    write_jsonl(runs / "2026-11-23_rpm-train-read" / "answers.jsonl", [{"id": "7_img.jpg", "frame": "x", "steps": {"face_box": [0, 0, 300, 300]}}])
    write_jsonl(runs / "2026-11-24_open-read" / "answers.jsonl", [
        {"id": "o1", "frame": str(tree / "o1.jpg"), "steps": {"face_box": [0, 0, 90, 90]}},
        {"id": "c2", "frame": str(tree / "c2.jpg"), "steps": {"face_box": [0, 0, 400, 400]}}])
    ok = {"status": "approved", "points": {"tip": [1, 2], "center": [3, 4]}}
    labels = {"r7": ok, "o1": {**ok, "box": [0, 0, 200, 200]}, "c2": ok, "c3": ok,  # c3: not in a reader run
              "o4": {**ok, "status": "skipped"}, "c5": {**ok, "flags": {"unclear": True}}, "x6": ok}
    (tree / "labels.json").write_text(json.dumps(labels))
    h = tw.hand_items(tree / "labels.json", "tip")
    assert [(x["frame"], x["face_w"]) for x in h] == [(tree / "data" / "RPM-10K" / "RPM-10K" / "images" / "7_img.jpg", 300),
                                                        (tree / "o1.jpg", 200), (tree / "c2.jpg", 400)]
    assert all(x["hand"] and x["tip"] == [1, 2] for x in h)
    labels["c2"] = {**ok, "box": [0, 0, 100, 100]}  # a dial a few dozen pixels wide: left out
    (tree / "labels.json").write_text(json.dumps(labels))
    assert [x["frame"] for x in tw.hand_items(tree / "labels.json", "center", prefixes="c")] == []


# ---------------------------------------------------------------- the number reader's windows (train_reader.py)


def test_number_reader_labels_and_windows(tree):
    import train_reader as tr
    assert tr.encode_text("−12.5") == [tr.CHARS.index(c) for c in "-12.5"] + [tr.END]
    assert tr.encode_text("1234567") == [tr.CHARS.index(c) for c in "123456"] and tr.encode_text("") == [tr.END] * tr.SLOTS
    assert tr.decode(tr.encode_text("2.5")) == "2.5"
    its = tr.items("synth", "train", 2, random.Random(0))
    assert len(its) == 2 and {i["text"] for i in its} <= {"0", "5", "10"} and its[0]["face_w"] == 400
    assert len(tr.items("synth", "train", 5, random.Random(0))) == 3


def test_degrade_keeps_the_window_size():
    import train_reader as tr
    img = Image.fromarray(np.random.default_rng(0).integers(0, 256, (512, 512, 3), dtype=np.uint8))
    seen = set()
    for seed in range(40):
        out = tr.degrade(img, random.Random(seed))
        assert out.size == (512, 512) and out.mode == "RGB"
        seen.add(np.asarray(out).tobytes() == np.asarray(img).tobytes())
    assert seen == {False}  # every draw changes the window


# ---------------------------------------------------------------- the clock head's data (train_clock_polar.py)


def test_clock_rows(tree):
    import train_clock_polar as tc
    data = tree / "data"
    (data / "clocks-real").mkdir()
    with (data / "clocks-real" / "openimg_final.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, ["img_id", "hour", "minute"])
        w.writeheader()
        w.writerows([{"img_id": 1, "hour": 13, "minute": 70}, {"img_id": 2, "hour": 4, "minute": 5}])
    clock = {"mode": "clock", "status": "approved", "box": [10, 10, 110, 110],
             "points": {"center": [60, 60], "hour": [60, 40], "minute": [90, 60]}}
    lab = data / "labeling2"
    lab.mkdir()
    (lab / "labels_claude.json").write_text(json.dumps({"k1": {**clock, "status": "claude", "confidence": "high"},
                                                         "k3": {**clock, "status": "claude", "confidence": "low"}}))
    (lab / "labels.json").write_text(json.dumps({"k2": {**clock, "points": {**clock["points"], "second": [60, 100]}},
                                                  "g4": {**clock, "mode": "gauge"}, "k5": {**clock, "flags": {"time_wrong": True}}}))
    rows = tc.real_rows(lab)
    assert [r["id"] for r in rows] == ["k1", "k2"] and rows[0]["time"] == (1, 10, 0) and rows[0]["face_box"] == [10, 10, 100, 100]
    assert np.isnan(rows[0]["points"][1][0]) and rows[0]["points"][5:7] == [(60, 40), (90, 60)] and np.isnan(rows[0]["points"][7][0])
    assert rows[1]["points"][7] == (60, 100) and not rows[1]["second_hand"]
    cl = data / "labeling-clocks"
    cl.mkdir()
    entry = {"box": [0, 0, 50, 50], "center": [25, 25], "hour": [25, 15], "minute": [40, 25], "twelve": [25, 5], "second": [25, 45]}
    (cl / "labels_claude.json").write_text(json.dumps({"m2": entry, "m1": {**entry, "second": None}, "m3": {**entry, "confidence": "low"},
                                                        "m4": {**entry, "hour": None}}))
    c = tc.commons_rows(cl)
    assert [r["id"] for r in c] == ["m1", "m2"] and c[0]["frame"] == cl / "images" / "c1.jpg" and c[0]["points"][1] == (25, 5)
    assert np.isnan(c[0]["points"][2][0]) and np.isnan(c[0]["points"][7][0]) and c[1]["points"][7] == (25, 45)
    ds = data / "open-gauge-keypoints"
    base = {"clock_box_xyxy": [0, 0, 40, 40], "center_xy": [20, 20], "hour_tip_xy": [20, 10], "minute_tip_xy": [30, 20],
            "second_tip_xy": None, **{f"{m}_xy": None for m in ("twelve", "three", "six", "nine")}}
    write_jsonl(ds / "clocks.jsonl", [{**base, "id": "b", "file_name": "clocks/b.jpg", "source": "OpenImages"},
                                      {**base, "id": "a", "file_name": "clocks/a.jpg", "source": "OpenImages", "second_tip_xy": [20, 35]},
                                      {**base, "id": "z", "file_name": "clocks/z.jpg", "source": "Wikimedia Commons", "twelve_xy": [20, 2]}])
    oi, cm = tc.dataset_rows(ds)
    assert [r["id"] for r in oi] == ["a", "b"] and [r["id"] for r in cm] == ["z"] and oi[0]["time"] is None
    assert oi[0]["points"][7] == (20, 35) and cm[0]["points"][1] == (20, 2) and cm[0]["frame"] == ds / "clocks" / "z.jpg"
    assert tc.hand_angle((0, 0), (0, -1)) == pytest.approx(0.0) and tc.hand_angle((0, 0), (-1, 0)) == pytest.approx(270.0)


# ---------------------------------------------------------------- the tachometer head (kind_head.py)


def test_logistic_fit_and_auc():
    import kind_head
    rng = np.random.default_rng(0)
    y = np.array([1.0] * 10 + [0.0] * 10)
    x = rng.normal(size=(20, 3)) + y[:, None] * np.array([8.0, 0.0, 0.0])
    f = kind_head.fit(x, y)
    p = f(x)
    assert p[:10].min() > 0.5 > p[10:].max() and set(f.params) == {"mu", "sd", "w", "b"} and len(f.params["w"]) == 3
    assert kind_head.auc(p, y) == 1.0 and kind_head.auc(-p, y) == 0.0 and kind_head.auc(np.zeros(3), np.zeros(3)) == 0.0


def test_kind_head_learns_tachometers_from_titles(tree, monkeypatch):
    """main() with the encoder stood in for: a dial's features are its colour (red for the tachometers) and noise."""
    import kind_head
    rng = np.random.default_rng(1)
    monkeypatch.setattr(kind_head, "load", lambda name: (types.SimpleNamespace(vision_model=None), None), raising=False)
    monkeypatch.setattr(kind_head, "feature", lambda vision, img: np.r_[np.asarray(img, np.float32).mean((0, 1)) / 255, rng.normal(0, 0.05, 5)])
    lab = tree / "data" / "labeling"
    lab.mkdir(parents=True)
    found, reads = [], []
    for k in range(12):
        tach = k % 2 == 0
        picture(tree / "open" / f"o{k}.jpg", (64, 64), (220, 30, 30) if tach else (30, 30, 220))
        found.append({"id": f"o{k}", "title": "Rev counter of a car" if tach else "pressure gauge", "query": None})
        reads.append({"id": f"o{k}", "frame": f"open/o{k}.jpg", "steps": {"dial_box": [0, 0, 64, 64]}})
    reads.append({"id": "o99", "frame": "open/o0.jpg", "steps": {"dial_box": [0, 0, 64, 64]}})  # not among the found photos
    write_jsonl(lab / "found.jsonl", found)
    (lab / "labels.json").write_text(json.dumps({"o11": {"flags": {"not_single": True}}}))
    (lab / "near_measurebench.json").write_text(json.dumps([{"id": "o10"}]))
    write_jsonl(tree / "open-run" / "answers.jsonl", reads)
    mb = []
    for k, (kind, value, nums) in enumerate([("tachometer", 4.0, [0, 2, 4, 6, 8]), ("tachometer", 4000.0, [0, 2000, 4000]),
                                             ("voltmeter", 4.0, [0, 2, 4, 6, 8]), ("voltmeter", None, [])]):
        picture(tree / "data" / "MeasureBench" / "images" / f"q{k}.png", (64, 64), (220, 30, 30) if kind == "tachometer" else (30, 30, 220))
        mb.append({"id": f"q{k}", "kind": kind, "value": value, "numbers_read": nums, "raw": None,
                   "intervals": [[3900, 4100]] if kind == "tachometer" else [[3.9, 4.1]], "steps": {"dial_box": [0, 0, 64, 64]}})
    write_jsonl(tree / "mb-run" / "answers.jsonl", mb)
    monkeypatch.setattr(sys, "argv", ["kind_head.py", "--open-run", str(tree / "open-run"), "--mb-run", str(tree / "mb-run"), "--out", str(tree / "out")])
    kind_head.main()
    head = json.loads((tree / "out" / "tachometer.json").read_text())
    assert len(head["w"]) == 8 and head["threshold"] == 0.5
    s = json.loads((tree / "out" / "summary.json").read_text())
    assert s["open_cv_auc"] == 1.0 and s["mb_auc"] == 1.0 and s["mb_tachometers"] == 2 and s["mb_flagged_tachometers"] == 2
    assert s["mb_right_before"] == 0.5 and s["mb_right_after"] == 0.75 and (s["fixed"], s["broke"]) == (1, 0)  # 4 on a 0-8 tachometer is 4000
    assert np.load(tree / "out" / "mb_tach_prob.npy").shape == (4,)
    monkeypatch.setattr(sys, "argv", ["kind_head.py", "--open-run", str(tree / "open-run"), "--out", str(tree / "out-open")])
    kind_head.main()
    assert set(json.loads((tree / "out-open" / "summary.json").read_text())) == {"open_cv_auc", "threshold_from_open"}


def test_crop_cuts_and_enlarges_the_dial(tmp_path):
    import kind_head
    img = Image.new("RGB", (200, 100), (0, 0, 0))
    img.paste((255, 255, 255), (50, 20, 150, 80))
    img.save(tmp_path / "f.png")
    c = kind_head.crop(tmp_path / "f.png", (50, 20, 150, 80))
    assert c.size == (512, 512) and np.asarray(c).min() > 200
