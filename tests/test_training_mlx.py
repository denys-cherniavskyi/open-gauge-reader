"""The training scripts that run on MLX (training/, and the step scripts in reader/ the heads came from), end to end on
MLX's CPU, as training/train_all.sh chains them, on a tiny data tree laid out as the real one (generated dials and
clocks, a Meter_Reading-like drawn set, hand labels, reader runs). The encoder is SmolVLM's own vision architecture
(mlx-vlm's VisionModel) with two layers and random weights, so a run takes seconds and downloads nothing; the language
model's answers (the old fallback) are stood in for. Every head a script saves loads into its PyTorch twin.

Marked slow (some 25 s of the CPU, no base model): `pytest -m slow`. Skipped where MLX is not installed (any system but a
Mac with requirements.txt). Nothing here runs on the GPU."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import random
import shutil
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from conftest import ROOT, FakeOCR, write_jsonl
from PIL import Image

mx = pytest.importorskip("mlx.core")
if importlib.util.find_spec("mlx_vlm") is None:
    pytest.skip("mlx-vlm is not installed (requirements.txt)", allow_module_level=True)

pytestmark = pytest.mark.slow
W = ROOT / "weights"
NAMES = ("max_end", "min_end", "center", "tip", "label_min", "label_second", "label_max")


def run(module, *argv):
    saved = sys.argv
    sys.argv = [f"{module.__name__}.py", *map(str, argv)]
    try:
        module.main()
    finally:
        sys.argv = saved


def tiny_encoder():
    """SmolVLM-256M's vision transformer as mlx-vlm builds it (512 px, 16-px patches, 768 wide), two layers deep and
    randomly initialised: the shapes and code paths of the real encoder, none of its weights."""
    from mlx_vlm.models.idefics3.config import VisionConfig
    from mlx_vlm.models.idefics3.vision import VisionModel
    mx.random.seed(0)
    vision = VisionModel(VisionConfig(model_type="smolvlm_vision", hidden_size=768, num_attention_heads=4, patch_size=16,
                                      num_hidden_layers=2, intermediate_size=64, image_size=512))
    vision.set_dtype(mx.float32)  # bfloat16 as released is some 15x slower on the CPU
    return vision


class Answers:
    """Stands in for the language model's generate(): the old fallback reads three numbers, in turn 0, 2 and 10."""

    def __init__(self):
        self.n = 0

    def __call__(self, *a, **k):
        self.n += 1
        return types.SimpleNamespace(text=("0", "2", "10")[(self.n - 1) % 3])


# ---------------------------------------------------------------- the data tree


def annotation(row) -> list[dict]:
    """A generated dial as a Meter_Reading annotation: the face plate with its keypoints [max end, min end, centre,
    tip] and a box per printed number."""
    p = row["points"]
    kp = [c for k in ("max_end", "min_end", "center", "tip") for c in (*p[k], 2)]
    return ([{"category_name": "face_plate", "bbox": row["face_box"], "keypoints": kp}]
            + [{"category_name": "scale-label", "bbox": [x - 8, y - 8, 16, 16]} for _, _, x, y in row["labels"]])


def build_tree(root: Path) -> dict:
    import synth_clocks
    import synth_dials
    from geometry import crop_box
    data = root / "data"
    synth = data / "synth"
    (synth / "images").mkdir(parents=True)
    rows = [synth_dials.work((i, 21, str(synth), 0.3, 0.3, True)) for i in range(7)]
    split = {"train": rows[:3], "valid": rows[3:5], "test": rows[5:]}
    for name, part in split.items():
        write_jsonl(synth / f"{name}.jsonl", part)
    for other in ("synth2", "synth3"):  # the same pictures stand in for the other generated sets
        shutil.copytree(synth, data / other)
    meter = data / "Meter_Reading" / "data"
    meter.mkdir(parents=True)
    for folder in ("sft", "sft-crop"):
        (data / folder / "images").mkdir(parents=True)
    for name, part in split.items():
        sft = []
        for r in part:
            frame = Image.open(synth / r["image"]).convert("RGB")
            frame.save(meter / f"{r['id']}.png")
            (meter / f"{r['id']}.json").write_text(json.dumps(annotation(r)))
            frame.crop(crop_box(r["face_box"], frame.width, frame.height)).resize((512, 512)).save(data / "sft-crop" / "images" / f"{r['id']}.jpg")
            sft.append({"id": r["id"], "image": f"images/{r['id']}.jpg", "value": r["value"], "low": r["low"], "high": r["high"]})
        write_jsonl(data / "sft" / f"{name}.jsonl", sft)
        write_jsonl(data / "sft-crop" / f"{name}.jsonl", sft)
    # hand labels (round 1, data/labeling) and rounds 2-3 (data/labeling2, labeling3), from the same pictures
    lab = data / "labeling"
    (lab / "images").mkdir(parents=True)
    labels, found = {}, []
    for k, r in enumerate(rows):
        lid = ("o", "c")[k % 2] + f"{k:04d}"
        shutil.copy(synth / r["image"], lab / "images" / f"{lid}.jpg")
        x, y, w, h = r["face_box"]
        labels[lid] = {"status": "approved", "points": {n: r["points"][n] for n in NAMES[:4]}, "box": [x, y, x + w, y + h], "flags": {}}
        found.append({"id": lid, "title": "tachometer" if k % 2 else "pressure gauge", "query": "", "license": "CC0"})
    labels["o0099"] = {"status": "approved", "points": {}, "box": [0, 0, 50, 50], "flags": {}}  # too small: left out
    (lab / "labels.json").write_text(json.dumps(labels))
    write_jsonl(lab / "found.jsonl", found)
    (lab / "near_measurebench.json").write_text("[]")
    lab2, lab3 = data / "labeling2", data / "labeling3"
    (lab2 / "site" / "img").mkdir(parents=True)
    (lab3 / "images").mkdir(parents=True)
    g2, g3 = {}, {}
    for k, r in enumerate(rows[:4]):
        x, y, w, h = r["face_box"]
        entry = {"mode": "gauge", "status": "claude", "confidence": "high", "box": [x, y, x + w, y + h],
                 "points": {"center": r["points"]["center"], "tip": r["points"]["tip"]}}
        g2[f"g{k}"], g3[f"t{k}"] = entry, entry
        shutil.copy(synth / r["image"], lab2 / "site" / "img" / f"g{k}.jpg")
        shutil.copy(synth / r["image"], lab3 / "images" / f"t{k}.jpg")
    # the clocks: generated (data/clocks-v2), round-2 photos with the set's time, Commons labels, the open dataset's
    clocks = data / "clocks-v2"
    (clocks / "images").mkdir(parents=True)
    crows = [synth_clocks.work((i, 5, str(clocks), "v2")) for i in range(6)]
    write_jsonl(clocks / "train.jsonl", crows[:4])
    write_jsonl(clocks / "valid.jsonl", crows[4:])
    truth = []
    ds = data / "open-gauge-keypoints"
    (ds / "clocks").mkdir(parents=True)
    commons = data / "labeling-clocks"
    (commons / "images").mkdir(parents=True)
    oc, cm = [], {}
    for k, r in enumerate(crows):
        p = r["points"]
        x, y, w, h = r["face_box"]
        box = [x, y, x + w, y + h]
        g2[f"k{100 + k}"] = {"mode": "clock", "status": "approved", "box": box,
                             "points": {"center": p["center"], "hour": p["hour"], "minute": p["minute"]}}
        shutil.copy(clocks / r["image"], lab2 / "site" / "img" / f"k{100 + k}.jpg")
        truth.append({"img_id": 100 + k, "hour": r["time"][0], "minute": r["time"][1]})
        shutil.copy(clocks / r["image"], ds / "clocks" / f"x{k}.jpg")
        oc.append({"id": f"x{k}", "file_name": f"clocks/x{k}.jpg", "clock_box_xyxy": box, "center_xy": p["center"],
                   **{f"{m}_xy": (p[m] if k % 2 else None) for m in ("twelve", "three", "six", "nine")},
                   "hour_tip_xy": p["hour"], "minute_tip_xy": p["minute"], "second_tip_xy": p.get("second"),
                   "source": "OpenImages" if k < 4 else "Wikimedia Commons"})
        cm[f"m{k}"] = {"box": box, "center": p["center"], "hour": p["hour"], "minute": p["minute"], "twelve": p["twelve"]}
        shutil.copy(clocks / r["image"], commons / "images" / f"c{k}.jpg")
    (lab2 / "labels_claude.json").write_text(json.dumps(g2))
    (lab2 / "labels.json").write_text("{}")
    (lab3 / "labels_claude.json").write_text(json.dumps(g3))
    (commons / "labels_claude.json").write_text(json.dumps(cm))
    write_jsonl(ds / "clocks.jsonl", oc)
    (data / "clocks-real").mkdir()
    with (data / "clocks-real" / "openimg_final.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, ["img_id", "hour", "minute"])
        w.writeheader()
        w.writerows(truth)
    # RPM-10K: pseudo labels, tips from the readings, a reader run over its training photos
    rpm = data / "RPM-10K"
    (rpm / "RPM-10K" / "images").mkdir(parents=True)
    (rpm / "RPM-10K" / "labels").mkdir()
    (rpm / "pseudo").mkdir()
    (data / "rpm-tips").mkdir()
    pseudo, tips, run_rows, ranges = [], [], [], []
    for k, r in enumerate(rows):
        name = f"{k}_img.jpg"
        shutil.copy(synth / r["image"], rpm / "RPM-10K" / "images" / name)
        pseudo.append({"id": name, "image": f"RPM-10K/images/{name}", "face_box": r["face_box"], "points": r["points"]})
        tips.append({"id": name, "image": str(rpm / "RPM-10K" / "images" / name), "face_box": r["face_box"],
                     "center": r["points"]["center"], "tip": r["points"]["tip"]})
        x, y, w, h = r["face_box"]
        run_rows.append({"id": name, "reading": r["value"], "steps": {"dial_box": [x, y, x + w, y + h], "face_box": r["face_box"]}})
        ranges.append({"image": name, "range": f"{r['low']}-{r['high']}"})
    for name in ("train", "valid"):
        write_jsonl(rpm / "pseudo" / f"{name}.jsonl", pseudo)
        write_jsonl(data / "rpm-tips" / f"{name}.jsonl", tips)
    (rpm / "RPM-10K" / "labels" / "train.json").write_text(json.dumps(ranges))
    runs = root / "runs"
    write_jsonl(runs / "2026-11-23_rpm-train-read" / "answers.jsonl", run_rows)
    open_read = [{"id": lid, "frame": str(lab / "images" / f"{lid}.jpg"),
                  "steps": {"dial_box": [int(v) for v in labels[lid]["box"]], "face_box": rows[k]["face_box"]}}
                 for k, lid in enumerate(list(labels)[:7])]
    write_jsonl(runs / "2026-11-24_open-read" / "answers.jsonl", open_read)
    # a MeasureBench run, only to check the tachometer head
    (data / "MeasureBench" / "images").mkdir(parents=True)
    mb = []
    for k, r in enumerate(rows[:4]):
        shutil.copy(synth / r["image"], data / "MeasureBench" / "images" / f"q{k}.png")
        x, y, w, h = r["face_box"]
        mb.append({"id": f"q{k}", "kind": "tachometer" if k % 2 else "voltmeter", "value": 4.0, "numbers_read": [0, 2, 4, 6, 8],
                   "raw": {"multiplier": 1.0}, "intervals": [[3900, 4100]], "steps": {"dial_box": [int(x), int(y), int(x + w), int(y + h)]}})
    write_jsonl(runs / "mb" / "answers.jsonl", mb)
    # teacher windows for the number reader (build_reader_windows.py's output)
    win = [{"frame": str(synth / r["image"]), "x": x, "y": y, "face_w": r["face_box"][2], "text": t, "source": "open", "photo": r["id"]}
           for r in rows for _, t, x, y in r["labels"][:2]]
    write_jsonl(root / "reader-windows" / "train.jsonl", win)
    write_jsonl(root / "reader-windows" / "valid.jsonl", win[:3])
    return {"root": root, "rows": rows, "labels": lab / "labels.json"}


MODULES = ["train_heads", "train_numbers", "train_tipwin", "train_reader", "train_fraction", "train_tail", "kind_head",
           "train_clock_polar", "keypoints", "find_dial", "find_dial_center", "full_pipeline", "read_scale"]


@pytest.fixture(scope="module", autouse=True)
def on_the_cpu():
    """MLX on its CPU for every test here, set before any training module is imported; the device it had is put back."""
    before = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(before)


@pytest.fixture(scope="module")
def tree(tmp_path_factory, on_the_cpu):
    """The training modules, the data tree, and each script's ROOT and model loader pointed at the tree and the tiny
    encoder."""
    import importlib

    import mlx_vlm
    mods = {name: importlib.import_module(name) for name in MODULES}
    info = build_tree(tmp_path_factory.mktemp("tree"))
    model = types.SimpleNamespace(vision_model=tiny_encoder(), config=None)
    load = lambda *a, **k: (model, None)  # noqa: E731
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(mlx_vlm, "load", load)
        for m in mods.values():
            if hasattr(m, "ROOT"):
                mp.setattr(m, "ROOT", info["root"])
            if hasattr(m, "load"):
                mp.setattr(m, "load", load)
        mp.setattr(mods["train_fraction"], "RPM_RUN", info["root"] / "runs" / "2026-11-23_rpm-train-read")
        for m in (mods["full_pipeline"], mods["read_scale"]):
            mp.setattr(m, "generate", Answers())
            mp.setattr(m, "apply_chat_template", lambda *a, **k: "the question")
        mp.setattr(mods["full_pipeline"], "run_ocr", FakeOCR())
        yield {**info, **mods}


def torch_head(cls, path, **kw):
    """A head the MLX script saved, loaded into its PyTorch twin (torch_heads.py), as the reader does on any system."""
    pytest.importorskip("torch")
    import torch_heads
    head = getattr(torch_heads, cls)(**kw)
    head.load_weights(str(path))
    return head


def test_the_gauge_heads_in_train_all_order(tree, tmp_path):
    th = tree["train_heads"]
    out = tmp_path / "train"
    run(th, "--what", "dial", "--sources", "meter", "synth", "--epochs", 1, "--limit", 3, "--out", out / "dial")
    s = json.loads((out / "dial" / "summary.json").read_text())
    assert s["train_frames"] == 6 and set(s["by_source"]) == {"meter", "synth"} and "iou_median" in s["by_source"]["meter"]["dial"]
    torch_head("CenterSize", out / "dial" / "dial.safetensors")
    run(th, "--what", "points", "--sources", "meter", "synth", "synth2", "synth3", "rpm", "hand", "hand2", "rpmtip",
        "--epochs", 1, "--limit", 3, "--out", out / "points")
    s = json.loads((out / "points" / "summary.json").read_text())
    assert s["train_frames"] >= 6 * 3 and {"points4", "points7"} <= set(s["by_source"]["meter"])  # and, since v1.5, "points4 valid", ...
    torch_head("Head", out / "points" / "points4.safetensors", points=4)
    torch_head("Head", out / "points" / "points7.safetensors", points=7)
    run(th, "--what", "points", "--only4", "--hand-tip-only", "--sources", "meter", "synth", "hand", "--init",
        out / "points" / "points4.safetensors", "--lr", 2e-4, "--epochs", 1, "--limit", 3, "--out", out / "points4-hand")
    assert (out / "points4-hand" / "points4.safetensors").exists() and not (out / "points4-hand" / "points7.safetensors").exists()
    assert th.HAND_TIP_ONLY
    th.HAND_TIP_ONLY = False
    rows = th.hand_rows("train") + th.hand_rows("valid")
    assert {r["id"] for r in rows} == {lid for lid in json.loads(tree["labels"].read_text()) if lid != "o0099"}

    tn = tree["train_numbers"]
    run(tn, "--sources", "meter", "synth", "synth2", "--epochs", 1, "--limit", 3, "--out", out / "numbers")
    s = json.loads((out / "numbers" / "summary.json").read_text())
    assert set(s["numbers_test"]) == set(s["needle_test"]) == {"meter", "synth", "synth2"}
    torch_head("NumberMap", out / "numbers" / "numbers.safetensors")
    torch_head("NumberMap", out / "numbers" / "needle.safetensors")
    tw = tree["train_tipwin"]
    run(tw, "--epochs", 1, "--limit", 4, "--drawn", "--hand", tree["labels"], "--hand-repeat", 1, "--stay", 0.5, "--out", out / "tipwin")
    s = json.loads((out / "tipwin" / "summary.json").read_text())
    assert s["point"] == "tip" and s["drawn"] and s["hand"]
    torch_head("NumberMap", out / "tipwin" / "tipwin.safetensors")
    run(tw, "--epochs", 1, "--limit", 2, "--point", "center", "--side", 0.25, "--init", out / "tipwin" / "tipwin.safetensors",
        "--out", out / "pivot")
    assert (out / "pivot" / "pivotwin_fine.safetensors").exists()


def test_target_maps_peak_on_the_numbers_and_the_needle():
    import train_numbers
    from head_math import peaks
    t = train_numbers.target_map([(104.0, 200.0), (392.0, 72.0)])  # two numbers, each in the middle of a grid cell
    assert t.shape == (32, 32) and t.max() <= 1.0
    found = sorted((round(x), round(y)) for x, y, _ in peaks(t, 0.5))
    assert found == [(104, 200), (392, 72)]
    n = train_numbers.needle_map((256.0, 256.0), (256.0, 64.0))
    assert n[4:17, 15:17].min() > 0.4 and n[25:, 0:5].max() < 1e-3  # the cells along the needle, none far from it


def test_the_number_reader_and_the_tachometer_head(tree, tmp_path):
    tr = tree["train_reader"]
    run(tr, "--epochs", 1, "--limit", 6, "--real", tree["root"] / "reader-windows", "--real-repeat", 1, "--aug", 1.0, "--out", tmp_path / "reader")
    s = json.loads((tmp_path / "reader" / "summary.json").read_text())
    assert s["train_windows"] == 6 and 0 <= s["test_whole_number_right"] <= 1 and s["real_valid_windows"] == 3
    torch_head("NumberReader", tmp_path / "reader" / "reader.safetensors")
    assert tr.encode_text("−12.5") == [tr.CHARS.index(c) for c in "-12.5"] + [tr.END] * (tr.SLOTS - 5)
    kh = tree["kind_head"]
    run(kh, "--open-run", tree["root"] / "runs" / "2026-11-24_open-read", "--mb-run", tree["root"] / "runs" / "mb", "--out", tmp_path / "tach")
    head = json.loads((tmp_path / "tach" / "tachometer.json").read_text())
    assert len(head["mu"]) == len(head["w"]) == 2 * 768 and head["threshold"] == 0.5
    s = json.loads((tmp_path / "tach" / "summary.json").read_text())
    assert s["mb_tachometers"] == 2 and s["mb_flagged"] <= 4 and 0 <= s["mb_right_after"] <= 1
    run(kh, "--open-run", tree["root"] / "runs" / "2026-11-24_open-read", "--out", tmp_path / "tach-open")
    assert set(json.loads((tmp_path / "tach-open" / "summary.json").read_text())) == {"open_cv_auc", "threshold_from_open"}


def test_the_clock_head_on_generated_and_labelled_clocks(tree, tmp_path):
    tc = tree["train_clock_polar"]
    data = tree["root"] / "data"
    run(tc, "--data", data / "clocks-v2", "--train", 4, "--valid", 2, "--epochs", 2, "--dataset", data / "open-gauge-keypoints",
        "--real-valid", 1, "--real-repeat", 1, "--cpu", "--out", tmp_path / "clock")
    s = json.loads((tmp_path / "clock" / "summary.json").read_text())
    assert s["train"] == 4 + 3 + 2 and s["real_held_out"] == 1 and len(s["history"]) == 2 and not s["fake_features"]
    assert "real held out" in s["history"][0] and s["history"][0]["real held out"]["time_hour_and_minute"] is None  # no times given
    head = torch_head("PolarHead", tmp_path / "clock" / "clock_polar.safetensors")
    assert not head.roles
    run(tc, "--data", data / "clocks-v2", "--train", 4, "--valid", 2, "--epochs", 1, "--real", data / "labeling2", "--real-valid", 2,
        "--commons", data / "labeling-clocks", "--roles", "--fake-features", "--cpu", "--out", tmp_path / "roles")
    s = json.loads((tmp_path / "roles" / "summary.json").read_text())
    assert s["fake_features"] and s["real_held_out"] == 2 and s["history"][0]["real held out"]["time_hour_and_minute"] is not None
    assert torch_head("PolarHead", tmp_path / "roles" / "clock_polar.safetensors", roles=True).roles
    run(tc, "--data", data / "clocks-v2", "--train", 2, "--valid", 2, "--epochs", 1, "--pixels", "--cpu", "--out", tmp_path / "pixels")
    assert json.loads((tmp_path / "pixels" / "summary.json").read_text())["pixels"]


def test_clock_targets_and_measure_on_exact_outputs():
    import train_clock_polar as tc
    from clock_math import angles_of
    ah, am, as_ = angles_of(4, 40, 10)
    c = np.array([0.5, 0.5])
    tips = [c + r * np.array([np.sin(np.radians(a)), -np.cos(np.radians(a))]) for a, r in ((ah, 0.2), (am, 0.35), (as_, 0.4))]
    marks = [c + 0.45 * np.array([np.sin(np.radians(a)), -np.cos(np.radians(a))]) for a in (0, 90, 180, 270)]
    pts = np.array([[c, *marks, *tips]], np.float32)
    p5, bumps, lens, mask, roles = tc.targets(pts)
    assert p5.shape == (1, 5, 2) and bumps.shape == (1, 360) and set(np.unique(roles)) == {-1, 0, 1, 2}
    assert lens[0, round(am) % 360] == pytest.approx(0.35, abs=1e-6) and mask.sum() == (lens > 0).sum() >= 3 * 6
    logits = (16 * bumps - 8).astype(np.float32)  # one clear peak on each hand

    def head(feats):  # a head that answers exactly: the true points, a peak on each hand, the true lengths
        return mx.array(p5), mx.array(logits), mx.array(lens)

    m = tc.measure(head, None, pts, [{"time": (4, 40, 10), "second_hand": True}])
    assert m["hand_found"] == {"hour": 1.0, "minute": 1.0, "second": 1.0} and m["false_peaks_per_clock"] == 0
    assert m["time_hour_and_minute"] == 1.0 and m["time_with_second (clocks with one)"] == 1.0
    assert tc.hand_angle((0, 0), (1, 0)) == pytest.approx(90.0)


def test_the_share_head_and_the_trained_encoder_tail(tree, tmp_path):
    tf = tree["train_fraction"]
    run(tf, "--sources", "meter", "synth", "synth2", "rpm", "--epochs", 1, "--limit", 3, "--out", tmp_path / "fraction")
    s = json.loads((tmp_path / "fraction" / "summary.json").read_text())
    assert set(s["test"]) >= {"meter", "synth", "synth2"} and all(0 <= v["median"] <= 1 for v in s["test"].values())
    assert tf.share(5, 0, 10) == 0.5 and tf.share(20, 0, 10) == 1.0 and tf.share(1, 2, 2) is None
    tt = tree["train_tail"]
    run(tt, "--k", 1, "--sources", "meter", "synth", "hand", "hand2", "--limit", 2, "--epochs", 1, "--batch", 1,
        "--init", W / "points4.safetensors", "--augment", 1.0, "--out", tmp_path / "tail")
    log = json.loads((tmp_path / "tail" / "log.json").read_text())
    assert log["k"] == 1 and [e["epoch"] for e in log["log"]] == [0, 1] and (tmp_path / "tail" / "tail.safetensors").exists()
    tt.PHOTOMETRIC = False
    im, q = tt.distort(Image.new("RGB", (512, 512), (90, 90, 90)), np.array([[0.5, 0.5], [0.0, 0.0], [np.nan, np.nan]], np.float32),
                       random.Random(1))
    tt.PHOTOMETRIC = True
    assert im.size == (512, 512) and q.shape == (3, 2) and np.isnan(q[2]).all() and 0.3 < q[0, 0] < 0.7


def test_the_step_scripts_the_heads_came_from(tree, tmp_path):
    """reader/keypoints.py, find_dial.py, find_dial_center.py (steps 0, 2-3 on the drawn set), read_scale.py (step 1 by
    the language model) and full_pipeline.py (the old whole reader, which train_all.sh runs for the router)."""
    data = tree["root"] / "data"
    common = ["--data", data / "sft-crop", "--source", data / "Meter_Reading" / "data", "--epochs", 1]
    kp = tree["keypoints"]
    run(kp, *common, "--out", tmp_path / "kp")
    run(kp, *common, "--head", tmp_path / "kp" / "head.safetensors", "--out", tmp_path / "kp-again")
    answers = [json.loads(line) for line in (tmp_path / "kp" / "answers.jsonl").read_text().splitlines()]
    assert len(answers) == 2 and all(len(a["points_px"]) == 7 for a in answers)
    fd = tree["find_dial"]
    run(fd, *common, "--out", tmp_path / "corners")
    run(fd, *common, "--head", tmp_path / "corners" / "head.safetensors", "--out", tmp_path / "corners-again")
    assert json.loads((tmp_path / "corners-again" / "summary.json").read_text())["n"] == 2
    assert fd.iou(np.array([[0, 0], [2, 2]]), np.array([[1, 1], [3, 3]])) == pytest.approx(1 / 7)
    fc = tree["find_dial_center"]
    run(fc, *common, "--out", tmp_path / "center")
    assert (tmp_path / "center" / "head.safetensors").exists()
    torch_head("CenterSize", tmp_path / "center" / "head.safetensors")
    rs = tree["read_scale"]
    run(rs, "--points", tmp_path / "kp", "--data", data / "sft-crop" / "test.jsonl", "--out", tmp_path / "scale")
    s = json.loads((tmp_path / "scale" / "summary.json").read_text())
    assert s["n"] == 2 and 0 <= s["both_ends_right"] <= 1
    assert rs.first_number("about -1,5 bar") == -1.5 and rs.first_number("none") is None
    assert rs.choose_low(1.0, 0.0, 9.0) == -1.0 and rs.choose_low(0.0, 2.0, 10.0) == 0.0
    fp = tree["full_pipeline"]
    heads = ["--dial", W / "dial.safetensors", "--points4", W / "points4.safetensors", "--points7", W / "points7.safetensors"]
    sft = ["--data", data / "sft" / "test.jsonl", "--source", data / "Meter_Reading" / "data"]
    run(fp, *heads, *sft, "--out", tmp_path / "fp")
    rows = [json.loads(line) for line in (tmp_path / "fp" / "answers.jsonl").read_text().splitlines()]
    assert [r["scale_path"] for r in rows] == ["ocr->vlm fallback"] * 2 and all(r["pred"] is not None for r in rows)
    run(fp, *heads, *sft, "--scale", "vlm", "--scale-rules", "v1", "--limit", 1, "--out", tmp_path / "fp-vlm")
    s = json.loads((tmp_path / "fp-vlm" / "summary.json").read_text())
    assert s["scale"] == "vlm" and s["scale_paths"] == {"vlm": 1}


def test_hand_and_round_two_rows_follow_their_filters(tree):
    th = tree["train_heads"]
    th.HAND2_REPEAT = 1
    rows = th.hand2_rows("train") + th.hand2_rows("valid")
    th.HAND2_REPEAT = 4
    ids = {r["id"] for r in rows}
    assert ids == {"g0", "g1", "g2", "g3", "t0", "t1", "t2", "t3"}  # gauges only: the clocks in labeling2 are not taken
    assert all(np.isnan(r["points"][0][0]) and not np.isnan(r["points"][2][0]) for r in rows)  # scale ends unknown
    part = lambda lid: "valid" if int(hashlib.md5(lid.encode()).hexdigest(), 16) % 10 == 0 else "train"  # noqa: E731
    assert {r["id"] for r in th.hand2_rows("valid")} == {i for i in ids if part(i) == "valid"}
