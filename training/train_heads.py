"""Train the reader's heads on a mix of data: the drawn gauge set
(Meter_Reading) and the generated dials (synth_dials.py).

  --what dial     step 0: dial centre and size on the whole frame
  --what points   the two point heads on the cut-out dial: 4 points
                  (max_end, min_end, center, tip) and 7 points (+ low, second
                  and high printed numbers), trained on the same features

Same heads, same frozen SigLIP features and soft-argmax as before
(find_dial_center.py, keypoints.py); only the data changes. The cut-outs for
training are shifted and resized a little at random (the reader cuts by the
box step 0 finds, which is never exact); validation and test cut-outs use the
true box.

Reported separately on each source's test split: box overlap for step 0,
point error in pixels of the 512 px cut-out for the point heads.

usage: train_heads.py --what dial|points --sources meter synth --out runs/<name>
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "reader"))  # the reader's modules

import argparse
import importlib.util
import json
import random
import time
from pathlib import Path

import numpy as np
from find_dial import iou
from geometry import arc_position
from full_pipeline import encode
from head_math import NAMES, to_corners
from PIL import Image
from prepare import crop_box

if importlib.util.find_spec("mlx"):  # training needs MLX; without it (the Linux CI) the data and scoring helpers still import
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from find_dial_center import CenterSize, target
    from keypoints import Head
    from mlx_vlm import load

ROOT = Path(__file__).resolve().parent.parent


def meter_rows(split: str) -> list[dict]:
    source = ROOT / "data" / "Meter_Reading" / "data"
    ids = [json.loads(l)["id"] for l in (ROOT / "data" / "sft-crop" / f"{split}.jsonl").read_text().splitlines() if l.strip()]
    rows = []
    for rid in ids:
        annotation = json.loads((source / f"{rid}.json").read_text())
        face = next(o for o in annotation if o["category_name"] == "face_plate")
        kp = face["keypoints"]
        max_end, min_end, center, tip = [(float(kp[i]), float(kp[i + 1])) for i in range(0, 12, 3)]
        labels = []
        for o in annotation:
            if o["category_name"] == "scale-label":
                x, y, w, h = o["bbox"]
                labels.append((x + w / 2, y + h / 2))
        labels.sort(key=lambda q: arc_position(q, center, min_end, max_end))
        points = [max_end, min_end, center, tip, labels[0], labels[1], labels[-1]]
        rows.append({"id": rid, "frame": source / f"{rid}.png", "face_box": face["bbox"], "points": points})
    return rows


def synth_rows(split: str) -> list[dict]:
    base = ROOT / "data" / "synth"
    rows = []
    for l in (base / f"{split}.jsonl").read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            rows.append({"id": r["id"], "frame": base / r["image"], "face_box": r["face_box"],
                         "points": [tuple(r["points"][k]) for k in NAMES]})
    return rows


def rpm_rows(split: str) -> list[dict]:
    """Pseudo-labelled real photos (pseudo_labels.py); no test split."""
    base = ROOT / "data" / "RPM-10K"
    path = base / "pseudo" / f"{split}.jsonl"
    if not path.exists():
        return []
    rows = []
    for l in path.read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            rows.append({"id": r["id"], "frame": base / r["image"], "face_box": r["face_box"],
                         "points": [tuple(r["points"][k]) for k in NAMES]})
    # Only a few hundred real photos next to ~4 400 drawn ones: in training each
    # is seen 4 times (the random shifts of the cut-out differ each time).
    return rows * 4 if split == "train" else rows


def synth2_rows(split: str, name: str = "synth2") -> list[dict]:
    base = ROOT / "data" / name
    rows = []
    for l in (base / f"{split}.jsonl").read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            rows.append({"id": r["id"], "frame": base / r["image"], "face_box": r["face_box"],
                         "points": [tuple(r["points"][k]) for k in NAMES]})
    return rows


# --hand-tip-only: hand labels teach only the pivot and the tip; their scale
# ends become NaN and drop out of the loss (with ~170 photos the scale
# ends broke the head - many quick "approved" ends, short or reversed sweeps).
HAND_TIP_ONLY = False
# --hand2-repeat: training windows per round-2/3 hand-labelled photo (each with its own
# random cut-out shift). 4 by default; more gives the few real photos more weight next to
# thousands of drawn dials (50 photos x4 did not move MeasureBench: 218 -> 214 of 546).
HAND2_REPEAT = 4


def hand_rows(split: str) -> list[dict]:
    """Open photos (Commons, Openverse) labelled by hand: 4 points and
    the dial box. Not "not a gauge", not "hard to see", dials 120 px and up;
    two scales kept. Every 10th photo (by id hash) is validation; no test
    (MeasureBench, RPM-10K and the drawn set are the checks). Each training
    photo is seen 4 times with its own random cut-out shift."""
    import hashlib
    base = ROOT / "data" / "labeling"
    # v1.2: labels_v12.json, where present, is round 1 as the dataset v1.2 has it (the rows v1.2 removed left out); a
    # labels.json made from the dataset by dataset_to_labeling.py is that already
    v12 = base / "labels_v12.json"
    labels = json.loads((v12 if v12.exists() else base / "labels.json").read_text())
    rows = []
    for lid, lab in labels.items():
        f = lab.get("flags") or {}
        if lid[0] not in "co" or lab.get("status") not in ("approved", "corrected") or f.get("not_single") or f.get("unclear"):
            continue
        box = lab.get("box")
        if not box or box[2] - box[0] < 120 or not all(k in lab["points"] for k in NAMES[:4]):
            continue
        part = "valid" if int(hashlib.md5(lid.encode()).hexdigest(), 16) % 10 == 0 else "train"
        if part != split:
            continue
        rows.append({"id": lid, "frame": base / "images" / f"{lid}.jpg", "face_box": [box[0], box[1], box[2] - box[0], box[3] - box[1]],
                     # 4 points by hand; the 3 number places are not labelled (padding,
                     # used only by the 7-point head, which --only4 skips)
                     "points": ([(float("nan"), float("nan"))] * 2 if HAND_TIP_ONLY else [tuple(lab["points"][k]) for k in NAMES[:2]])
                     + [tuple(lab["points"][k]) for k in NAMES[2:4]] + [tuple(lab["points"]["center"])] * 3})
    return rows * 4 if split == "train" else rows


def hand2_rows(split: str) -> list[dict]:
    """Round-2 open photos (data/labeling2): pivot and main-needle tip by hand -
    the person's labels.json, plus labels_claude.json (Claude by eye) for photos
    the person has not labelled. Scale ends are not labelled there, so they are NaN.
    Same filters, split and repeats as hand_rows."""
    import hashlib
    base = ROOT / "data" / "labeling2"
    labels, frames = {}, {}
    for name in ("labels_claude.json", "labels.json"):  # the person's label wins over Claude's
        if (base / name).exists():
            labels.update(json.loads((base / name).read_text()))
    frames = {k: base / "site" / "img" / f"{k}.jpg" for k in labels}
    r3 = ROOT / "data" / "labeling3"  # round 3 (Commons categories, Claude's labels only)
    if (r3 / "labels_claude.json").exists():
        for k, v in json.loads((r3 / "labels_claude.json").read_text()).items():
            labels.setdefault(k, v)
            frames.setdefault(k, r3 / "images" / f"{k}.jpg")
    rows, nan = [], (float("nan"), float("nan"))
    for lid, lab in labels.items():
        f = lab.get("flags") or {}
        if lab.get("mode") != "gauge" or lab.get("status") not in ("approved", "corrected", "claude") or f.get("not_gauge") or f.get("unclear"):
            continue
        if lab.get("status") == "claude" and lab.get("confidence") == "low":  # hidden pivot or unsure end
            continue
        box, p = lab.get("box"), lab.get("points") or {}
        if not box or box[2] - box[0] < 120 or not p.get("center") or not p.get("tip"):
            continue
        part = "valid" if int(hashlib.md5(lid.encode()).hexdigest(), 16) % 10 == 0 else "train"
        if part != split:
            continue
        rows.append({"id": lid, "frame": frames[lid], "face_box": [box[0], box[1], box[2] - box[0], box[3] - box[1]],
                     "points": [nan, nan, tuple(p["center"]), tuple(p["tip"])] + [tuple(p["center"])] * 3})
    return rows * HAND2_REPEAT if split == "train" else rows


def rpmtip_rows(split: str) -> list[dict]:
    """RPM-10K training photos with the tip taken from the set's reading
    (rpm_tip_labels.py) - research only. Pivot and tip; scale ends NaN."""
    path = ROOT / "data" / "rpm-tips" / f"{split}.jsonl"
    if not path.exists():
        return []
    rows = []
    for l in path.read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            nan = (float("nan"), float("nan"))
            rows.append({"id": r["id"], "frame": Path(r["image"]), "face_box": r["face_box"],
                         "points": [nan, nan, tuple(r["center"]), tuple(r["tip"])] + [tuple(r["center"])] * 3})
    return rows


OPEN_REPEAT = 2


def open_rows(split: str) -> list[dict]:
    """The open dataset's real photos with a labelled dial box (Open Analog Gauge Keypoints v1.1), for the dial head
    (v1.5: the released one saw only Meter_Reading and generated dials, and on the 112 development photos its box is
    off - IoU under 0.5 - on 40). Every 10th photo by id hash is validation; the 112 photos flagged second_pointer or
    two_scales are the test and never train. Points are not used (NaN)."""
    import hashlib
    ds = ROOT / "data" / "open-gauge-keypoints"  # where training/README.md step 1c downloads it
    ds = ds if ds.exists() else ROOT / "data" / "release" / "build" / "open-gauge-keypoints"
    nan = (float("nan"), float("nan"))
    rows = []
    for line in (ds / "labels.jsonl").read_text().splitlines():
        r = json.loads(line)
        b = r.get("dial_box_xyxy")
        if not b:
            continue
        if r.get("second_pointer") or r.get("two_scales"):
            part = "test"
        else:
            part = "valid" if int(hashlib.md5(r["id"].encode()).hexdigest(), 16) % 10 == 0 else "train"
        if part != split:
            continue
        rows.append({"id": r["id"], "frame": ds / r["file_name"], "face_box": [b[0], b[1], b[2] - b[0], b[3] - b[1]], "points": [nan] * 7})
    return rows * OPEN_REPEAT if split == "train" else rows


FUEL_REPEAT = 8


FUEL_V15_LAST = 206  # fq000-fq206: the photos of v1.5; fq207 on were found on 01.12 (v1.6)


def fuel_split() -> dict[str, str]:
    """The fuel gauges the helpers labelled with a reading (data/labeling-fuel/labels_claude.json, not `not_fuel`),
    split once (30.11, before any training): ids sorted, shuffled with seed 30; the first 20 are the test, the next 10
    the validation, the rest train. v1.6 (01.12, before any training on them): the photos found later (fq207 on) are
    split apart so that the v1.5 split stays as it was: sorted, shuffled with seed 31, the first quarter "test2", the
    rest train."""
    labels = json.loads((ROOT / "data" / "labeling-fuel" / "labels_claude.json").read_text())
    usable = sorted(k for k, v in labels.items() if not (v.get("flags") or {}).get("not_fuel") and v.get("reading") is not None)
    ids = [k for k in usable if int(k[2:]) <= FUEL_V15_LAST]
    random.Random(30).shuffle(ids)
    out = {k: ("test" if i < 20 else "valid" if i < 30 else "train") for i, k in enumerate(ids)}
    new = [k for k in usable if int(k[2:]) > FUEL_V15_LAST]
    random.Random(31).shuffle(new)
    out.update({k: ("test2" if i < len(new) // 4 else "train") for i, k in enumerate(new)})
    return out


def fuel_rows(split: str) -> list[dict]:
    """Fuel gauges (v1.5): the helpers' box, and as the 4 points F (max_end), E (min_end),
    the pivot and the tip; a point they did not mark is NaN (not taught). Each training photo is seen FUEL_REPEAT times,
    the point head's cut-outs each with their own random shift."""
    base = ROOT / "data" / "labeling-fuel"
    labels = json.loads((base / "labels_claude.json").read_text())
    nan = (float("nan"), float("nan"))
    rows = []
    for fid, part in fuel_split().items():
        if part != split:
            continue
        v = labels[fid]
        b = v["box"]
        pts = [tuple(v[m]) if v.get(m) else nan for m in ("full", "empty", "pivot", "tip")]
        rows.append({"id": fid, "frame": base / "task" / f"{fid}.jpg", "face_box": [b[0], b[1], b[2] - b[0], b[3] - b[1]],
                     "points": pts + [nan] * 3})
    return rows * FUEL_REPEAT if split == "train" else rows


SOURCES = {
    "meter": meter_rows,
    "synth": synth_rows,
    "synth2": synth2_rows,
    # realistic set-point and drag pointers (synth_dials.py --real-markers), the main needle labelled
    "synth3": lambda split: synth2_rows(split, "synth3"),
    "synth4": lambda split: synth2_rows(split, "synth4"),
    "synth5": lambda split: synth2_rows(split, "synth5"),
    "synth6": lambda split: synth2_rows(split, "synth6"),
    "rpm": rpm_rows,
    "hand": hand_rows,
    "hand2": hand2_rows,
    "rpmtip": rpmtip_rows,
    "open": open_rows,
    "fuel": fuel_rows,
}


def jittered(box, rng: random.Random):
    x, y, w, h = box
    s = rng.uniform(0.9, 1.12)
    cx, cy = x + w / 2 + rng.uniform(-0.06, 0.06) * w, y + h / 2 + rng.uniform(-0.06, 0.06) * h
    return [cx - w * s / 2, cy - h * s / 2, w * s, h * s]


def encode_all(vision, rows, what: str, jitter: bool, tag: str):
    rng = random.Random(0)
    feats, targets, extra = [], [], []
    start = time.time()
    for n, r in enumerate(rows, 1):
        frame = Image.open(r["frame"]).convert("RGB")
        face_box, pts = list(r["face_box"]), list(r["points"])
        if frame.width != frame.height:
            # As the reader does (letterbox): pad to a square with the mean colour.
            side = max(frame.size)
            ox, oy = (side - frame.width) // 2, (side - frame.height) // 2
            mean = tuple(int(v) for v in np.asarray(frame).reshape(-1, 3).mean(0))
            square = Image.new("RGB", (side, side), mean)
            square.paste(frame, (ox, oy))
            frame = square
            face_box = [face_box[0] + ox, face_box[1] + oy, face_box[2], face_box[3]]
            pts = [(x + ox, y + oy) for x, y in pts]
        w, h = frame.size
        if what == "dial":
            image = frame
            targets.append(target(face_box, (w, h)))
            x, y, bw, bh = face_box
            extra.append(np.array([[x / w, y / h], [(x + bw) / w, (y + bh) / h]], dtype=np.float32))
        else:
            left, top, right, _ = crop_box(jittered(face_box, rng) if jitter else face_box, w, h)
            side = right - left
            image = frame.crop((left, top, right, top + side)).resize((512, 512), Image.LANCZOS)
            targets.append(np.array([[(x - left) / side, (y - top) / side] for x, y in pts], dtype=np.float32))
        f = encode(vision, image)[0]
        mx.eval(f)
        feats.append(f)
        if n % 250 == 0 or n == len(rows):
            print(f"features {tag}: {n}/{len(rows)}  ({time.time() - start:.0f} s)", flush=True)
    return mx.stack(feats), mx.array(np.stack(targets)), extra


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=("dial", "points"), required=True)
    ap.add_argument("--sources", nargs="+", default=["meter", "synth"])
    ap.add_argument("--model", default="mlx-community/SmolVLM-256M-Instruct-bf16")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--limit", type=int, default=0, help="frames per source and split, for a quick check")
    ap.add_argument("--only4", action="store_true", help="train the 4-point head only (hand labels have no number places)")
    ap.add_argument("--hand-tip-only", action="store_true", help="hand labels teach only the pivot and the tip")
    ap.add_argument("--init", help="start the 4-point head from these weights (fine-tune) instead of from scratch")
    ap.add_argument("--hand2-repeat", type=int, default=4, help="training windows per round-2/3 hand-labelled photo")
    ap.add_argument("--open-repeat", type=int, default=2, help="copies of each open-dataset training photo (dial head)")
    ap.add_argument("--fuel-repeat", type=int, default=8, help="copies of each fuel-gauge training photo")
    args = ap.parse_args()
    global HAND_TIP_ONLY, HAND2_REPEAT, OPEN_REPEAT, FUEL_REPEAT
    FUEL_REPEAT = args.fuel_repeat
    HAND_TIP_ONLY = args.hand_tip_only
    HAND2_REPEAT = args.hand2_repeat
    OPEN_REPEAT = args.open_repeat
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    model, _ = load(args.model)
    vision = model.vision_model
    data = {}
    for split in ("train", "valid", "test"):
        for src in args.sources:
            rows = SOURCES[src](split)
            rows = rows[: args.limit] if args.limit else rows
            if not rows:
                continue
            data[(split, src)] = (rows, *encode_all(vision, rows, args.what, jitter=(split == "train" and args.what == "points"), tag=f"{split}/{src}"))
    del model

    train_f = mx.concatenate([data[("train", s)][1] for s in args.sources if ("train", s) in data])
    train_t = mx.concatenate([data[("train", s)][2] for s in args.sources if ("train", s) in data])
    mx.eval(train_f, train_t)
    # Keep one copy of the training features: ~1.5 MB per frame, 4 500 frames.
    for s in args.sources:
        data.pop(("train", s), None)
    mx.clear_cache()
    if args.what == "dial":
        heads = {"dial": CenterSize()}

        def loss_fn(h, f, t):
            p = h(f)
            return mx.abs(p[:, :2] - t[:, :2]).mean() + 0.5 * mx.abs(p[:, 2] - t[:, 2]).mean()
    else:
        heads = {"points4": Head(points=4)} if args.only4 else {"points4": Head(points=4), "points7": Head(points=7)}

    summary = {"what": f"{args.what} heads trained on {' + '.join(args.sources)}", "train_frames": int(train_f.shape[0]), "by_source": {}}
    for name, head in heads.items():
        mx.random.seed(len(name))
        if args.init and name in ("points4", "dial"):
            # Fine-tune from a head that already works: from scratch the scale-end
            # point sometimes collapses early and never recovers.
            head.load_weights(args.init)
            for split in ("valid", "test"):
                for src in [x for x in args.sources if (split, x) in data]:
                    _, f, t, extra = data[(split, src)]
                    summary.setdefault("before training (the --init head)", {}).setdefault(src, {})[f"{name} {split}"] = score(
                        head, f, t, extra, args.what, 4 if name == "points4" else 7, full=True)
        k = 4 if name == "points4" else 7
        optimizer = optim.AdamW(learning_rate=args.lr, weight_decay=1e-4)
        if args.what == "points":

            def loss_fn(h, f, t, k=k):  # noqa: E731
                tt = t[:, :k]
                valid = ~mx.isnan(tt)
                err = mx.where(valid, mx.abs(h(f) - mx.where(valid, tt, 0.0)), 0.0)
                return err.sum() / mx.maximum(valid.sum(), 1)

        step = nn.value_and_grad(head, loss_fn)
        n = train_f.shape[0]
        for epoch in range(1, args.epochs + 1):
            order = np.random.default_rng(epoch + 1000 * k).permutation(n)
            for i in range(0, n, args.batch):
                idx = mx.array(order[i : i + args.batch])
                loss, grads = step(head, train_f[idx], train_t[idx])
                optimizer.update(head, grads)
                mx.eval(head.parameters(), optimizer.state)
            if epoch % 25 == 0 or epoch == 1:
                parts = []
                for src in [s for s in args.sources if ("valid", s) in data]:
                    _, f, t, extra = data[("valid", src)]
                    parts.append(f"{src} {score(head, f, t, extra, args.what, k)}")
                print(f"{name} epoch {epoch:4d}  loss {loss.item():.4f}  valid: " + "; ".join(parts), flush=True)
        head.save_weights(str(out / f"{name}.safetensors"))
        for src in [s for s in args.sources if ("test", s) in data]:
            _, f, t, extra = data[("test", src)]
            summary["by_source"].setdefault(src, {})[name] = score(head, f, t, extra, args.what, k, full=True)
        for src in [s for s in args.sources if ("valid", s) in data]:
            _, f, t, extra = data[("valid", src)]
            summary["by_source"].setdefault(src, {})[f"{name} valid"] = score(head, f, t, extra, args.what, k, full=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def score(head, f, t, extra, what: str, k: int, full: bool = False):
    pred = np.array(head(f))
    if what == "dial":
        ious = np.array([iou(to_corners(p), b) for p, b in zip(pred, extra)])
        if not full:
            return f"IoU median {np.median(ious):.3f}, >= 0.75: {np.mean(ious >= 0.75):.0%}"
        return {
            "n": len(ious),
            "iou_median": round(float(np.median(ious)), 3),
            "iou_share_ge_0.5": round(float(np.mean(ious >= 0.5)), 3),
            "iou_share_ge_0.75": round(float(np.mean(ious >= 0.75)), 3),
            "iou_share_lt_0.3": round(float(np.mean(ious < 0.3)), 3),
        }
    err = np.sqrt(((pred - np.array(t)[:, :k]) ** 2).sum(-1)) * 512  # [N, k] pixels
    if not full:
        return "px median " + " ".join(f"{NAMES[i]} {np.median(err[:, i]):.1f}" for i in range(k))
    return {
        "n": int(err.shape[0]),
        "median_px": {NAMES[i]: round(float(np.median(err[:, i])), 1) for i in range(k)},
        "share_within_10px": {NAMES[i]: round(float(np.mean(err[:, i] <= 10)), 3) for i in range(k)},
    }


if __name__ == "__main__":
    main()
