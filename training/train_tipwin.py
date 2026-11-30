"""Find the needle tip again on an enlarged window.

Why: with the pivot and tip a person put, 3.6 times more readings are within
1% of the scale (runs/2026-11-24_ceiling-points.json); the tip matters most.
The points head sees the whole dial squeezed to 512 px, where a thin needle
end is a few pixels. Here a second head looks at a window around the first
guess, cut from the photo at full resolution: coarse, then fine.

Window: side 0.5 x the dial face width, centred on the first guess, resized to
512, the same frozen SigLIP. Head: the number-map design (32x32 map,
sigmoid), target a soft spot at the true tip. Training guesses are the true
tip moved by a random offset (normal, 10% of the face width per axis,
clipped to stay inside the window), like the first head's errors.

Data: generated dials (synth, synth2, synth3: the tip is known).

--point center trains the same head for the pivot: with a
person's tip, a person's pivot as well doubled the readings within 1%.

usage: train_tipwin.py --out runs/<name> [--point tip|center] [--epochs 40] [--limit N]
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "reader"))  # the reader's modules

import argparse
import importlib.util
import json
import math
import random
import time
from pathlib import Path

import numpy as np
from full_pipeline import encode
from head_math import SIDE, tip_window  # noqa: F401 (as heads.py has them; kept importable from here)
from PIL import Image
from train_numbers import peaks, target_map, train_map

if importlib.util.find_spec("mlx"):  # training needs MLX; without it (the Linux CI) the data readers still import
    import mlx.core as mx
    from mlx_vlm import load

ROOT = Path(__file__).resolve().parent.parent



def items(folder, split, point="tip"):
    base = ROOT / "data" / folder
    out = []
    for l in (base / f"{split}.jsonl").read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            out.append({"frame": base / r["image"], "face_w": r["face_box"][2], "tip": r["points"][point]})
    return out


def drawn_items(split, point="tip"):
    """Drawn gauge set (goodcoffee/Meter_Reading, data/sft split ids): the
    face plate's keypoints are [max end, min end, centre, tip], in the frame's
    own pixels. Added after the final check: an only-generated window head
    took thick scale marks of these dials for the needle end."""
    src = ROOT / "data" / "Meter_Reading" / "data"
    out = []
    for l in (ROOT / "data" / "sft" / f"{split}.jsonl").read_text().splitlines():
        if l.strip():
            rid = json.loads(l)["id"]
            face = next(o for o in json.loads((src / f"{rid}.json").read_text()) if o["category_name"] == "face_plate")
            kp = face["keypoints"]
            i = 6 if point == "center" else 9
            out.append({"frame": src / f"{rid}.png", "face_w": face["bbox"][2], "tip": (float(kp[i]), float(kp[i + 1]))})
    return out


def hand_items(labels_path: Path, point: str, prefixes: str = "rco"):
    """Photos labelled by hand (RPM-10K ids r<number>; open photos c..., o...):
    the person's point in photo pixels; the face width from the reader's run."""
    labels = json.loads(labels_path.read_text())
    runs = {}
    for run in ("runs/2026-11-23_rpm-train-read", "runs/2026-11-24_open-read"):
        path = ROOT / run / "answers.jsonl"
        if path.exists():
            for l in path.read_text().splitlines():
                if l.strip():
                    r = json.loads(l)
                    runs[r["id"]] = r
    out = []
    for lid, lab in labels.items():
        if lid[0] not in prefixes:
            continue
        # Two scales: the pivot and tip are still right, kept (~40% of open photos).
        # "Hard to see" is dropped: on those the tip was often guessed or the
        # model's guess approved (a tiled wall, a blood-pressure cuff; checked by
        # eye), and that made the window worse on all three sets.
        flags = lab.get("flags", {})
        if lab.get("status") not in ("approved", "corrected") or flags.get("not_single") or flags.get("unclear"):
            continue
        rid = lid[1:] + "_img.jpg" if lid.startswith("r") else lid
        r = runs.get(rid)
        if not r:
            continue
        frame = ROOT / "data" / "RPM-10K" / "RPM-10K" / "images" / rid if lid.startswith("r") else Path(r["frame"])
        box = lab.get("box")
        face_w = (box[2] - box[0]) if box else r["steps"]["face_box"][2]
        if face_w < 120:  # a dial a few dozen pixels wide: the window is a blur
            continue
        out.append({"frame": frame, "face_w": face_w, "tip": lab["points"][point], "hand": True})
    return out


def encode_items(vision, its, seed, tag, side=SIDE, offset=0.1, stay=0.0):
    """stay: share of windows whose first guess is already almost right
    (offset sd 1.5% of the face), so the head learns to keep a good guess."""
    rng = random.Random(seed)
    feats, maps, truths = [], [], []
    t0 = time.time()
    for n, it in enumerate(its, 1):
        frame = Image.open(it["frame"]).convert("RGB")
        fw = it["face_w"]
        lim = 0.4 * side * fw
        sd = 0.015 if rng.random() < stay else offset
        dx = max(-lim, min(lim, rng.gauss(0, sd * fw)))
        dy = max(-lim, min(lim, rng.gauss(0, sd * fw)))
        win, box = tip_window(frame, it["tip"][0] + dx, it["tip"][1] + dy, fw, side)
        s = 512 / (box[2] - box[0])
        t = ((it["tip"][0] - box[0]) * s, (it["tip"][1] - box[1]) * s)
        f = encode(vision, win)[0]
        mx.eval(f)
        feats.append(f)
        maps.append(target_map([t]))
        truths.append([t])
        if n % 250 == 0 or n == len(its):
            print(f"features {tag}: {n}/{len(its)}  ({time.time() - t0:.0f} s)", flush=True)
    return mx.stack(feats), mx.array(np.stack(maps)), truths


def tip_error(head, f, truths):
    """Median and 90th percentile distance (px of the 512 window) of the
    strongest mark from the true tip; share with no mark above 0.3."""
    probs = np.array(mx.sigmoid(head(f)))
    errs, none = [], 0
    for pr, (t,) in zip(probs, truths):
        pk = peaks(pr)
        if not pk:
            none += 1
            continue
        x, y, _ = max(pk, key=lambda q: q[2])
        errs.append(math.dist((x, y), t))
    return (float(np.median(errs)) if errs else None, float(np.percentile(errs, 90)) if errs else None, none / len(truths))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--point", default="tip", choices=("tip", "center"))
    ap.add_argument("--side", type=float, default=SIDE, help="window side, share of the face width (fine pass: 0.25)")
    ap.add_argument("--offset", type=float, default=0.1, help="sd of the first guess's offset, share of the face width")
    ap.add_argument("--hand", help="hand labels (data/labeling/labels.json): real photos with a person's tip join the training")
    ap.add_argument("--hand-repeat", type=int, default=20, help="windows per hand-labelled photo (each with its own offset)")
    ap.add_argument("--hand-prefix", default="rco", help="which labelled photos: r RPM-10K, c Commons, o Openverse (co: open only, publishable)")
    ap.add_argument("--drawn", action="store_true", help="drawn gauge set (Meter_Reading) frames join train and valid")
    ap.add_argument("--stay", type=float, default=0.0, help="share of training windows with an almost right first guess")
    ap.add_argument("--init", help="start from these weights (fine-tune), e.g. runs/2026-11-24_tipwin-head/tipwin.safetensors")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model, _ = load("mlx-community/SmolVLM-256M-Instruct-bf16")
    vision = model.vision_model
    data = {}
    for split in ("train", "valid", "test"):
        its = items("synth", split, args.point) + items("synth2", split, args.point) + items("synth3", split, args.point)
        if split != "train":
            its = its[::2]
        else:  # one copy of 32x32 features for ~4 500 windows is ~7 GB; keep to that
            random.Random(0).shuffle(its)
            its = its[:4500]
        its = its[: args.limit] if args.limit else its
        if split == "train" and args.hand:
            hand = hand_items(Path(args.hand), args.point, args.hand_prefix)
            print(f"hand-labelled photos: {len(hand)} (x{args.hand_repeat})", flush=True)
            its = its[: max(0, len(its) - len(hand) * args.hand_repeat)] + hand * args.hand_repeat
        if args.drawn and split in ("train", "valid"):
            dr = drawn_items(split, args.point)
            print(f"drawn frames ({split}): {len(dr)}", flush=True)
            its = its[: max(0, len(its) - len(dr))] + dr if split == "train" else its + dr
            random.Random(1).shuffle(its)
        data[split] = encode_items(vision, its, {"train": 5, "valid": 6, "test": 7}[split], split, args.side, args.offset,
                                   args.stay if split == "train" else 0.0)
    del model
    tf, tm, _ = data.pop("train")
    mx.eval(tf, tm)
    mx.clear_cache()

    def report(h):
        med, p90, none = tip_error(h, data["valid"][0], data["valid"][2])
        if med is None:
            return f"no marks yet ({none:.0%} of windows)"
        return f"tip off by median {med:.1f} px, 90% {p90:.1f} px of the 512 window, no mark {none:.0%}"

    head = train_map(tf, tm, args, report, f"{args.point} window")
    name = ("tipwin" if args.point == "tip" else "pivotwin") + ("" if args.side == SIDE else "_fine")
    head.save_weights(str(out / f"{name}.safetensors"))
    med, p90, none = tip_error(head, data["test"][0], data["test"][2])
    summary = {
        "what": f"{args.point} on an enlarged window (side {args.side} face width)",
        "point": args.point,
        "side": args.side,
        "offset": args.offset,
        "train": int(tf.shape[0]),
        "drawn": args.drawn,
        "stay": args.stay,
        "hand": bool(args.hand),
        "test_tip_error_median_px_of_512": None if med is None else round(med, 2),
        "test_tip_error_p90_px": None if p90 is None else round(p90, 2),
        "test_no_mark": round(none, 3),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
