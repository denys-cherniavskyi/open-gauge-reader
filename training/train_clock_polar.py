"""Train the clock head (clock_heads.PolarHead) on generated clocks (synth_clocks.py --profile v2) and measure it:
plan-v1.4 step 1, does the frozen encoder see the directions of two or three thin hands?

Data: <data>/{train,valid}.jsonl of synth_clocks.py. Cut-outs as the reader cuts them (train_heads.encode_all: the face
box with its margin, 512 px, letterbox). Targets in the cut-out: the centre and the 12/3/6/9 marks; each hand's
direction and length around the true centre.
Loss: points L1; hands: binary cross-entropy over the 360 rays against 2-degree Gaussian bumps (positives weighted);
lengths L1 near the hands. While training the rays start at the true centre moved by up to 1.5% of the side; when
measuring, at the centre the head finds.

Measured on the valid split: the points (median px of 512); per hand, found (a peak within 6 degrees) and the angle
error; peaks matching no hand; the time (hour and minute within one minute; with a second hand also the second) from
the peaks alone: tips from angle and length, the frontal view from the found marks, clock_math.time_joint with the
tolerance from the peaks' spread.

Real photos (--real data/labeling2): the round-2 OpenImages clocks fit for training (clock_photo_credits' rule) with
their labelled centre and hand tips; they have no 12/3/6/9 marks yet, so those points carry no loss. --real-valid of them
(fixed seed) are held out and measured each epoch (the set's time, to the minute); the rest join the training set
--real-repeat times (each copy cut with its own jitter). The best epoch is still chosen on the generated valid split.

From the open dataset (--dataset data/open-gauge-keypoints, v1.1: clocks.jsonl and clocks/): the same photos and labels
as --real data/labeling2 --commons data/labeling-clocks (export_release.py keeps the clocks these rules keep), so the
released head is retrained from open data alone; the held-out real clocks are then measured without the time (the
dataset gives none for them).

usage: train_clock_polar.py --data data/clocks-v2 --out runs/<name> [--train 4000] [--valid 400] [--epochs 30]
                            [--real data/labeling2 --real-valid 30 --real-repeat 4]
       train_clock_polar.py --data data/clocks-v2 --out runs/<name> --train 4800 --valid 600 --epochs 40
                            --dataset data/open-gauge-keypoints --real-valid 30 --real-repeat 4   (the released head)
       train_clock_polar.py --data data/clocks-v2 --out <tmp> --fake-features --cpu --train 16 --valid 8 --epochs 2
         (a check of the code: random features instead of the encoder, on the CPU)
       train_clock_polar.py --data data/clocks-v2 --out runs/<name> --pixels --cpu   (the head on raw pixels, no encoder)
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "reader"))  # the reader's modules

import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
from clock_math import BINS, apply, frontal, minutes_apart, peaks, time_joint
from train_heads import encode_all

if importlib.util.find_spec("mlx"):  # training needs MLX; without it (the Linux CI) the row readers still import
    import mlx.core as mx
    import mlx.optimizers as optim
    from clock_heads import POINTS, PolarHead, hand_targets
    from mlx import nn

ROOT = Path(__file__).resolve().parent.parent
NAN = (float("nan"), float("nan"))
HANDS = ["hour", "minute", "second"]


def real_rows(lab: Path) -> list[dict]:
    """The round-2 OpenImages clocks fit for training: centre and hand tips labelled, marks unknown (NaN)."""
    import csv
    truth = {f"k{r['img_id']}": (int(r["hour"]) % 12, int(r["minute"]) % 60, 0)
             for r in csv.DictReader((ROOT / "data/clocks-real/openimg_final.csv").open())}
    labels = {**json.loads((lab / "labels_claude.json").read_text()), **json.loads((lab / "labels.json").read_text())}
    out = []
    for lid, v in sorted(labels.items()):
        f = v.get("flags") or {}
        if v.get("mode") != "clock" or f.get("not_clock") or f.get("unclear") or f.get("time_wrong") or v.get("status") == "skipped":
            continue
        if v.get("status") == "claude" and v.get("confidence") == "low":
            continue
        p = v["points"]
        x0, y0, x1, y1 = v["box"]
        pts = [tuple(p["center"])] + [NAN] * 4 + [tuple(p["hour"]), tuple(p["minute"]), tuple(p["second"]) if "second" in p else NAN]
        out.append({"id": lid, "frame": lab / "site" / "img" / f"{lid}.jpg", "face_box": [x0, y0, x1 - x0, y1 - y0],
                    "points": pts, "time": truth[lid], "second_hand": False})  # the set's time has no seconds
    return out


def commons_rows(cl: Path) -> list[dict]:
    """The Commons clock candidates labelled by helpers (claude_clocks_commons.py): centre, hand tips and the 12/3/6/9
    marks (a mark left out or guessed still counts: the brief puts it where it would be), not flagged, not low
    confidence. Training only: their time is the helpers' own reading, so they are not measured here."""
    labels = json.loads((cl / "labels_claude.json").read_text())
    out = []
    for lid, v in sorted(labels.items()):
        f = v.get("flags") or {}
        if f.get("not_clock") or f.get("unclear") or v.get("confidence") == "low" or not (v.get("center") and v.get("hour") and v.get("minute")):
            continue
        x0, y0, x1, y1 = v["box"]
        marks = [tuple(v[m]) if v.get(m) else NAN for m in ("twelve", "three", "six", "nine")]
        pts = [tuple(v["center"])] + marks + [tuple(v["hour"]), tuple(v["minute"]), tuple(v["second"]) if v.get("second") else NAN]
        out.append({"id": lid, "frame": cl / "images" / f"c{lid[1:]}.jpg", "face_box": [x0, y0, x1 - x0, y1 - y0], "points": pts,
                    "time": (0, 0, 0), "second_hand": False})
    return out


def dataset_rows(ds: Path) -> tuple[list[dict], list[dict]]:
    """The clocks of the open dataset (clocks.jsonl, v1.1): (the OpenImages ones, as real_rows but with no time; the
    Commons ones, as commons_rows), each sorted by id as there."""
    oi, cm = [], []
    for line in (ds / "clocks.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        x0, y0, x1, y1 = r["clock_box_xyxy"]
        marks = [tuple(r[f"{m}_xy"]) if r[f"{m}_xy"] else NAN for m in ("twelve", "three", "six", "nine")]
        pts = [tuple(r["center_xy"])] + marks + [tuple(r["hour_tip_xy"]), tuple(r["minute_tip_xy"]),
                                                  tuple(r["second_tip_xy"]) if r["second_tip_xy"] else NAN]
        row = {"id": r["id"], "frame": ds / r["file_name"], "face_box": [x0, y0, x1 - x0, y1 - y0], "points": pts,
               "time": None, "second_hand": False}
        (oi if r["source"] == "OpenImages" else cm).append(row)
    return sorted(oi, key=lambda x: x["id"]), sorted(cm, key=lambda x: x["id"])


def rows(data: Path, split: str, n: int) -> list[dict]:
    out = []
    for line in (data / f"{split}.jsonl").read_text().splitlines()[:n]:
        r = json.loads(line)
        p = r["points"]
        pts = [tuple(p[k]) for k in POINTS] + [tuple(p["hour"]), tuple(p["minute"]), tuple(p["second"]) if r["second_hand"] else NAN]
        out.append({"id": r["id"], "frame": data / r["image"], "face_box": r["face_box"], "points": pts,
                    "time": r["time"], "second_hand": r["second_hand"]})
    return out


class FakeVision:
    """Random features in place of the encoder, for checking the code."""

    def __call__(self, x):
        return mx.random.normal((1, 1024, 768)).astype(mx.float16), None, None


class PixelVision:
    """The cut-out's own pixels as features: 32x32 patches of 16x16 px x 3 colours = 768 numbers, the encoder's shape.
    If the head learns the hands from these, its design is sound, apart from what the frozen encoder keeps."""

    def __call__(self, x):
        b, _, _, c = x.shape  # [1, 512, 512, 3], scaled to -1..1
        p = x.astype(mx.float32).reshape(b, 32, 16, 32, 16, c).transpose(0, 1, 3, 2, 4, 5).reshape(b, 1024, 768)
        return p.astype(mx.float16), None, None


def hand_angle(c, p) -> float:
    return math.degrees(math.atan2(p[0] - c[0], -(p[1] - c[1]))) % 360


def targets(pts: np.ndarray):
    """From [N, 8, 2] cut-out points: the 5 points, the hand bumps [N, 360], the length per ray [N, 360] and its mask."""
    n = len(pts)
    bumps, lens, mask = np.zeros((n, BINS), np.float32), np.zeros((n, BINS), np.float32), np.zeros((n, BINS), np.float32)
    roles = np.full((n, BINS), -1, np.int32)  # which hand a ray near a hand holds: 0 hour, 1 minute, 2 second
    b = np.arange(BINS)
    for i in range(n):
        c = pts[i, 0]
        hands = [(k, hand_angle(c, pts[i, 5 + k]), float(np.linalg.norm(pts[i, 5 + k] - c))) for k in range(3) if not np.isnan(pts[i, 5 + k, 0])]
        bumps[i] = hand_targets([a for _, a, _ in hands])
        for k, a, length in hands:
            near = np.abs(((b - a) + 180) % 360 - 180) <= 3
            lens[i, near], mask[i, near], roles[i, near] = length, 1.0, k
    return pts[:, :5], bumps, lens, mask, roles


def measure(head, feats, pts, info) -> dict:
    p5, logits, lengths, *_ = head(feats)
    p5, logits, lengths = np.array(p5), np.array(logits), np.array(lengths)
    px = np.sqrt(((p5 - pts[:, :5]) ** 2).sum(-1)) * 512  # NaN where a point is not labelled (real photos' marks)
    found = {h: [] for h in HANDS}
    err = {h: [] for h in HANDS}
    false_peaks, right_hm, right_full, n_full, n_time = 0, 0, 0, 0, 0
    for i in range(len(pts)):
        pk = peaks(logits[i], lengths[i])
        c_true = pts[i, 0]
        matched = set()
        for k, name in enumerate(HANDS):
            tip = pts[i, 5 + k]
            if np.isnan(tip[0]):
                continue
            a = hand_angle(c_true, tip)
            d = [abs(((q[0] - a) + 180) % 360 - 180) for q in pk]
            j = int(np.argmin(d)) if d else -1
            ok = j >= 0 and d[j] <= 6
            found[name].append(ok)
            if ok:
                err[name].append(d[j])
                matched.add(j)
        false_peaks += len([j for j in range(len(pk)) if j not in matched])
        # the time from the peaks alone
        c = p5[i, 0] * 512
        tips = [c + q[1] * 512 * np.array([math.sin(math.radians(q[0])), -math.cos(math.radians(q[0]))]) for q in pk]
        if len(tips) >= 1:
            fmap, _ = frontal(tuple(c), {m: tuple(p5[i, j] * 512) for j, m in ((1, 12), (2, 3), (3, 6), (4, 9))})
            fc = apply(fmap, [c])[0]
            ft = apply(fmap, tips)
            hands = [(hand_angle(fc, q), float(np.linalg.norm(q - fc))) for q in ft]
            sigma = float(np.median([q[1] * 512 * math.radians(q[2]) for q in pk]))
            t, _, _ = time_joint(hands, len(pk) >= 3, tip_sigma=max(sigma, 1.0))
        else:
            t = (0, 0, None)
        if info[i]["time"] is None:  # a real clock with no time given (the open dataset): points and hands only
            continue
        n_time += 1
        h, m, s = info[i]["time"]
        hm = minutes_apart(t, (h, m, s)) <= 1
        right_hm += hm
        if info[i]["second_hand"]:
            n_full += 1
            right_full += hm and t[2] is not None and abs(((t[2] - s) + 30) % 60 - 30) <= 1
    return {"points_px_median": {n: round(float(np.nanmedian(px[:, k])), 1) for k, n in enumerate(POINTS) if not np.isnan(px[:, k]).all()},
            "hand_found": {h: round(float(np.mean(v)), 3) for h, v in found.items() if v},
            "hand_angle_error_median_deg": {h: round(float(np.median(v)), 2) for h, v in err.items() if v},
            "false_peaks_per_clock": round(false_peaks / len(pts), 3),
            "time_hour_and_minute": round(right_hm / n_time, 4) if n_time else None,
            "time_with_second (clocks with one)": round(right_full / max(n_full, 1), 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", type=int, default=4000)
    ap.add_argument("--valid", type=int, default=400)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--pos-weight", type=float, default=10.0)
    ap.add_argument("--fake-features", action="store_true", help="random features instead of the encoder (a code check)")
    ap.add_argument("--pixels", action="store_true", help="the cut-out's pixels as features (does the head's design learn?)")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--real", default=None, help="data/labeling2: add the labelled real clocks")
    ap.add_argument("--real-valid", type=int, default=30)
    ap.add_argument("--real-repeat", type=int, default=4)
    ap.add_argument("--roles", action="store_true", help="the head also says which hand each ray holds")
    ap.add_argument("--commons", nargs="+", default=None,
                    help="data/labeling-clocks [data/labeling-clocks2]: add the helpers' clock labels (with marks)")
    ap.add_argument("--dataset", default=None, help="data/open-gauge-keypoints (v1.1): its clocks, in place of --real and --commons")
    args = ap.parse_args()
    if args.cpu:
        mx.set_default_device(mx.cpu)
    data, out = ROOT / args.data, Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tr, va = rows(data, "train", args.train), rows(data, "valid", args.valid)
    rv = []
    if args.dataset:
        real, cm = dataset_rows(ROOT / args.dataset)
        np.random.default_rng(0).shuffle(real)
        rv, rt = real[: args.real_valid], real[args.real_valid :]
        tr = tr + rt * args.real_repeat + cm * args.real_repeat
        print(f"dataset clocks: OpenImages {len(rt)} for training, {len(rv)} held out; Commons {len(cm)}; x{args.real_repeat}", flush=True)
    if args.real:
        real = real_rows(ROOT / args.real)
        np.random.default_rng(0).shuffle(real)
        rv, rt = real[: args.real_valid], real[args.real_valid :]
        tr = tr + rt * args.real_repeat
        print(f"real clocks: {len(rt)} for training (x{args.real_repeat}), {len(rv)} held out", flush=True)
    if args.commons:
        cm = [row for c in args.commons for row in commons_rows(ROOT / c)]
        tr = tr + cm * args.real_repeat
        print(f"Commons clocks: {len(cm)} for training (x{args.real_repeat})", flush=True)
    if args.fake_features:
        vision = FakeVision()
    elif args.pixels:
        vision = PixelVision()
    else:
        from mlx_vlm import load
        model, _ = load("mlx-community/SmolVLM-256M-Instruct-bf16")
        vision = model.vision_model
    ft, tt, _ = encode_all(vision, tr, "points", jitter=True, tag="train")
    fv, tv, _ = encode_all(vision, va, "points", jitter=False, tag="valid")
    if rv:
        fr, trv, _ = encode_all(vision, rv, "points", jitter=False, tag="real valid")
        trv = np.array(trv)
    tt, tv = np.array(tt), np.array(tv)
    p5n, bumps, lens, mask, roles = targets(tt)
    roles = mx.array(roles)
    mk5 = mx.array(np.repeat(~np.isnan(p5n[..., :1]), 2, axis=-1).astype(np.float32))  # no loss on unlabelled points
    p5 = mx.array(np.nan_to_num(p5n))
    bumps, lens, mask = mx.array(bumps), mx.array(lens), mx.array(mask)
    head = PolarHead(roles=args.roles)
    opt = optim.AdamW(learning_rate=1e-3, weight_decay=1e-4)
    rng = np.random.default_rng(0)

    def loss_fn(h, f, p, m5, bmp, ln, mk, centre, rl):
        pts, logits, lengths, *role = h(f, centre)
        lp = (mx.abs(pts - p) * m5).sum() / mx.maximum(m5.sum(), 1)
        if role:  # the role of the rays near a hand: cross-entropy over hour, minute, second
            on = (rl >= 0).astype(mx.float32)
            ce = nn.losses.cross_entropy(role[0], mx.maximum(rl, 0), reduction="none")
            lp = lp + (ce * on).sum() / mx.maximum(on.sum(), 1)
        bce = nn.losses.binary_cross_entropy(logits, bmp, with_logits=True, reduction="none")
        lh = (bce * (1 + (args.pos_weight - 1) * bmp)).mean()
        ll = (mx.abs(lengths - ln) * mk).sum() / mx.maximum(mk.sum(), 1)
        return lp + lh + ll

    step = nn.value_and_grad(head, loss_fn)
    best, history = None, []
    n = ft.shape[0]
    for epoch in range(1, args.epochs + 1):
        order = rng.permutation(n)
        for i in range(0, n, 32):
            idx = order[i : i + 32]
            centre = mx.array(tt[idx, 0] + rng.uniform(-0.015, 0.015, (len(idx), 2)).astype(np.float32))
            j = mx.array(idx)
            loss, grads = step(head, ft[j], p5[j], mk5[j], bumps[j], lens[j], mask[j], centre, roles[j])
            opt.update(head, grads)
            mx.eval(head.parameters(), opt.state)
        m = measure(head, fv, tv, va)
        if rv:
            m["real held out"] = measure(head, fr, trv, rv)
        history.append({"epoch": epoch, "loss": round(loss.item(), 4), **m})
        score = m["time_hour_and_minute"]
        if best is None or score > best[0]:
            best = (score, epoch)
            head.save_weights(str(out / "clock_polar.safetensors"))
        print(json.dumps(history[-1]), flush=True)
    summary = {"data": args.data, "train": len(tr), "valid": len(va), "real": args.real, "real_held_out": len(rv), "commons": args.commons,
               "dataset": args.dataset, "real_repeat": args.real_repeat if args.real or args.dataset else 0,
               "fake_features": args.fake_features, "pixels": args.pixels,
               "best_epoch": best[1], "best": next(h for h in history if h["epoch"] == best[1]), "history": history}
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
