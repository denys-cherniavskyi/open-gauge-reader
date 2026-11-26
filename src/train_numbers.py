"""A new head: where on the cut-out dial are the printed scale numbers.

Why: on real photos the scale is mostly lost at the numbers (HISTORY.md, steps
16-17): numbers of the scale are missed, and foreign numbers from labels
("CLASS 2.5", "BP - 670") get in. This head marks, for every cell of the
32x32 grid of the frozen SigLIP features, whether a scale number is printed
there. The reader can then (1) keep only the recognised numbers that sit on a
marked place, and (2) read again, from a small enlarged window, the marked
places where nothing was recognised.

Training labels, all already there:
  meter    every printed number has a box in Meter_Reading ("scale-label")
  synth    the generator writes every printed number with its place
  synth2   the same, second batch (second pointer)
Target: a small blob (Gaussian, 0.8 cell) at each number's centre; loss:
binary cross-entropy weighted towards the rare marked cells.

Second head trained on the same features: the needle line. It marks the
cells the needle crosses from the pivot to the tip (the tail and counterweight
are not marked). The needle direction is then the angle at which a ray from
the pivot gathers most marked cells: it rests on the whole needle, not on one
tip point (HISTORY.md: on real photos the tip lands on counterweights, second
pointers, text).

usage: train_numbers.py --out runs/<name> [--sources meter synth synth2] [--epochs 60] [--limit N]
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from full_pipeline import encode
from keypoints import GRID
from mlx_vlm import load
from PIL import Image
from prepare import crop_box
from train_heads import jittered

ROOT = Path(__file__).resolve().parent.parent
SIGMA = 0.8


class NumberMap(nn.Module):
    def __init__(self, dims: int = 768, hidden: int = 256):
        super().__init__()
        self.proj = nn.Linear(dims, hidden)
        self.mix = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1)
        self.out = nn.Linear(hidden, 1)

    def __call__(self, f: mx.array) -> mx.array:
        """[B, 1024, 768] -> [B, 32, 32] logits."""
        b = f.shape[0]
        h = nn.gelu(self.proj(f.astype(mx.float32))).reshape(b, GRID, GRID, -1)
        h = nn.gelu(self.mix(h)) + h
        return self.out(h)[..., 0]


def target_map(centres) -> np.ndarray:
    ys, xs = np.mgrid[0:GRID, 0:GRID] + 0.5
    t = np.zeros((GRID, GRID), np.float32)
    for cx, cy in centres:
        gx, gy = cx / 512 * GRID, cy / 512 * GRID
        t = np.maximum(t, np.exp(-((xs - gx) ** 2 + (ys - gy) ** 2) / (2 * SIGMA**2)))
    return t


def needle_map(center, tip) -> np.ndarray:
    """Cells near the segment pivot -> tip (in 512-px cut-out coordinates)."""
    ys, xs = np.mgrid[0:GRID, 0:GRID] + 0.5
    ax, ay = center[0] / 512 * GRID, center[1] / 512 * GRID
    bx, by = tip[0] / 512 * GRID, tip[1] / 512 * GRID
    vx, vy = bx - ax, by - ay
    t = np.clip(((xs - ax) * vx + (ys - ay) * vy) / max(vx * vx + vy * vy, 1e-6), 0, 1)
    d2 = (xs - (ax + t * vx)) ** 2 + (ys - (ay + t * vy)) ** 2
    return np.exp(-d2 / (2 * 0.6**2)).astype(np.float32)


def _ray_sum(prob, center, rs, a):
    """Sum of the map along a ray, sampled with bilinear interpolation."""
    gx = (center[0] + rs * np.cos(np.radians(a))) / 512 * GRID - 0.5
    gy = (center[1] + rs * np.sin(np.radians(a))) / 512 * GRID - 0.5
    ok = (gx >= 0) & (gx <= GRID - 1) & (gy >= 0) & (gy <= GRID - 1)
    if not ok.any():
        return 0.0
    gx, gy = gx[ok], gy[ok]
    x0, y0 = np.floor(gx).astype(int), np.floor(gy).astype(int)
    x1, y1 = np.minimum(x0 + 1, GRID - 1), np.minimum(y0 + 1, GRID - 1)
    fx, fy = gx - x0, gy - y0
    v = (prob[y0, x0] * (1 - fx) * (1 - fy) + prob[y0, x1] * fx * (1 - fy)
         + prob[y1, x0] * (1 - fx) * fy + prob[y1, x1] * fx * fy)
    return float(v.sum())


def needle_angle(prob: np.ndarray, center, length) -> float:
    """Degrees (atan2 in cut-out pixels, y down) of the ray from the pivot that
    gathers most of the marked cells between 15% and 100% of the needle length."""
    rs = np.linspace(0.15, 1.0, 32) * max(length, 16.0)
    coarse = np.arange(0.0, 360.0, 1.0)
    best_a = coarse[int(np.argmax([_ray_sum(prob, center, rs, a) for a in coarse]))]
    fine = np.arange(best_a - 1.0, best_a + 1.0, 0.05)
    best_a = fine[int(np.argmax([_ray_sum(prob, center, rs, a) for a in fine]))]
    return float(best_a % 360.0)


def peaks(prob: np.ndarray, threshold: float = 0.3) -> list[tuple[float, float, float]]:
    """(x, y in 512-px cut-out, score) at local maxima above the threshold,
    refined by the weighted mean of the 3x3 neighbourhood."""
    out = []
    p = np.pad(prob, 1)
    for y in range(GRID):
        for x in range(GRID):
            v = prob[y, x]
            if v < threshold or v < p[y : y + 3, x : x + 3].max():
                continue
            w = p[y : y + 3, x : x + 3]
            dy, dx = np.mgrid[-1:2, -1:2]
            cx = x + 0.5 + float((w * dx).sum() / w.sum())
            cy = y + 0.5 + float((w * dy).sum() / w.sum())
            out.append((cx / GRID * 512, cy / GRID * 512, float(v)))
    return out


def meter_items(split):
    source = ROOT / "data" / "Meter_Reading" / "data"
    ids = [json.loads(l)["id"] for l in (ROOT / "data" / "sft-crop" / f"{split}.jsonl").read_text().splitlines() if l.strip()]
    items = []
    for rid in ids:
        ann = json.loads((source / f"{rid}.json").read_text())
        face = next(o for o in ann if o["category_name"] == "face_plate")
        labels = [(o["bbox"][0] + o["bbox"][2] / 2, o["bbox"][1] + o["bbox"][3] / 2) for o in ann if o["category_name"] == "scale-label"]
        kp = face["keypoints"]
        items.append({"frame": source / f"{rid}.png", "face_box": face["bbox"], "numbers": labels,
                      "center": (float(kp[6]), float(kp[7])), "tip": (float(kp[9]), float(kp[10]))})
    return items


def synth_items(folder):
    def f(split):
        base = ROOT / "data" / folder
        items = []
        for l in (base / f"{split}.jsonl").read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                items.append({"frame": base / r["image"], "face_box": r["face_box"], "numbers": [(x, y) for _, _, x, y in r["labels"]],
                              "center": tuple(r["points"]["center"]), "tip": tuple(r["points"]["tip"])})
        return items
    return f


SOURCES = {"meter": meter_items, "synth": synth_items("synth"), "synth2": synth_items("synth2")}


def encode_items(vision, items, jitter, tag):
    rng = random.Random(1)
    feats, maps, needles, lines, all_centres = [], [], [], [], []
    t0 = time.time()
    for n, it in enumerate(items, 1):
        frame = Image.open(it["frame"]).convert("RGB")
        w, h = frame.size
        left, top, right, _ = crop_box(jittered(it["face_box"], rng) if jitter else it["face_box"], w, h)
        side = right - left
        crop = frame.crop((left, top, right, top + side)).resize((512, 512), Image.LANCZOS)
        centres = [((x - left) / side * 512, (y - top) / side * 512) for x, y in it["numbers"]]
        centres = [(x, y) for x, y in centres if 0 <= x < 512 and 0 <= y < 512]
        f = encode(vision, crop)[0]
        mx.eval(f)
        feats.append(f)
        maps.append(target_map(centres))
        all_centres.append(centres)
        c =((it["center"][0] - left) / side * 512, (it["center"][1] - top) / side * 512)
        tp = ((it["tip"][0] - left) / side * 512, (it["tip"][1] - top) / side * 512)
        needles.append(needle_map(c, tp))
        lines.append((c, tp))
        if n % 250 == 0 or n == len(items):
            print(f"features {tag}: {n}/{len(items)}  ({time.time() - t0:.0f} s)", flush=True)
    return mx.stack(feats), mx.array(np.stack(maps)), mx.array(np.stack(needles)), lines, all_centres


def score(head, f, centres, threshold: float = 0.3, reach: float = 16.0):
    """Recall and precision of found numbers against the true number centres
    (512-px cut-out), a match within `reach` px (one grid cell), one-to-one.

    Until 24.11 the true centres were taken as peaks of the target map above
    0.99; a number not centred in a cell never reaches 0.99, so the true set
    was nearly empty and both figures were meaningless."""
    probs = np.array(mx.sigmoid(head(f)))
    tp = fp = fn = 0
    for pr, true in zip(probs, centres):
        found = sorted(peaks(pr, threshold), key=lambda p: -p[2])
        used = set()
        for x, y, _ in found:
            d = [((x - a) ** 2 + (y - b) ** 2) ** 0.5 if j not in used else 1e9 for j, (a, b) in enumerate(true)]
            j = int(np.argmin(d)) if d else -1
            if j >= 0 and d[j] <= reach:
                tp += 1
                used.add(j)
            else:
                fp += 1
        fn += len(true) - len(used)
    return tp / max(1, tp + fn), tp / max(1, tp + fp)


def needle_error(head, f, lines):
    """Median and 90th-percentile angle error (degrees) of the needle-line head."""
    probs = np.array(mx.sigmoid(head(f)))
    errs = []
    for pr, (c, tp) in zip(probs, lines):
        true = np.degrees(np.arctan2(tp[1] - c[1], tp[0] - c[0])) % 360
        got = needle_angle(pr, c, float(np.hypot(tp[0] - c[0], tp[1] - c[1])))
        errs.append(abs((got - true + 180) % 360 - 180))
    return float(np.median(errs)), float(np.percentile(errs, 90))


def train_map(feats, targets, args, report, label):
    head = NumberMap()
    if getattr(args, "init", None):  # fine-tune from a working head (train_tipwin.py --init)
        head.load_weights(args.init)
    opt = optim.AdamW(learning_rate=args.lr, weight_decay=1e-4)

    def loss_fn(h, f, t):
        logit = h(f)
        w = 1.0 + 9.0 * t
        return (w * nn.losses.binary_cross_entropy(logit, t, with_logits=True, reduction="none")).mean()

    step = nn.value_and_grad(head, loss_fn)
    n = feats.shape[0]
    for epoch in range(1, args.epochs + 1):
        order = np.random.default_rng(epoch).permutation(n)
        for i in range(0, n, args.batch):
            idx = mx.array(order[i : i + args.batch])
            loss, grads = step(head, feats[idx], targets[idx])
            opt.update(head, grads)
            mx.eval(head.parameters(), opt.state)
        if epoch % 10 == 0 or epoch == 1:
            print(f"{label} epoch {epoch:3d}  loss {loss.item():.4f}  valid: {report(head)}", flush=True)
    return head


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sources", nargs="+", default=["meter", "synth", "synth2"])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model, _ = load("mlx-community/SmolVLM-256M-Instruct-bf16")
    vision = model.vision_model
    data = {}
    for split in ("train", "valid", "test"):
        for src in args.sources:
            items = SOURCES[src](split)
            items = items[: args.limit] if args.limit else items
            if items:
                data[(split, src)] = encode_items(vision, items, jitter=split == "train", tag=f"{split}/{src}")
    del model
    train_f = mx.concatenate([data[("train", s)][0] for s in args.sources if ("train", s) in data])
    train_num = mx.concatenate([data[("train", s)][1] for s in args.sources if ("train", s) in data])
    train_needle = mx.concatenate([data[("train", s)][2] for s in args.sources if ("train", s) in data])
    mx.eval(train_f, train_num, train_needle)
    for s in args.sources:
        data.pop(("train", s), None)
    mx.clear_cache()
    valid = [s for s in args.sources if ("valid", s) in data]
    test = [s for s in args.sources if ("test", s) in data]

    def report_numbers(h):
        parts = []
        for src in valid:
            r, p = score(h, data[("valid", src)][0], data[("valid", src)][4])
            parts.append(f"{src} found {r:.0%} of numbers, {p:.0%} of marks right")
        return "; ".join(parts)

    def report_needle(h):
        parts = []
        for src in valid:
            med, p90 = needle_error(h, data[("valid", src)][0], data[("valid", src)][3])
            parts.append(f"{src} angle error median {med:.1f} deg, 90% {p90:.1f}")
        return "; ".join(parts)

    numbers = train_map(train_f, train_num, args, report_numbers, "numbers")
    numbers.save_weights(str(out / "numbers.safetensors"))
    needle = train_map(train_f, train_needle, args, report_needle, "needle")
    needle.save_weights(str(out / "needle.safetensors"))
    summary = {"what": "scale-number map head and needle-line head", "sources": args.sources,
               "train_crops": int(train_f.shape[0]), "numbers_test": {}, "needle_test": {}}
    for src in test:
        r, p = score(numbers, data[("test", src)][0], data[("test", src)][4])
        summary["numbers_test"][src] = {"recall": round(r, 3), "precision": round(p, 3)}
        med, p90 = needle_error(needle, data[("test", src)][0], data[("test", src)][3])
        summary["needle_test"][src] = {"angle_error_median_deg": round(med, 2), "angle_error_p90_deg": round(p90, 2)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
