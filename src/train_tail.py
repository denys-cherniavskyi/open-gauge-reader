"""Points head with the last layers of the vision encoder trained too: an experiment, not in
the released build (docs/story.md, section 6.4). A hundred real labelled photos do not move
the points head on the frozen encoder (it memorises them); the limit looks like the
representation. Here the encoder is cut in two: the first layers stay frozen and their
output is computed once per training cut-out (as the features are now); the last K
layers, the final layer norm and the 4-point head learn together, from the released
4-point head and the encoder's own weights.

Data, crops, jitter and targets as train_heads.py (--sources, --limit, --hand2-repeat);
the loss as there (mean absolute error, unlabelled points NaN). Each epoch: median
pixel error of the pivot and the tip on the valid parts. The other heads of the reader
(dial, numbers, needle line, tip window) keep the frozen encoder; reader.py --points4-tail
runs this tail on the same cut-out for the 4 points only.

usage: train_tail.py --out runs/<name> [--k 4] [--sources meter synth hand hand2] [--epochs 8] [--lr 3e-5]
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import train_heads as th
from keypoints import NAMES, Head
from mlx.utils import tree_flatten
from mlx_vlm import load
from PIL import Image
from prepare import crop_box

ROOT = Path(__file__).resolve().parent.parent
MODEL = "mlx-community/SmolVLM-256M-Instruct-bf16"


def prefix(vision, image: Image.Image, k: int) -> mx.array:
    """Output of the encoder's first (n - k) layers for a 512x512 cut-out: [1024, 768]."""
    x = np.asarray(image.convert("RGB").resize((512, 512)), dtype=np.float32)
    h = vision.embeddings(mx.array((x / 255.0 - 0.5) / 0.5)[None].astype(mx.bfloat16), None)
    h = h.astype(vision.embeddings.patch_embedding.weight.dtype)
    for layer in vision.encoder.layers[: len(vision.encoder.layers) - k]:
        h = layer(h, mask=None)
    return h[0]


class Tail(nn.Module):
    """Last k encoder layers + final layer norm + 4-point head."""

    def __init__(self, vision, k: int, head: Head):
        super().__init__()
        self.layers = [copy.deepcopy(l) for l in vision.encoder.layers[len(vision.encoder.layers) - k:]]
        self.norm = copy.deepcopy(vision.post_layernorm)
        self.head = head

    def features(self, h: mx.array) -> mx.array:
        for layer in self.layers:
            h = layer(h, mask=None)
        return self.norm(h)

    def __call__(self, h: mx.array) -> mx.array:
        return self.head(self.features(h))


def distort(image: Image.Image, pts: np.ndarray, rng: random.Random):
    """Shapes and looks seen often in real photos (shifts,
    distortions, turns): turn (+-20 deg), tilt (perspective, corners moved up to 6%), then blur, noise,
    brightness / contrast and JPEG. pts: [k, 2] in 0-1 of the 512 cut-out; a point pushed
    outside the cut-out becomes NaN (left out of the loss)."""
    import io

    import cv2
    from PIL import ImageEnhance, ImageFilter
    a = np.asarray(image, dtype=np.uint8)
    side = a.shape[0]
    src = np.float32([[0, 0], [side, 0], [side, side], [0, side]])
    th = math.radians(rng.uniform(-20, 20))
    c = side / 2
    rot = [[c + (x - c) * math.cos(th) - (y - c) * math.sin(th), c + (x - c) * math.sin(th) + (y - c) * math.cos(th)] for x, y in src]
    dst = np.float32([[x + rng.uniform(-0.06, 0.06) * side, y + rng.uniform(-0.06, 0.06) * side] for x, y in rot])
    H = cv2.getPerspectiveTransform(src, dst)
    mean = tuple(int(v) for v in a.reshape(-1, 3).mean(0))
    a = cv2.warpPerspective(a, H, (side, side), borderMode=cv2.BORDER_CONSTANT, borderValue=mean)
    q = pts.copy()
    ok = ~np.isnan(q).any(1)
    if ok.any():
        moved = cv2.perspectiveTransform((q[ok] * side).reshape(-1, 1, 2).astype(np.float32), H).reshape(-1, 2) / side
        q[ok] = moved
    q[(q < 0).any(1) | (q > 1).any(1)] = np.nan
    im = Image.fromarray(a)
    if not PHOTOMETRIC:
        return im, q
    im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.7, 1.3))
    im = ImageEnhance.Contrast(im).enhance(rng.uniform(0.7, 1.3))
    if rng.random() < 0.4:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.5)))
    if rng.random() < 0.3:
        arr = np.asarray(im, dtype=np.float32) + np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(2, 8), (side, side, 3))
        im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if rng.random() < 0.4:
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=rng.randrange(30, 90))
        im = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    return im, q


AUGMENT = 0.0  # share of training cut-outs distorted (--augment)
PHOTOMETRIC = True  # also blur, noise, brightness / contrast, JPEG (--no-photometric: turn and tilt only)


def cache(vision, rows, k, jitter, tag):
    """Like train_heads.encode_all for points, keeping the frozen prefix instead of the features."""
    rng = random.Random(0)
    feats, targets = [], []
    start = time.time()
    for n, r in enumerate(rows, 1):
        frame = Image.open(r["frame"]).convert("RGB")
        face_box, pts = list(r["face_box"]), list(r["points"])
        if frame.width != frame.height:
            side = max(frame.size)
            ox, oy = (side - frame.width) // 2, (side - frame.height) // 2
            mean = tuple(int(v) for v in np.asarray(frame).reshape(-1, 3).mean(0))
            square = Image.new("RGB", (side, side), mean)
            square.paste(frame, (ox, oy))
            frame = square
            face_box = [face_box[0] + ox, face_box[1] + oy, face_box[2], face_box[3]]
            pts = [(x + ox, y + oy) for x, y in pts]
        w, h = frame.size
        left, top, right, _ = crop_box(th.jittered(face_box, rng) if jitter else face_box, w, h)
        side = right - left
        image = frame.crop((left, top, right, top + side)).resize((512, 512), Image.LANCZOS)
        tgt = np.array([[(x - left) / side, (y - top) / side] for x, y in pts], dtype=np.float32)[:4]
        if jitter and AUGMENT and rng.random() < AUGMENT:
            image, tgt = distort(image, tgt, rng)
        targets.append(tgt)
        f = prefix(vision, image, k)
        mx.eval(f)
        feats.append(f)
        if n % 250 == 0 or n == len(rows):
            print(f"prefix {tag}: {n}/{len(rows)}  ({time.time() - start:.0f} s)", flush=True)
    return mx.stack(feats), mx.array(np.stack(targets))


def px(model, f, t, batch=16):
    preds = []
    for i in range(0, f.shape[0], batch):
        p = model(f[i:i + batch].astype(mx.float32))
        mx.eval(p)
        preds.append(np.array(p))
    err = np.sqrt(((np.concatenate(preds) - np.array(t)) ** 2).sum(-1)) * 512
    return {NAMES[i]: round(float(np.nanmedian(err[:, i])), 1) for i in (2, 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=4, help="encoder layers to train (from the end)")
    ap.add_argument("--sources", nargs="+", default=["meter", "synth", "hand", "hand2"])
    ap.add_argument("--limit", type=int, default=1200)
    ap.add_argument("--hand2-repeat", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--init", default="runs/2026-11-24_points-hand4-head/points4.safetensors")
    ap.add_argument("--augment", type=float, default=0.0, help="share of training cut-outs turned, tilted, blurred, ... (distort)")
    ap.add_argument("--no-photometric", action="store_true", help="distortions: turn and tilt only (no blur, noise, colour, JPEG)")
    args = ap.parse_args()
    global AUGMENT, PHOTOMETRIC
    AUGMENT = args.augment
    PHOTOMETRIC = not args.no_photometric
    th.HAND_TIP_ONLY = True
    th.HAND2_REPEAT = args.hand2_repeat
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model, _ = load(MODEL)
    vision = model.vision_model
    data = {}
    for split in ("train", "valid"):
        for src in args.sources:
            rows = th.SOURCES[src](split)
            rows = rows[: args.limit] if args.limit else rows
            if rows:
                data[(split, src)] = cache(vision, rows, args.k, jitter=(split == "train"), tag=f"{split}/{src}")
    head = Head(points=4)
    head.load_weights(str(ROOT / args.init))
    tail = Tail(vision, args.k, head)
    tail.set_dtype(mx.float32)
    del model, vision
    train_f = mx.concatenate([data[("train", s)][0] for s in args.sources if ("train", s) in data])
    train_t = mx.concatenate([data[("train", s)][1] for s in args.sources if ("train", s) in data])
    for s in args.sources:
        data.pop(("train", s), None)
    mx.clear_cache()
    n = train_f.shape[0]
    print(f"train cut-outs {n}; trainable parameters {sum(v.size for _, v in tree_flatten(tail.trainable_parameters())) / 1e6:.1f} M", flush=True)

    def loss_fn(m, f, t):
        valid = ~mx.isnan(t)
        err = mx.where(valid, mx.abs(m(f.astype(mx.float32)) - mx.where(valid, t, 0.0)), 0.0)
        return err.sum() / mx.maximum(valid.sum(), 1)

    step = nn.value_and_grad(tail, loss_fn)
    steps = args.epochs * ((n + args.batch - 1) // args.batch)
    warm = min(200, steps // 5)
    schedule = optim.join_schedules([optim.linear_schedule(0.0, args.lr, warm), optim.cosine_decay(args.lr, max(steps - warm, 1))], [warm])
    optimizer = optim.AdamW(learning_rate=schedule, weight_decay=1e-4)
    log = []
    report = lambda e, loss: {"epoch": e, "loss": loss, **{src: px(tail, f, t) for (sp, src), (f, t) in data.items() if sp == "valid"}}  # noqa: E731
    r0 = report(0, None)
    print(json.dumps(r0), flush=True)
    log.append(r0)
    best = None
    for epoch in range(1, args.epochs + 1):
        order = np.random.default_rng(epoch).permutation(n)
        t0, losses = time.time(), []
        for i in range(0, n, args.batch):
            idx = mx.array(order[i:i + args.batch])
            loss, grads = step(tail, train_f[idx], train_t[idx])
            optimizer.update(tail, grads)
            mx.eval(tail.parameters(), optimizer.state)
            losses.append(loss.item())
        r = report(epoch, round(float(np.mean(losses)), 5))
        r["seconds"] = round(time.time() - t0)
        print(json.dumps(r), flush=True)
        log.append(r)
        # keep the epoch with the best real-photo tip (hand + hand2 valid), else the last
        real = [r[s]["tip"] for s in ("hand", "hand2") if s in r]
        key = float(np.mean(real)) if real else -epoch
        if best is None or key < best:
            best = key
            tail.save_weights(str(out / "tail.safetensors"))
            (out / "best.json").write_text(json.dumps(r) + "\n")
    (out / "log.json").write_text(json.dumps({"k": args.k, "sources": args.sources, "limit": args.limit, "lr": args.lr, "log": log}, indent=1) + "\n")
    print("saved", out / "tail.safetensors", flush=True)


if __name__ == "__main__":
    main()
