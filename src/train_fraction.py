"""A head that says directly where the needle is along the scale, as a share
from 0 (scale start) to 1 (scale end) — no points, no numbers.

Two uses: a second, independent opinion for the router (if it disagrees with
the share given by the points, the reading is suspect), and, where the range
is known, a reading of its own.

Same frozen SigLIP features, pooled 2x2 to a 16x16 grid (a share of the scale
does not need fine detail; four times less memory), a 3x3 mix, attention
pooling over the grid, a small MLP and a sigmoid. L1 loss.

Labels need no points, only value and range, so real photos come in directly:
  meter    the drawn gauge set (data/sft-crop: cut-outs, value, low, high)
  synth    generated dials (value, low, high)
  synth2   generated dials, second batch
  rpm      RPM-10K training photos read by the reader (cut-out = the reader's
           own dial box), share = (reading - low) / (high - low) from the
           labels; split by photo: 85% train, 5% valid, 10% test
           (license "TBD": measuring only, no published weights)

usage: train_fraction.py --out runs/<name> [--sources meter synth synth2 rpm] [--epochs 40] [--limit N]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from full_pipeline import encode
from mlx_vlm import load
from PIL import Image
from prepare import crop_box
from train_heads import jittered

ROOT = Path(__file__).resolve().parent.parent
RPM_RUN = ROOT / "runs" / "2026-11-23_rpm-train-read"


class FractionHead(nn.Module):
    def __init__(self, dims: int = 768, hidden: int = 256):
        super().__init__()
        self.proj = nn.Linear(dims, hidden)
        self.mix = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1)
        self.attn = nn.Linear(hidden, 1)
        self.fc1 = nn.Linear(hidden, 128)
        self.fc2 = nn.Linear(128, 1)

    def __call__(self, f: mx.array) -> mx.array:
        """[B, 16, 16, 768] -> [B] share of the scale."""
        b = f.shape[0]
        h = nn.gelu(self.proj(f.astype(mx.float32)))
        h = (nn.gelu(self.mix(h)) + h).reshape(b, 256, -1)
        w = mx.softmax(self.attn(h)[..., 0], axis=1)
        pooled = (w[..., None] * h).sum(axis=1)
        return mx.sigmoid(self.fc2(nn.gelu(self.fc1(pooled))))[..., 0]


def pooled(vision, crop: Image.Image) -> mx.array:
    f = encode(vision, crop)[0].reshape(32, 32, 768).astype(mx.float32)
    f = f.reshape(16, 2, 16, 2, 768).mean(axis=(1, 3))
    return f.astype(mx.float16)


def share(value, low, high):
    return float(np.clip((value - low) / (high - low), 0.0, 1.0)) if high != low else None


def meter_items(split):
    out = []
    for l in (ROOT / "data" / "sft-crop" / f"{split}.jsonl").read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            out.append({"kind": "cut", "path": ROOT / "data" / "sft-crop" / r["image"], "share": share(r["value"], r["low"], r["high"])})
    return out


def synth_items(folder):
    def f(split):
        out = []
        for l in (ROOT / "data" / folder / f"{split}.jsonl").read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                out.append({"kind": "frame", "path": ROOT / "data" / folder / r["image"], "face_box": r["face_box"],
                            "share": share(r["value"], r["low"], r["high"])})
        return out
    return f


def rpm_items(split):
    if not (RPM_RUN / "answers.jsonl").exists():
        return []
    span = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*[-~]\s*(-?\d+(?:\.\d+)?)\s*$")
    ranges = {}
    for d in json.loads((ROOT / "data" / "RPM-10K" / "RPM-10K" / "labels" / "train.json").read_text()):
        m = span.match(str(d.get("range", "")))
        if m:
            ranges[d["image"]] = (float(m.group(1)), float(m.group(2)))
    out = []
    for l in (RPM_RUN / "answers.jsonl").read_text().splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        if r["id"] not in ranges:
            continue
        h = int(hashlib.md5(r["id"].encode()).hexdigest(), 16) % 100
        part = "train" if h < 85 else ("valid" if h < 90 else "test")
        if part != split:
            continue
        lo, hi = ranges[r["id"]]
        out.append({"kind": "box", "path": ROOT / "data" / "RPM-10K" / "RPM-10K" / "images" / r["id"],
                    "dial_box": r["steps"]["dial_box"], "share": share(r["reading"], lo, hi)})
    return out


SOURCES = {"meter": meter_items, "synth": synth_items("synth"), "synth2": synth_items("synth2"), "rpm": rpm_items}


def cut(it, rng, jitter):
    img = Image.open(it["path"]).convert("RGB")
    if it["kind"] == "cut":
        return img.resize((512, 512))
    if it["kind"] == "frame":
        w, h = img.size
        left, top, right, _ = crop_box(jittered(it["face_box"], rng) if jitter else it["face_box"], w, h)
        return img.crop((left, top, right, top + (right - left))).resize((512, 512), Image.LANCZOS)
    # the reader's own box, in the padded square photo
    ox = oy = 0
    if img.width != img.height:
        side = max(img.size)
        ox, oy = (side - img.width) // 2, (side - img.height) // 2
        mean = tuple(int(v) for v in np.asarray(img).reshape(-1, 3).mean(0))
        sq = Image.new("RGB", (side, side), mean)
        sq.paste(img, (ox, oy))
        img = sq
    x0, y0, x1, y1 = it["dial_box"]
    return img.crop((x0 + ox, y0 + oy, x1 + ox, y1 + oy)).resize((512, 512), Image.LANCZOS)


def encode_items(vision, items, jitter, tag):
    rng = random.Random(2)
    feats, ys = [], []
    t0 = time.time()
    for n, it in enumerate(items, 1):
        f = pooled(vision, cut(it, rng, jitter))
        mx.eval(f)
        feats.append(f)
        ys.append(it["share"])
        if n % 500 == 0 or n == len(items):
            print(f"features {tag}: {n}/{len(items)}  ({time.time() - t0:.0f} s)", flush=True)
    return mx.stack(feats), mx.array(np.array(ys, np.float32))


def errors(head, f, y):
    e = np.abs(np.array(head(f)) - np.array(y))
    return {"median": round(float(np.median(e)), 4), "within_2pct": round(float(np.mean(e <= 0.02)), 3),
            "within_5pct": round(float(np.mean(e <= 0.05)), 3), "n": int(len(e))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sources", nargs="+", default=["meter", "synth", "synth2", "rpm"])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=64)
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
            items = [it for it in SOURCES[src](split) if it["share"] is not None]
            items = items[: args.limit] if args.limit else items
            if items:
                data[(split, src)] = encode_items(vision, items, jitter=split == "train", tag=f"{split}/{src}")
    del model
    train_f = mx.concatenate([data[("train", s)][0] for s in args.sources if ("train", s) in data])
    train_y = mx.concatenate([data[("train", s)][1] for s in args.sources if ("train", s) in data])
    mx.eval(train_f, train_y)
    for s in args.sources:
        data.pop(("train", s), None)
    mx.clear_cache()

    head = FractionHead()
    opt = optim.AdamW(learning_rate=args.lr, weight_decay=1e-4)
    step = nn.value_and_grad(head, lambda h, f, y: mx.abs(h(f) - y).mean())
    n = train_f.shape[0]
    for epoch in range(1, args.epochs + 1):
        order = np.random.default_rng(epoch).permutation(n)
        for i in range(0, n, args.batch):
            idx = mx.array(order[i : i + args.batch])
            loss, grads = step(head, train_f[idx], train_y[idx])
            opt.update(head, grads)
            mx.eval(head.parameters(), opt.state)
        if epoch % 5 == 0 or epoch == 1:
            parts = [f"{s} {errors(head, *data[('valid', s)])['median']:.3f}" for s in args.sources if ("valid", s) in data]
            print(f"epoch {epoch:3d}  loss {loss.item():.4f}  valid median error (share of scale): " + ", ".join(parts), flush=True)
    head.save_weights(str(out / "fraction.safetensors"))
    summary = {"what": "share-of-scale head", "sources": args.sources, "train": int(n),
               "test": {s: errors(head, *data[("test", s)]) for s in args.sources if ("test", s) in data}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
