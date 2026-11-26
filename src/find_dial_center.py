"""Step 0, second version: find the dial as a centre plus a size.

Why: the first version (find_dial.py) placed the two box corners with a
soft-argmax over the 32x32 grid. Corners lie on the background, so on hard
frames both heatmaps smear toward the middle and the box collapses (7 of 302
test frames with IoU < 0.3, sizes down to 0-30% of the dial).

Here the head finds the centre of the dial face, which lies on the dial, the
same way the keypoint head finds the needle's pivot; every grid cell also
predicts the dial size (log of the box side), and the size is read at the
centre: averaged with the same weights the centre uses. Square box =
centre +- size / 2.

usage: find_dial_center.py --out runs/<name> [--epochs 300]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from find_dial import face_box, iou
from keypoints import GRID, features
from mlx_vlm import load


class CenterSize(nn.Module):
    def __init__(self, dims: int = 768, hidden: int = 256):
        super().__init__()
        self.proj = nn.Linear(dims, hidden)
        self.mix = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1)
        self.center = nn.Linear(hidden, 1)
        self.size = nn.Linear(hidden, 1)
        centers = (mx.arange(GRID, dtype=mx.float32) + 0.5) / GRID
        self.xs = mx.tile(centers[None, :], (GRID, 1)).reshape(-1)
        self.ys = mx.tile(centers[:, None], (1, GRID)).reshape(-1)

    def __call__(self, f: mx.array) -> mx.array:
        """[B, 1024, 768] -> [B, 3]: centre x, centre y (fractions), log side."""
        b = f.shape[0]
        h = nn.gelu(self.proj(f.astype(mx.float32))).reshape(b, GRID, GRID, -1)
        h = (nn.gelu(self.mix(h)) + h).reshape(b, GRID * GRID, -1)
        w = mx.softmax(self.center(h)[..., 0], axis=1)  # [B, 1024]
        x = (w * self.xs[None]).sum(axis=1)
        y = (w * self.ys[None]).sum(axis=1)
        log_side = (w * self.size(h)[..., 0]).sum(axis=1)
        return mx.stack([x, y, log_side], axis=-1)


def target(box: list[float], size: tuple[int, int]) -> np.ndarray:
    x, y, w, h = box
    side = max(w / size[0], h / size[1])
    return np.array([(x + w / 2) / size[0], (y + h / 2) / size[1], np.log(side)], dtype=np.float32)


def to_corners(p: np.ndarray) -> np.ndarray:
    x, y, side = p[0], p[1], float(np.exp(p[2]))
    return np.array([[x - side / 2, y - side / 2], [x + side / 2, y + side / 2]], dtype=np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/sft-crop")
    ap.add_argument("--source", default="data/Meter_Reading/data")
    ap.add_argument("--model", default="mlx-community/SmolVLM-256M-Instruct-bf16")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    data, source, out = Path(args.data), Path(args.source), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ids = {
        name: [json.loads(l)["id"] for l in (data / f"{name}.jsonl").read_text().splitlines() if l.strip()]
        for name in ("train", "valid", "test")
    }
    model, _ = load(args.model)
    vision = model.vision_model
    feats, targets, true_boxes = {}, {}, {}
    for name, rows in ids.items():
        start = time.time()
        fs, ts, bs = [], [], []
        for n, rid in enumerate(rows, 1):
            f = features(vision, source / f"{rid}.png")
            mx.eval(f)
            fs.append(f)
            box, size = face_box(source, rid)
            ts.append(target(box, size))
            x, y, w, h = box
            bs.append(np.array([[x / size[0], y / size[1]], [(x + w) / size[0], (y + h) / size[1]]], dtype=np.float32))
            if n % 200 == 0 or n == len(rows):
                print(f"features {name}: {n}/{len(rows)}  ({time.time() - start:.0f} s)", flush=True)
        feats[name], targets[name], true_boxes[name] = mx.stack(fs), mx.array(np.stack(ts)), np.stack(bs)
    del model

    head = CenterSize()
    optimizer = optim.AdamW(learning_rate=args.lr, weight_decay=1e-4)

    def loss_fn(h, f, t):
        p = h(f)
        return mx.abs(p[:, :2] - t[:, :2]).mean() + 0.5 * mx.abs(p[:, 2] - t[:, 2]).mean()

    step = nn.value_and_grad(head, loss_fn)

    def overlaps(name):
        pred = np.array(head(feats[name]))
        return [iou(to_corners(p), t) for p, t in zip(pred, true_boxes[name])], pred

    n = feats["train"].shape[0]
    for epoch in range(1, args.epochs + 1):
        order = np.random.default_rng(epoch).permutation(n)
        for i in range(0, n, args.batch):
            idx = mx.array(order[i : i + args.batch])
            loss, grads = step(head, feats["train"][idx], targets["train"][idx])
            optimizer.update(head, grads)
            mx.eval(head.parameters(), optimizer.state)
        if epoch % 25 == 0 or epoch == 1:
            ious, _ = overlaps("valid")
            print(f"epoch {epoch:4d}  train loss {loss.item():.4f}  valid IoU: median {np.median(ious):.3f}, "
                  f">= 0.9: {np.mean(np.array(ious) >= 0.9):.0%}, < 0.75: {np.mean(np.array(ious) < 0.75):.0%}", flush=True)
    head.save_weights(str(out / "head.safetensors"))

    ious, pred = overlaps("test")
    ious = np.array(ious)
    with (out / "boxes.jsonl").open("w") as f:
        for rid, p, t, v in zip(ids["test"], pred, true_boxes["test"], ious):
            f.write(json.dumps({"id": rid, "pred": to_corners(p).round(4).tolist(), "true": t.round(4).tolist(), "iou": round(float(v), 3)}) + "\n")
    summary = {
        "what": "step 0 v2: frozen SigLIP on the full frame + head finds the dial centre and its size",
        "n": int(len(ious)),
        "iou_median": round(float(np.median(ious)), 3),
        "iou_share_ge_0.9": round(float(np.mean(ious >= 0.9)), 3),
        "iou_share_ge_0.75": round(float(np.mean(ious >= 0.75)), 3),
        "iou_share_lt_0.3": round(float(np.mean(ious < 0.3)), 3),
        "iou_min": round(float(ious.min()), 3),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
