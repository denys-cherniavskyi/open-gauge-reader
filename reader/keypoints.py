"""Steps 2-3 of the decomposed reader: find four points on a cropped dial.

Points (the first four as in the dataset's face_plate keypoints):
  0 max_end       end of the highest tick
  1 min_end       end of the lowest tick
  2 center        the needle's pivot
  3 tip           the needle's tip
  4 label_min     the printed number at the low end of the scale
  5 label_second  the next printed number (tells the sign of the first)
  6 label_max     the printed number at the high end

Model: SmolVLM-256M's vision encoder (SigLIP, 512x512 -> a 32x32 grid of
768-d patch features), frozen, plus a small head trained here. The head scores
every grid cell for every point; a softmax over the grid and its expected
position (soft-argmax) give the point. Features are computed once and kept in
memory, so training the head takes minutes.

Then the readings: the predicted points go through geometry.read_value with
the true scale range (step 1 is measured separately), so this measures steps
2-3 alone, on the same 302 test dials as everything else.

usage: keypoints.py [--data data/sft-crop] [--out runs/<name>] [--epochs 300]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from geometry import arc_position, read_value
from metric import relative_error, summarize
from mlx_vlm import load
from PIL import Image
from geometry import crop_box

GRID = 32
NAMES = ("max_end", "min_end", "center", "tip", "label_min", "label_second", "label_max")


def targets(row: dict, source: Path) -> np.ndarray:
    """The four points in the 512x512 crop, as fractions of its side."""
    annotation = json.loads((source / f"{row['id']}.json").read_text())
    face = next(o for o in annotation if o["category_name"] == "face_plate")
    width, height = Image.open(source / f"{row['id']}.png").size
    left, top, right, _ = crop_box(face["bbox"], width, height)
    side = right - left
    kp = face["keypoints"]
    ends = [(float(kp[i]), float(kp[i + 1])) for i in range(0, 12, 3)]
    max_end, min_end, center, _ = ends
    labels = []
    for o in annotation:
        if o["category_name"] == "scale-label":
            x, y, w, h = o["bbox"]
            labels.append((x + w / 2, y + h / 2))
    labels.sort(key=lambda q: arc_position(q, center, min_end, max_end))
    chosen = ends + [labels[0], labels[1], labels[-1]]
    return np.array([[(x - left) / side, (y - top) / side] for x, y in chosen], dtype=np.float32)


def features(vision, image_path: Path) -> mx.array:
    image = np.asarray(Image.open(image_path).convert("RGB").resize((512, 512)), dtype=np.float32)
    x = mx.array((image / 255.0 - 0.5) / 0.5)[None]
    pooled, _, _ = vision(x.astype(mx.bfloat16))
    return pooled[0].astype(mx.float16)  # [1024, 768]


class Head(nn.Module):
    def __init__(self, dims: int = 768, hidden: int = 256, points: int = len(NAMES)):
        super().__init__()
        self.proj = nn.Linear(dims, hidden)
        self.mix = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1)
        self.out = nn.Linear(hidden, points)
        centers = (mx.arange(GRID, dtype=mx.float32) + 0.5) / GRID
        self.xs = mx.tile(centers[None, :], (GRID, 1)).reshape(-1)
        self.ys = mx.tile(centers[:, None], (1, GRID)).reshape(-1)

    def cell_probs(self, f: mx.array) -> mx.array:
        """Probability of each grid cell for each point: [B, 1024, points]."""
        b = f.shape[0]
        h = nn.gelu(self.proj(f.astype(mx.float32)))  # [B, 1024, hidden]
        h = h.reshape(b, GRID, GRID, -1)
        h = nn.gelu(self.mix(h)) + h
        logits = self.out(h).reshape(b, GRID * GRID, -1)  # [B, 1024, 4]
        return mx.softmax(logits * 1.0, axis=1)

    def __call__(self, f: mx.array) -> mx.array:
        weights = self.cell_probs(f)
        x = (weights * self.xs[None, :, None]).sum(axis=1)
        y = (weights * self.ys[None, :, None]).sum(axis=1)
        return mx.stack([x, y], axis=-1)  # [B, 4, 2]

    def spread(self, f: mx.array) -> mx.array:
        """How smeared each point's probability is: root of the mean squared
        distance of the cells from the point, weighted by probability, as a
        share of the cut-out side. [B, points]. A sharp peak gives ~0.01, a
        point the head is unsure of (two places, or none) much more."""
        weights = self.cell_probs(f)
        x = (weights * self.xs[None, :, None]).sum(axis=1, keepdims=True)
        y = (weights * self.ys[None, :, None]).sum(axis=1, keepdims=True)
        d2 = (self.xs[None, :, None] - x) ** 2 + (self.ys[None, :, None] - y) ** 2
        return mx.sqrt((weights * d2).sum(axis=1))

    def peak(self, f: mx.array, k: int = 3, r: int = 2) -> mx.array:
        """Points as __call__, but point k from the strongest cell's (2r+1)^2
        neighbourhood instead of the whole map's mean: with two pointers the map
        has two peaks and its mean falls between them (seen on generated dials with set-point markers)."""
        w = np.array(self.cell_probs(f))
        out = np.array(self(f))
        for b in range(w.shape[0]):
            m = w[b, :, k].reshape(GRID, GRID)
            iy, ix = np.unravel_index(int(np.argmax(m)), m.shape)
            y0, y1, x0, x1 = max(0, iy - r), min(GRID, iy + r + 1), max(0, ix - r), min(GRID, ix + r + 1)
            sub = m[y0:y1, x0:x1]
            ys, xs = np.mgrid[y0:y1, x0:x1]
            out[b, k] = [((xs + 0.5) / GRID * sub).sum() / sub.sum(), ((ys + 0.5) / GRID * sub).sum() / sub.sum()]
        return mx.array(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/sft-crop")
    ap.add_argument("--source", default="data/Meter_Reading/data")
    ap.add_argument("--model", default="mlx-community/SmolVLM-256M-Instruct-bf16")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--head", help="evaluate a saved head instead of training one")
    args = ap.parse_args()

    data, source, out = Path(args.data), Path(args.source), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    splits = {
        name: [json.loads(l) for l in (data / f"{name}.jsonl").read_text().splitlines() if l.strip()]
        for name in (("test",) if args.head else ("train", "valid", "test"))
    }

    model, _ = load(args.model)
    vision = model.vision_model
    feats, points = {}, {}
    for name, rows in splits.items():
        start = time.time()
        fs = []
        for n, row in enumerate(rows, 1):
            f = features(vision, data / row["image"])
            mx.eval(f)
            fs.append(f)
            if n % 200 == 0 or n == len(rows):
                print(f"features {name}: {n}/{len(rows)}  ({time.time() - start:.0f} s)", flush=True)
        feats[name] = mx.stack(fs)
        points[name] = mx.array(np.stack([targets(r, source) for r in rows]))
    del model

    head = Head()
    side_px = 512
    if args.head:
        head.load_weights(args.head)
        train(head, feats, points, args, side_px, epochs=0)
    else:
        train(head, feats, points, args, side_px, epochs=args.epochs)
        head.save_weights(str(out / "head.safetensors"))
    evaluate(head, feats["test"], points["test"], splits["test"], out, side_px)


def train(head, feats, points, args, side_px: int, epochs: int) -> None:
    if not epochs:
        return
    optimizer = optim.AdamW(learning_rate=args.lr, weight_decay=1e-4)

    def loss_fn(h, f, p):
        return mx.abs(h(f) - p).mean()

    step = nn.value_and_grad(head, loss_fn)
    train_f, train_p = feats["train"], points["train"]
    n = train_f.shape[0]
    for epoch in range(1, epochs + 1):
        order = np.random.default_rng(epoch).permutation(n)
        for i in range(0, n, args.batch):
            idx = mx.array(order[i : i + args.batch])
            loss, grads = step(head, train_f[idx], train_p[idx])
            optimizer.update(head, grads)
            mx.eval(head.parameters(), optimizer.state)
        if epoch % 25 == 0 or epoch == 1:
            pred = head(feats["valid"])
            err = mx.sqrt(((pred - points["valid"]) ** 2).sum(-1)) * side_px  # [N, 4] pixels
            per_point = " ".join(f"{name} {v:.1f}" for name, v in zip(NAMES, np.median(np.array(err), axis=0)))
            print(f"epoch {epoch:4d}  train L1 {loss.item():.4f}  valid median error, px of 512: {per_point}", flush=True)



def mirror(center, min_end):
    """The upper tick end as the mirror image of the lower one across the dial's vertical.

    Gauge scales are symmetric (EN 837: 270 degrees, starting bottom-left), so
    this needs one tick end instead of two; the trained head finds the lower
    end, next to the stop pin, far more reliably than the upper one.
    """
    return (2 * center[0] - min_end[0], min_end[1])


def evaluate(head, test_f, test_p, rows, out: Path, side_px: int) -> None:
    """Steps 2-3 measured through step 4, with the true scale range."""
    pred = np.array(head(test_f)) * side_px
    true = np.array(test_p) * side_px
    results = []
    for row, p, t in zip(rows, pred, true):
        center, tip, min_end, max_end = tuple(p[2]), tuple(p[3]), tuple(p[1]), tuple(p[0])
        value = read_value(center, tip, min_end, max_end, row["low"], row["high"])
        value_m = read_value(center, tip, min_end, mirror(center, min_end), row["low"], row["high"])
        results.append(
            {
                "id": row["id"],
                "true": row["value"],
                "pred": round(value, 4),
                "error": relative_error(value, row["value"], row["low"], row["high"]),
                "pred_mirror": round(value_m, 4),
                "error_mirror": relative_error(value_m, row["value"], row["low"], row["high"]),
                "points_px": [[round(float(c), 1) for c in q] for q in p],
                "point_error_px": [round(float(math.dist(a, b)), 1) for a, b in zip(p, t)],
            }
        )
    with (out / "answers.jsonl").open("w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    errs = np.array([r["point_error_px"] for r in results])
    summary = {
        "what": f"steps 2-3: frozen SigLIP + trained head finds {len(NAMES)} points; step 4 geometry; true scale range",
        "both_tick_ends_found": summarize(results),
        "upper_end_mirrored": summarize([{"error": r["error_mirror"]} for r in results]),
        "median_point_error_px_of_512": dict(zip(NAMES, [round(float(v), 1) for v in np.median(errs, axis=0)])),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
