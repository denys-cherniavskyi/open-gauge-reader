"""Step 0 of the decomposed reader: find the dial in the full camera frame.

Same recipe as the keypoint head: SmolVLM-256M's vision encoder, frozen, on the
whole frame scaled to 512x512, plus a small trained head that places two
points, the top-left and bottom-right corners of the dial face (the dataset's
face_plate box). The box then goes through the same crop as prepare.py, so the
later steps see a crop made from a found dial instead of the answer key.

usage: find_dial.py --out runs/<name> [--epochs 300]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

if importlib.util.find_spec("mlx"):  # training needs MLX; without it (the Linux CI) face_box, corners and iou still import
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from keypoints import Head, features
    from mlx_vlm import load


def face_box(source: Path, rid: str) -> tuple[list[float], tuple[int, int]]:
    annotation = json.loads((source / f"{rid}.json").read_text())
    face = next(o for o in annotation if o["category_name"] == "face_plate")
    size = Image.open(source / f"{rid}.png").size
    return face["bbox"], size


def corners(box: list[float], size: tuple[int, int]) -> np.ndarray:
    x, y, w, h = box
    return np.array([[x / size[0], y / size[1]], [(x + w) / size[0], (y + h) / size[1]]], dtype=np.float32)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    (ax0, ay0), (ax1, ay1) = a
    (bx0, by0), (bx1, by1) = b
    ix = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    iy = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = ix * iy
    union = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / union if union > 0 else 0.0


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
    ids = {
        name: [json.loads(l)["id"] for l in (data / f"{name}.jsonl").read_text().splitlines() if l.strip()]
        for name in (("test",) if args.head else ("train", "valid", "test"))
    }

    model, _ = load(args.model)
    vision = model.vision_model
    feats, targets = {}, {}
    for name, rows in ids.items():
        start = time.time()
        fs, ts = [], []
        for n, rid in enumerate(rows, 1):
            f = features(vision, source / f"{rid}.png")
            mx.eval(f)
            fs.append(f)
            ts.append(corners(*face_box(source, rid)))
            if n % 200 == 0 or n == len(rows):
                print(f"features {name}: {n}/{len(rows)}  ({time.time() - start:.0f} s)", flush=True)
        feats[name], targets[name] = mx.stack(fs), mx.array(np.stack(ts))
    del model

    head = Head(points=2)
    if args.head:
        head.load_weights(args.head)
        args.epochs = 0
    optimizer = optim.AdamW(learning_rate=args.lr, weight_decay=1e-4)

    def loss_fn(h, f, t):
        return mx.abs(h(f) - t).mean()

    step = nn.value_and_grad(head, loss_fn)
    n = feats["train"].shape[0] if "train" in feats else 0
    for epoch in range(1, args.epochs + 1):
        order = np.random.default_rng(epoch).permutation(n)
        for i in range(0, n, args.batch):
            idx = mx.array(order[i : i + args.batch])
            loss, grads = step(head, feats["train"][idx], targets["train"][idx])
            optimizer.update(head, grads)
            mx.eval(head.parameters(), optimizer.state)
        if epoch % 25 == 0 or epoch == 1:
            pred, true = np.array(head(feats["valid"])), np.array(targets["valid"])
            ious = [iou(p, t) for p, t in zip(pred, true)]
            print(f"epoch {epoch:4d}  train L1 {loss.item():.4f}  valid box overlap (IoU): median {np.median(ious):.3f}, "
                  f"share >= 0.9: {np.mean(np.array(ious) >= 0.9):.0%}", flush=True)
    if not args.head:
        head.save_weights(str(out / "head.safetensors"))

    pred, true = np.array(head(feats["test"])), np.array(targets["test"])
    ious = [iou(p, t) for p, t in zip(pred, true)]
    summary = {
        "what": "step 0: frozen SigLIP on the full frame + trained head finds the dial face box",
        "n": len(ious),
        "iou_median": round(float(np.median(ious)), 3),
        "iou_share_ge_0.9": round(float(np.mean(np.array(ious) >= 0.9)), 3),
        "iou_share_ge_0.75": round(float(np.mean(np.array(ious) >= 0.75)), 3),
        "iou_min": round(float(np.min(ious)), 3),
    }
    with (out / "boxes.jsonl").open("w") as f:
        for rid, p, t, v in zip(ids["test"], pred, true, ious):
            f.write(json.dumps({"id": rid, "pred": p.round(4).tolist(), "true": t.round(4).tolist(), "iou": round(float(v), 3)}) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
