"""A head that reads one printed scale number from a small window around it.

Why: the built-in text recognition skips lone short numbers on scales ("0 1 2
3 4 5" on a panel meter came out as nothing) and loses decimal points ("2.5"
-> "25"); HISTORY.md, steps 16-17. This head is trained on exactly such
labels.

Input: a square window around the number, its side 0.2 x the dial face width,
resized to 512, through the same frozen SigLIP; features pooled 2x2 to 16x16.
Output: 6 slots, each one character out of 0-9 . - or "end" ("2.5" = 2 . 5
end end end). Each slot attends over the 256 cells with its own learned
query. Loss: cross-entropy over the slots.

Labels: the generator writes every printed number's text and place (synth,
synth2). Up to 3 numbers per dial for training (~10 000 windows).

Real windows (backlog N9, build_reader_windows.py): with --real, teacher-
labelled windows from real photos join the training (repeated --real-repeat
times; at most --real-cap per label text, so "1.0" does not drown the rest)
and their valid part is reported too.

usage: train_reader.py --out runs/<name> [--epochs 40] [--limit N] [--real data/reader-real]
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
from mlx_vlm import load
from PIL import Image
from train_fraction import pooled

ROOT = Path(__file__).resolve().parent.parent
CHARS = "0123456789.-"
END = len(CHARS)
SLOTS = 6
WINDOW = 0.2  # share of the dial face width


def encode_text(text: str) -> list[int]:
    t = text.replace("−", "-")[:SLOTS]
    ids = [CHARS.index(c) for c in t if c in CHARS]
    return ids + [END] * (SLOTS - len(ids))


def decode(ids) -> str:
    out = ""
    for i in ids:
        if i == END:
            break
        out += CHARS[i]
    return out


class NumberReader(nn.Module):
    def __init__(self, dims: int = 768, hidden: int = 256):
        super().__init__()
        self.proj = nn.Linear(dims, hidden)
        self.mix = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1)
        self.queries = mx.random.normal((SLOTS, hidden)) * 0.02
        self.key = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, END + 1)

    def __call__(self, f: mx.array) -> mx.array:
        """[B, 16, 16, 768] -> [B, SLOTS, classes] logits."""
        b = f.shape[0]
        h = nn.gelu(self.proj(f.astype(mx.float32)))
        h = (nn.gelu(self.mix(h)) + h).reshape(b, 256, -1)
        k = self.key(h)
        att = mx.softmax((self.queries[None] @ k.transpose(0, 2, 1)) / 16.0, axis=-1)  # [B, SLOTS, 256]
        return self.out(att @ h)


def window(frame: Image.Image, x: float, y: float, face_w: float) -> Image.Image:
    half = WINDOW * face_w / 2
    return frame.crop((int(x - half), int(y - half), int(x + half), int(y + half))).resize((512, 512), Image.LANCZOS)


def items(folder: str, split: str, per_dial: int, rng: random.Random):
    out = []
    base = ROOT / "data" / folder
    for l in (base / f"{split}.jsonl").read_text().splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        labels = list(r["labels"])
        rng.shuffle(labels)
        for value, text, x, y in labels[:per_dial]:
            out.append({"frame": base / r["image"], "x": x, "y": y, "face_w": r["face_box"][2], "text": text})
    return out


def degrade(img: Image.Image, rng: random.Random) -> Image.Image:
    """Shooting conditions where real photos fail most (RPM-10K test: blur,
    low light, over-exposure, dirty glass, glare): one to three of blur,
    darkening or over-exposure, low contrast, a glare spot, noise, JPEG."""
    from PIL import ImageDraw, ImageEnhance, ImageFilter
    import io as _io
    ops = rng.sample(["blur", "dark", "bright", "contrast", "glare", "noise", "jpeg"], rng.randint(1, 3))
    for op in ops:
        if op == "blur":
            img = img.filter(ImageFilter.GaussianBlur(rng.uniform(1.5, 6.0)))
        elif op == "dark":
            img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.25, 0.6))
        elif op == "bright":
            img = ImageEnhance.Brightness(img).enhance(rng.uniform(1.4, 2.0))
        elif op == "contrast":
            img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.35, 0.7))
        elif op == "glare":
            over = Image.new("L", img.size, 0)
            cx, cy, r = rng.uniform(0, 512), rng.uniform(0, 512), rng.uniform(60, 220)
            ImageDraw.Draw(over).ellipse([cx - r, cy - r * 0.6, cx + r, cy + r * 0.6], fill=int(rng.uniform(90, 200)))
            img = Image.composite(Image.new("RGB", img.size, (255, 255, 250)), img, over.filter(ImageFilter.GaussianBlur(r / 3)))
        elif op == "noise":
            a = np.asarray(img, dtype=np.float32) + np.random.default_rng(rng.randint(0, 10**9)).normal(0, rng.uniform(6, 20), (512, 512, 3))
            img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        else:
            buf = _io.BytesIO(); img.save(buf, "JPEG", quality=rng.randint(12, 35)); buf.seek(0); img = Image.open(buf).convert("RGB")
    return img


def encode_items(vision, its, jitter, tag, aug=0.0):
    rng = random.Random(3)
    feats, ys = [], []
    t0 = time.time()
    cache = {}
    for n, it in enumerate(its, 1):
        if it["frame"] not in cache:
            cache.clear()
            cache[it["frame"]] = Image.open(it["frame"]).convert("RGB")
        fr = cache[it["frame"]]
        dx = rng.uniform(-0.15, 0.15) * WINDOW * it["face_w"] if jitter else 0.0
        dy = rng.uniform(-0.15, 0.15) * WINDOW * it["face_w"] if jitter else 0.0
        win = window(fr, it["x"] + dx, it["y"] + dy, it["face_w"] * (rng.uniform(0.85, 1.2) if jitter else 1.0))
        if aug and rng.random() < aug:
            win = degrade(win, rng)
        f = pooled(vision, win)
        mx.eval(f)
        feats.append(f)
        ys.append(encode_text(it["text"]))
        if n % 1000 == 0 or n == len(its):
            print(f"features {tag}: {n}/{len(its)}  ({time.time() - t0:.0f} s)", flush=True)
    return mx.stack(feats), mx.array(np.array(ys, np.int32))


def exact(head, f, y, texts=None):
    pred = np.array(mx.argmax(head(f), axis=-1))
    true = np.array(y)
    return float(np.mean([decode(p) == decode(t) for p, t in zip(pred, true)]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--real", help="folder with teacher-labelled real windows (train.jsonl, valid.jsonl)")
    ap.add_argument("--real-repeat", type=int, default=2)
    ap.add_argument("--real-cap", type=int, default=150)
    ap.add_argument("--aug", type=float, default=0.0, help="share of training windows with blur / light / glare / noise / JPEG")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    train = items("synth", "train", 2, rng) + items("synth2", "train", 3, rng)
    valid = items("synth", "valid", 2, rng)
    test = items("synth", "test", 2, rng) + items("synth2", "test", 2, rng)
    real_valid = []
    if args.real:
        def load_real(part):
            return [dict(json.loads(l), frame=Path(json.loads(l)["frame"])) for l in (Path(args.real) / f"{part}.jsonl").read_text().splitlines() if l.strip()]
        real_train = load_real("train")
        rng.shuffle(real_train)
        per_text, kept = {}, []
        for it in real_train:
            if per_text.get(it["text"], 0) < args.real_cap:
                per_text[it["text"]] = per_text.get(it["text"], 0) + 1
                kept.append(it)
        train += kept * args.real_repeat
        real_valid = load_real("valid")
        print(f"real windows: {len(kept)} kept for training (x{args.real_repeat}), {len(real_valid)} for validation", flush=True)
    if args.limit:
        train, valid, test = train[: args.limit], valid[: args.limit], test[: args.limit]
        real_valid = real_valid[: args.limit]
    model, _ = load("mlx-community/SmolVLM-256M-Instruct-bf16")
    vision = model.vision_model
    tf, ty = encode_items(vision, train, True, "train", args.aug)
    vf, vy = encode_items(vision, valid, False, "valid")
    sf, sy = encode_items(vision, test, False, "test")
    rf, ry = encode_items(vision, real_valid, False, "real valid") if real_valid else (None, None)
    del model
    head = NumberReader()
    opt = optim.AdamW(learning_rate=1e-3, weight_decay=1e-4)

    def loss_fn(h, f, y):
        return nn.losses.cross_entropy(h(f), y, reduction="mean")

    step = nn.value_and_grad(head, loss_fn)
    n = tf.shape[0]
    for epoch in range(1, args.epochs + 1):
        order = np.random.default_rng(epoch).permutation(n)
        for i in range(0, n, 64):
            idx = mx.array(order[i : i + 64])
            loss, grads = step(head, tf[idx], ty[idx])
            opt.update(head, grads)
            mx.eval(head.parameters(), opt.state)
        if epoch % 5 == 0 or epoch == 1:
            extra = f", real {exact(head, rf, ry):.1%}" if rf is not None else ""
            print(f"epoch {epoch:3d}  loss {loss.item():.4f}  valid: whole number right {exact(head, vf, vy):.1%}{extra}", flush=True)
    head.save_weights(str(out / "reader.safetensors"))
    summary = {"what": "number-reader head (6 character slots)", "train_windows": int(n),
               "test_whole_number_right": round(exact(head, sf, sy), 3), "test_windows": int(sf.shape[0]),
               "real": args.real, "real_valid_whole_number_right": round(exact(head, rf, ry), 3) if rf is not None else None,
               "real_valid_windows": len(real_valid), "aug": args.aug}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
