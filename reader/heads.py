"""The heads the reader runs with, and the small helpers around them.

The training scripts (train_*.py) import these definitions from here, so reading a gauge needs no
training code. Moved here unchanged from those scripts.
"""

from __future__ import annotations

import copy

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from full_pipeline import encode
from keypoints import GRID, Head
from PIL import Image

# ---------------------------------------------------------------- number reader (train_reader.py)

CHARS = "0123456789.-"
END = len(CHARS)
SLOTS = 6
WINDOW = 0.2  # share of the dial face width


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


# ---------------------------------------------------------------- number map and needle line (train_numbers.py)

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


# ---------------------------------------------------------------- tip window (train_tipwin.py)

SIDE = 0.5  # window side, share of the face width


def tip_window(frame: Image.Image, cx: float, cy: float, face_w: float, side: float = SIDE):
    half = side * face_w / 2
    box = (cx - half, cy - half, cx + half, cy + half)
    return frame.crop(tuple(int(round(v)) for v in box)).resize((512, 512), Image.LANCZOS), box


# ---------------------------------------------------------------- whole-dial features (train_fraction.py)

def pooled(vision, crop: Image.Image) -> mx.array:
    f = encode(vision, crop)[0].reshape(32, 32, 768).astype(mx.float32)
    f = f.reshape(16, 2, 16, 2, 768).mean(axis=(1, 3))
    return f.astype(mx.float16)


# ---------------------------------------------------------------- encoder tail, an experiment, off by default (train_tail.py)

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
