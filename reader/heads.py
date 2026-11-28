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
from head_math import (CHARS, END, SIDE, SLOTS, WINDOW, _ray_sum, decode, needle_angle,  # noqa: F401 (moved; kept importable from here)
                       peaks, tip_window, window)

# ---------------------------------------------------------------- number reader (train_reader.py)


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


# ---------------------------------------------------------------- unit (train_unit.py)

class UnitHead(nn.Module):
    """Which unit the dial is in, from its 32x32 features: a few attention queries, then the classes."""

    def __init__(self, dims: int = 768, hidden: int = 256, classes: int = 26, queries: int = 2):
        super().__init__()
        self.proj = nn.Linear(dims, hidden)
        self.queries = mx.random.normal((queries, hidden)) * 0.02
        self.out = nn.Sequential(nn.Linear(queries * hidden, hidden), nn.GELU(), nn.Linear(hidden, classes))

    def __call__(self, f):
        x = self.proj(f.astype(mx.float32))
        att = mx.softmax((self.queries[None] @ x.transpose(0, 2, 1)) / np.sqrt(x.shape[-1]), axis=-1)
        z = (att @ x).reshape(x.shape[0], -1)
        return self.out(z)


# ---------------------------------------------------------------- tip window (train_tipwin.py)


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
