"""The clock head (v1.4, plan step 1): five points and the hands as directions around the centre.

Points (soft-argmax on the 32x32 grid, as the gauge points head): the centre and the 12, 3, 6 and 9 marks, for the
frontal view (clock_math.frontal). Hands: from the centre, 360 rays (one a degree), each sampling the encoder's grid
features at RADII shares of the cut-out (bilinear); a small network reads each ray's profile and says whether a hand
lies along it (a logit) and how long it is. The hands are then the peaks over the 360 rays: two or three of them,
which a single soft-argmax would average (finding v1.4-1: the tips' precision is the bottleneck). The time comes from
the peaks by geometry (clock_math.time_joint), not from classes.

MLX; the PyTorch twin is torch_heads.PolarHead (same weights).
"""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
from clock_math import BINS, peaks  # noqa: F401  (peaks: numpy only, shared with the PyTorch twin)
from mlx import nn

GRID = 32
RADII = (0.03, 0.06, 0.09, 0.12, 0.15, 0.18, 0.21, 0.25, 0.29, 0.33, 0.38, 0.43)  # share of the cut-out side
MAX_LEN = 0.6  # longest hand, share of the cut-out side
POINTS = ["center", "twelve", "three", "six", "nine"]


def _grid_xy():
    c = (mx.arange(GRID, dtype=mx.float32) + 0.5) / GRID
    return mx.tile(c[None, :], (GRID, 1)).reshape(-1), mx.tile(c[:, None], (1, GRID)).reshape(-1)


class PolarHead(nn.Module):
    """The defaults are the clock head. The gauge needle head (needle_heads.NeedleHead, v1.5) is the same network with
    one point (the pivot), one role output per ray (the main needle) and longer needles (n_points=1, roles=True,
    n_roles=1, max_len=0.8)."""

    def __init__(self, dims: int = 768, hidden: int = 128, ray_hidden: int = 256, roles: bool = False,
                 n_points: int = len(POINTS), n_roles: int = 3, max_len: float = MAX_LEN):
        super().__init__()
        self.proj = nn.Linear(dims, hidden)
        self.mix = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1)
        self.points = nn.Linear(hidden, n_points)  # point 0 is where the rays start (the centre, the pivot)
        self.roles = roles  # v1.4: also which hand each ray holds (hour, minute, second): n_roles more outputs per ray
        self.max_len = max_len
        self.ray = nn.Sequential(nn.Linear(len(RADII) * hidden, ray_hidden), nn.GELU(), nn.Linear(ray_hidden, 2 + n_roles if roles else 2))

    def grid(self, f: mx.array) -> mx.array:
        """[B, 1024, 768] features -> [B, 32, 32, hidden]."""
        b = f.shape[0]
        h = nn.gelu(self.proj(f.astype(mx.float32))).reshape(b, GRID, GRID, -1)
        return nn.gelu(self.mix(h)) + h

    def point_probs(self, h: mx.array) -> mx.array:
        b = h.shape[0]
        return mx.softmax(self.points(h).reshape(b, GRID * GRID, -1), axis=1)  # [B, 1024, n_points]

    def points_xy(self, h: mx.array) -> mx.array:
        w = self.point_probs(h)
        xs, ys = _grid_xy()
        return mx.stack([(w * xs[None, :, None]).sum(1), (w * ys[None, :, None]).sum(1)], axis=-1)  # [B, n_points, 2]

    def rays(self, h: mx.array, center: mx.array) -> tuple[mx.array, mx.array]:
        """Per direction (0 = 12 o'clock, clockwise, image y down): a hand logit and a length. [B, 360] each."""
        b, _, _, ch = h.shape
        a = mx.arange(BINS, dtype=mx.float32) * (math.pi / 180)
        r = mx.array(RADII, dtype=mx.float32)
        px = center[:, None, None, 0] + r[None, None, :] * mx.sin(a)[None, :, None]  # [B, 360, R]
        py = center[:, None, None, 1] - r[None, None, :] * mx.cos(a)[None, :, None]
        gx = mx.clip(px * GRID - 0.5, 0, GRID - 1.001)
        gy = mx.clip(py * GRID - 0.5, 0, GRID - 1.001)
        x0, y0 = mx.floor(gx), mx.floor(gy)
        wx, wy = gx - x0, gy - y0
        x0, y0 = x0.astype(mx.int32), y0.astype(mx.int32)
        flat = h.reshape(b, GRID * GRID, ch)
        rows = mx.arange(b)[:, None]

        def at(x, y):
            return flat[rows, (y * GRID + x).reshape(b, -1)].reshape(b, BINS, len(RADII), ch)

        x1, y1 = mx.minimum(x0 + 1, GRID - 1), mx.minimum(y0 + 1, GRID - 1)
        feat = (at(x0, y0) * ((1 - wx) * (1 - wy))[..., None] + at(x1, y0) * (wx * (1 - wy))[..., None]
                + at(x0, y1) * ((1 - wx) * wy)[..., None] + at(x1, y1) * (wx * wy)[..., None])
        out = self.ray(feat.reshape(b, BINS, -1))
        if self.roles:
            return out[..., 0], mx.sigmoid(out[..., 1]) * self.max_len, out[..., 2:]
        return out[..., 0], mx.sigmoid(out[..., 1]) * self.max_len

    def __call__(self, f: mx.array, center: mx.array | None = None):
        """(points [B, n_points, 2], hand logits [B, 360], lengths [B, 360][, role logits [B, 360, n_roles]]); the rays
        start at `center` when given (training: the true centre, jittered), else at the centre (point 0) the head finds."""
        h = self.grid(f)
        pts = self.points_xy(h)
        return (pts, *self.rays(h, pts[:, 0] if center is None else center))


def hand_targets(angles_deg, sigma: float = 2.0) -> np.ndarray:
    """[360] soft target: a Gaussian bump (sigma degrees) at each hand's direction, the max where they overlap."""
    b = np.arange(BINS)
    t = np.zeros(BINS, np.float32)
    for a in angles_deg:
        d = np.abs(((b - a) + 180) % 360 - 180)
        t = np.maximum(t, np.exp(-0.5 * (d / sigma) ** 2))
    return t
