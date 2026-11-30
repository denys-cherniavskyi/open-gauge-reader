"""What the reader does with the heads' outputs, in numpy only: no MLX, no PyTorch.

These helpers were defined next to the MLX heads (keypoints.py, find_dial_center.py,
full_pipeline.py, heads.py) and moved here unchanged, so that the reader can run on either
backend (backend.py). The old modules import them back from here, so `from keypoints import
mirror` and the like keep working.
"""

from __future__ import annotations

import numpy as np
from geometry import angle
from PIL import Image
from scale_reader import anchors

GRID = 32  # the encoder's 32x32 grid of patches for a 512x512 cut-out


# ---------------------------------------------------------------- points (keypoints.py)

NAMES = ("max_end", "min_end", "center", "tip", "label_min", "label_second", "label_max")  # the points heads' points, in order


def mirror(center, min_end):
    """The upper tick end as the mirror image of the lower one across the dial's vertical.

    Gauge scales are symmetric (EN 837: 270 degrees, starting bottom-left), so
    this needs one tick end instead of two; the trained head finds the lower
    end, next to the stop pin, far more reliably than the upper one.
    """
    return (2 * center[0] - min_end[0], min_end[1])


# ---------------------------------------------------------------- dial box (find_dial_center.py)

def to_corners(p: np.ndarray) -> np.ndarray:
    x, y, side = p[0], p[1], float(np.exp(p[2]))
    return np.array([[x - side / 2, y - side / 2], [x + side / 2, y + side / 2]], dtype=np.float32)


# ---------------------------------------------------------------- self-checks for the router (full_pipeline.py)

def self_checks(p4: np.ndarray, p7: np.ndarray, radius: float) -> dict:
    """Signals that the points are trustworthy, for the router.

    The 4-point and 7-point heads are trained separately but both place the
    pivot, the needle tip and the low tick end: how far apart they land is a
    cheap two-model agreement check. The crop is cut around the found dial, so
    the pivot should sit near the crop's middle and the scale radius should be
    about a third of the crop.
    """
    r = max(radius, 1.0)
    return {
        "agree_center": float(np.hypot(*(p4[2] - p7[2])) / r),
        "agree_tip": float(np.hypot(*(p4[3] - p7[3])) / r),
        "agree_min_end": float(np.hypot(*(p4[1] - p7[1])) / r),
        "pivot_off_middle": float(np.hypot(p4[2][0] - 256, p4[2][1] - 256) / r),
        "radius_share": float(radius / 512),
    }


def scale_checks(found_c, center, tip) -> dict:
    """Signals that the scale was read well, for the router."""
    out = {"numbers_found": len(found_c), "numbers_kept": 0, "ocr_confidence": 0.0,
           "outside_span_deg": 0.0, "spacing_spread": 0.0}
    if found_c:
        out["ocr_confidence"] = float(np.mean([c for *_, c in found_c]))
    result = anchors([(v, x, y) for v, x, y, _ in found_c], center)
    if not result or len(result[0]) < 2:
        return out
    marks, direction, start = result
    out["numbers_kept"] = len(marks)
    t = (direction * (angle(tip, center) - start)) % 360
    last = marks[-1][0]
    if t > last + (360 - last) / 2:
        t -= 360
    out["outside_span_deg"] = float(max(0.0, marks[0][0] - t, t - last))
    rates = [(p1 - p0) / (v1 - v0) for (p0, v0), (p1, v1) in zip(marks, marks[1:]) if v1 != v0]
    if len(rates) >= 2:
        out["spacing_spread"] = float(np.std(rates) / max(abs(np.mean(rates)), 1e-6))
    return out


# ---------------------------------------------------------------- number reader (heads.py, train_reader.py)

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


def window(frame: Image.Image, x: float, y: float, face_w: float) -> Image.Image:
    half = WINDOW * face_w / 2
    return frame.crop((int(x - half), int(y - half), int(x + half), int(y + half))).resize((512, 512), Image.LANCZOS)


# ---------------------------------------------------------------- number map and needle line (heads.py, train_numbers.py)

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


# ---------------------------------------------------------------- tip window (heads.py, train_tipwin.py)

SIDE = 0.5  # window side, share of the face width


def tip_window(frame: Image.Image, cx: float, cy: float, face_w: float, side: float = SIDE):
    half = side * face_w / 2
    box = (cx - half, cy - half, cx + half, cy + half)
    return frame.crop(tuple(int(round(v)) for v in box)).resize((512, 512), Image.LANCZOS), box
