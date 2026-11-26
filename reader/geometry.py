"""Step 4 of the decomposed reader: from points on the dial to a reading.

Points used (all in image coordinates):
  center      the needle's pivot
  tip         the needle's tip
  min_end     the end of the scale's lowest tick
  max_end     the end of the scale's highest tick
  marks       positions of the printed scale numbers between the two ends

The scale is walked along its long arc from min_end to max_end. The printed
numbers are evenly spaced in value from low to high, so their positions split
the arc into pieces; the needle's angle is interpolated linearly inside the
piece it falls in. Using the numbers' real positions, not a fixed sweep angle,
lets the reading follow the camera's perspective.

Also decodes the COCO run-length masks in the dataset's annotations.
"""

from __future__ import annotations

import math

import numpy as np

Point = tuple[float, float]


def decode_rle(counts: str, height: int, width: int) -> np.ndarray:
    """COCO compressed RLE string -> boolean mask [height, width]."""
    runs: list[int] = []
    p = 0
    while p < len(counts):
        x = k = 0
        more = True
        while more:
            c = ord(counts[p]) - 48
            x |= (c & 0x1F) << (5 * k)
            more = bool(c & 0x20)
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if len(runs) > 2:
            x += runs[-2]
        runs.append(x)
    flat = np.zeros(height * width, dtype=bool)
    idx, value = 0, False
    for run in runs:
        flat[idx : idx + run] = value
        idx += run
        value = not value
    return flat.reshape(width, height).T


def angle(point: Point, center: Point) -> float:
    """Degrees, 0 = right, counter-clockwise, with image y pointing down."""
    return math.degrees(math.atan2(-(point[1] - center[1]), point[0] - center[0])) % 360


def arc_position(point: Point, center: Point, min_end: Point, max_end: Point) -> float:
    """Degrees along the scale's long arc from min_end toward max_end."""
    a_min = angle(min_end, center)
    a_max = angle(max_end, center)
    direction = -1.0 if (a_min - a_max) % 360 > 180 else 1.0
    position = (direction * (angle(point, center) - a_min)) % 360
    sweep = (direction * (a_max - a_min)) % 360
    # A point a little before the start (in the gap below the scale) is negative.
    return position - 360 if position > sweep + (360 - sweep) / 2 else position


def read_value(
    center: Point,
    tip: Point,
    min_end: Point,
    max_end: Point,
    low: float,
    high: float,
    marks: list[Point] | None = None,
) -> float:
    a_min = angle(min_end, center)
    a_max = angle(max_end, center)
    # The scale runs the long way round from min_end to max_end.
    direction = -1.0 if (a_min - a_max) % 360 > 180 else 1.0

    def along(point: Point) -> float:
        return (direction * (angle(point, center) - a_min)) % 360

    sweep = along(max_end)
    inner = sorted(along(m) for m in (marks or []) if 0 < along(m) < sweep)
    count = len(inner) + 1
    positions = [0.0, *inner, sweep]
    values = [low + i * (high - low) / count for i in range(count + 1)]

    t = along(tip)
    if t > sweep + (360 - sweep) / 2:  # just below the lowest tick
        t -= 360
    for i in range(len(positions) - 1):
        if t <= positions[i + 1] or i == len(positions) - 2:
            a0, a1 = positions[i], positions[i + 1]
            return values[i] + (t - a0) / (a1 - a0) * (values[i + 1] - values[i])
    raise AssertionError("unreachable")


def homography(src, dst) -> np.ndarray:
    """The 3x3 projective map taking four points `src` to `dst` (same as in synth_dials.py, which
    keeps its own copy so the generator runs on its own)."""
    a = []
    for (x, y), (u, v) in zip(src, dst):
        a.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        a.append([0, 0, 0, x, y, 1, -v * x, -v * y])
    h = np.linalg.solve(np.array(a, float), np.array([c for uv in dst for c in uv], float))
    return np.append(h, 1).reshape(3, 3)


def crop_box(
    face_bbox: list[float], width: int, height: int, margin: float = 0.12
) -> tuple[int, int, int, int]:
    """Square box around the dial face ([x, y, w, h]) with a margin, kept inside the image."""
    x, y, w, h = face_bbox
    side = min(max(w, h) * (1 + margin), width, height)
    left = min(max(x + w / 2 - side / 2, 0), width - side)
    top = min(max(y + h / 2 - side / 2, 0), height - side)
    return round(left), round(top), round(left + side), round(top + side)
