"""Shared set-up: the reader's folders on the import path, and a drawn dial to read.

Fast tests (the default) need numpy and Pillow only for the rules, and the PyTorch backend's imports for
read.py; `pytest -m slow` also loads the base model (about 0.5 GB on first use) and reads real photos.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for sub in ("generator", "evaluation", "reader", ""):
    sys.path.insert(0, str(ROOT / sub))
os.environ.setdefault("GAUGE_BACKEND", "torch")  # tests run on the CPU of any system; GAUGE_BACKEND=mlx on a Mac

CENTER = (256.0, 256.0)


def at(value: float, low: float = 0.0, high: float = 10.0, start: float = 225.0, sweep: float = 270.0,
       radius: float = 180.0, center=CENTER, clockwise: bool = True) -> tuple[float, float]:
    """The point of a dial for a value: the scale runs `sweep` degrees from `start` (225: bottom-left),
    clockwise by default, as nearly every gauge does; image y points down."""
    a = math.radians(start + (-1 if clockwise else 1) * sweep * (value - low) / (high - low))
    return (center[0] + radius * math.cos(a), center[1] - radius * math.sin(a))


def numbers(values, **kw) -> list[tuple[float, float, float]]:
    """Printed numbers as the reader finds them: (value, x, y)."""
    return [(v, *at(v, **kw)) for v in values]
