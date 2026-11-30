"""Shared set-up: the reader's folders on the import path, a drawn dial to read, and the stand-ins the fast tests put in
place of the two heavy parts (the encoder and the text recognition).

Fast tests (the default) need numpy, Pillow, pyarrow and the PyTorch backend's imports: the reader itself runs with its
real heads and weights, only the encoder and the text recognition are stood in for (FakeVision, FakeOCR). `pytest -m slow`
also loads the base model (about 0.5 GB on first use) and reads real photos, and runs the training scripts that need MLX
on its CPU where MLX is installed (tests/test_training_mlx.py; skipped elsewhere).
"""

from __future__ import annotations

import json
import math
import os
import sys
import types
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
for sub in ("labeling", "training", "generator", "evaluation", "reader", ""):
    sys.path.insert(0, str(ROOT / sub))
os.environ.setdefault("GAUGE_BACKEND", "torch")  # tests run on the CPU of any system; GAUGE_BACKEND=mlx on a Mac

CENTER = (256.0, 256.0)
PHOTOS = ROOT / "tests" / "photos"
WEIGHTS = ROOT / "weights"


def at(value: float, low: float = 0.0, high: float = 10.0, start: float = 225.0, sweep: float = 270.0,
       radius: float = 180.0, center=CENTER, clockwise: bool = True) -> tuple[float, float]:
    """The point of a dial for a value: the scale runs `sweep` degrees from `start` (225: bottom-left),
    clockwise by default, as nearly every gauge does; image y points down."""
    a = math.radians(start + (-1 if clockwise else 1) * sweep * (value - low) / (high - low))
    return (center[0] + radius * math.cos(a), center[1] - radius * math.sin(a))


def numbers(values, **kw) -> list[tuple[float, float, float]]:
    """Printed numbers as the reader finds them: (value, x, y)."""
    return [(v, *at(v, **kw)) for v in values]


def text(s: str, x: float = 250, y: float = 300, w: float = 20, h: float = 10, confidence: float = 0.9) -> dict:
    """One recognised text as the text recognition gives it: the box [x, y, w, h] around (x + w/2, y + h/2)."""
    return {"text": s, "confidence": confidence, "box": [float(x - w / 2), float(y - h / 2), float(w), float(h)]}


class FakeVision:
    """Stands in for the SmolVLM encoder in fast tests: the same [1, 1024, 768] features for every picture (seeded), which
    the real heads turn into fixed points, a fixed dial box and fixed marks. A check of the code around the models, not of
    the models (the slow tests read real photos with the real encoder)."""

    def __init__(self, seed: int = 4):
        import torch
        self.feats = torch.randn(1, 1024, 768, generator=torch.Generator().manual_seed(seed))

    def __call__(self, pixel_values):  # as the transformers vision model: an output with last_hidden_state
        return types.SimpleNamespace(last_hidden_state=self.feats.expand(pixel_values.shape[0], -1, -1))


class FakeOCR:
    """Stands in for the text recognition (scale_reader.run_ocr): `texts` for the reader's dial cut-out (crop.jpg) and
    `windows` for every other picture (marks read again, a clock's cut-out). `calls` keeps the paths asked for."""

    def __init__(self, texts=(), windows=()):
        self.texts, self.windows, self.calls = list(texts), list(windows), []

    def __call__(self, paths):
        self.calls += [str(p) for p in paths]
        return {str(p): list(self.texts if Path(p).name.startswith("crop") else self.windows) for p in paths}


def stand_ins(mp: pytest.MonkeyPatch) -> tuple[FakeVision, FakeOCR]:
    """Put FakeVision behind the backend's load_model and FakeOCR in every module that calls the text recognition."""
    pytest.importorskip("torch")
    import backend
    if backend.NAME != "torch":
        pytest.skip("the stand-in encoder is a PyTorch one (GAUGE_BACKEND=torch)")
    import clock_reader
    import number_marks
    import reader
    import scale_reader
    vision, ocr = FakeVision(), FakeOCR()
    load = lambda name=None, revision=None: (None, None, vision)  # noqa: E731
    mp.setattr(backend, "load_model", load)
    mp.setattr(clock_reader, "load_model", load)
    for module in (reader, number_marks, scale_reader):
        mp.setattr(module, "run_ocr", ocr)
    return vision, ocr


@pytest.fixture
def stand_in(monkeypatch) -> tuple[FakeVision, FakeOCR]:
    return stand_ins(monkeypatch)


@pytest.fixture
def fake_encoder(stand_in) -> FakeVision:
    """The backend's load_model gives FakeVision; the heads are the released ones."""
    return stand_in[0]


@pytest.fixture
def fake_ocr(stand_in) -> FakeOCR:
    """FakeOCR in every module that calls the text recognition; set its texts in the test."""
    return stand_in[1]


def head_points(gauge_reader) -> dict:
    """What the released heads make of FakeVision's features: the 4 points (cut-out pixels), the scale radius and the
    number head's marks, so a test can print numbers where the reader will look for them."""
    import backend
    feats = backend.encode(gauge_reader.vision, Image.new("RGB", (512, 512)))
    p4 = backend.numpy(gauge_reader.head4(feats))[0] * 512
    out = {"center": tuple(p4[2]), "tip": tuple(p4[3]), "min_end": tuple(p4[1]), "max_end": tuple(p4[0]),
           "radius": float(math.dist(p4[1], p4[2])), "marks": []}
    if gauge_reader.numbers is not None:
        from head_math import peaks
        out["marks"] = [(a, b) for a, b, _ in peaks(backend.numpy(backend.sigmoid(gauge_reader.numbers(feats)))[0])]
    return out


def scale_texts(points: dict, values=(0, 20, 40, 60, 80, 100), at_marks: bool = False) -> list[dict]:
    """Printed numbers for the stand-in OCR: on the number head's marks (at_marks), clockwise from the lowest end, else
    on a 270-degree arc at 0.8 of the scale radius starting at the lowest end."""
    c = points["center"]
    start = math.degrees(math.atan2(points["min_end"][1] - c[1], points["min_end"][0] - c[0]))
    if at_marks and len(points["marks"]) >= 2:
        cw = sorted(points["marks"], key=lambda m: (math.degrees(math.atan2(m[1] - c[1], m[0] - c[0])) - start) % 360)
        return [text(str(v), x, y) for v, (x, y) in zip(values, cw)]
    r = 0.8 * points["radius"]
    out = []
    for k, v in enumerate(values):
        a = math.radians(start + 270 * k / (len(values) - 1))  # image y down: growing angle is clockwise on screen
        out.append(text(str(v), c[0] + r * math.cos(a), c[1] + r * math.sin(a)))
    return out


def write_jsonl(path: Path, rows) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    return path
