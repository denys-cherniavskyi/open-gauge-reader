"""With the model, on the CPU (PyTorch): the unit head against plain numpy on the same weights, and whole
reads of two real photos (tests/photos). Run with `pytest -m slow`; the base model downloads on first use
(about 0.5 GB). The reads need RapidOCR: in this Python, in .venv-ocr/, or at GAUGE_OCR_PYTHON."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys

import numpy as np
import pytest
from conftest import ROOT

pytestmark = pytest.mark.slow


def test_unit_head_matches_numpy_on_the_same_weights():
    torch = pytest.importorskip("torch")
    from safetensors.numpy import load_file
    from torch_heads import UnitHead

    folder = ROOT / "weights" / "units"
    classes = json.loads((folder / "classes.json").read_text())
    cfg = json.loads((folder / "config.json").read_text())
    head = UnitHead(classes=len(classes), queries=cfg["queries"])
    head.load_weights(str(folder / "unit.safetensors"))
    w = load_file(str(folder / "unit.safetensors"))
    f = np.random.default_rng(0).normal(0, 1, (2, 1024, 768)).astype(np.float16)
    got = head(torch.from_numpy(f)).numpy()
    x = f.astype(np.float32) @ w["proj.weight"].T + w["proj.bias"]
    s = np.einsum("qh,bnh->bqn", w["queries"], x) / math.sqrt(x.shape[-1])
    a = np.exp(s - s.max(-1, keepdims=True))
    a /= a.sum(-1, keepdims=True)
    z = np.einsum("bqn,bnh->bqh", a, x).reshape(2, -1) @ w["out.layers.0.weight"].T + w["out.layers.0.bias"]
    z = 0.5 * z * (1 + np.vectorize(math.erf)(z / math.sqrt(2)))  # exact GELU
    ref = z @ w["out.layers.2.weight"].T + w["out.layers.2.bias"]
    np.testing.assert_allclose(got, ref, atol=1e-4)


def ocr_python() -> str | None:
    if os.environ.get("GAUGE_OCR_PYTHON"):
        return os.environ["GAUGE_OCR_PYTHON"]
    if importlib.util.find_spec("rapidocr_onnxruntime"):
        return sys.executable
    local = ROOT / ".venv-ocr" / "bin" / "python"
    return str(local) if local.exists() else None


@pytest.fixture(scope="module")
def reader():
    py = ocr_python()
    if py is None:
        pytest.skip("RapidOCR not found (requirements-ocr.txt)")
    os.environ["GAUGE_OCR_PYTHON"] = py
    from read import build
    return build(votes=1)


@pytest.mark.parametrize("photo, low, high, reading", [("o0055.jpg", 0, 300, 160), ("c0226.jpg", 0, 5000, 550)])
def test_reads_a_real_photo_within_two_percent(reader, photo, low, high, reading):
    from read import answer
    a = answer(reader, ROOT / "tests" / "photos" / photo)
    assert a["value"] is not None
    assert abs(a["value"] - reading) / (high - low) <= 0.02, a
    assert a["decision"] in ("answer", "check")
    x0, y0, x1, y1 = a["dial_box"]
    assert x0 < a["pivot"][0] < x1 and y0 < a["pivot"][1] < y1
