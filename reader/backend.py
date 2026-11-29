"""The reader's model parts on one of two backends, chosen once at import.

  GAUGE_BACKEND=mlx    MLX on Apple silicon: the build measured in the README
  GAUGE_BACKEND=torch  PyTorch on the CPU, any system (torch_heads.py)

By default MLX when it can be imported, else PyTorch. Both expose the same names: the heads
(CenterSize, Head, NumberMap, NumberReader, UnitHead, and the clock head PolarHead), encode and pooled (the frozen encoder's features),
load_model, and the few array operations the reader does on the heads' outputs. Everything else in
the reader works on numpy arrays and is the same for both.
"""

from __future__ import annotations

import importlib.util
import os

import numpy as np

NAME = os.environ.get("GAUGE_BACKEND") or ("mlx" if importlib.util.find_spec("mlx") else "torch")
assert NAME in ("mlx", "torch"), f"GAUGE_BACKEND={NAME}: mlx or torch"

if NAME == "mlx":
    import mlx.core as mx
    from clock_heads import PolarHead  # noqa: F401  (v1.4: clocks)
    from find_dial_center import CenterSize  # noqa: F401
    from full_pipeline import encode  # noqa: F401
    from heads import NumberMap, NumberReader, UnitHead, pooled  # noqa: F401
    from keypoints import Head  # noqa: F401

    MODEL = "mlx-community/SmolVLM-256M-Instruct-bf16"

    def load_model(name: str = MODEL):
        """(model, processor, vision): the whole SmolVLM, for its encoder and the optional fallback."""
        from mlx_vlm import load
        model, processor = load(name)
        return model, processor, model.vision_model

    def sigmoid(x):
        return mx.sigmoid(x)

    def argmax(x, axis: int):
        return mx.argmax(x, axis=axis)

    def stack(xs):
        return mx.stack(xs)

    def mean_max(feats) -> np.ndarray:
        """Mean and max of the features over the grid (the tachometer head's input)."""
        f32 = feats[0].astype(mx.float32)
        return np.concatenate([np.array(f32.mean(0)), np.array(f32.max(0))])

    def numpy(x) -> np.ndarray:
        """A head's output as a numpy array: floats as float32, integers (argmax) as they are."""
        return np.array(x.astype(mx.float32) if mx.issubdtype(x.dtype, mx.floating) else x)
else:
    from torch_heads import (MODEL, CenterSize, Head, NumberMap, NumberReader, PolarHead, UnitHead, argmax,  # noqa: F401
                             encode, load_model, mean_max, numpy, pooled, sigmoid, stack)
