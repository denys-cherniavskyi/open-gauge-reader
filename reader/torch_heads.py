"""The reader's model parts in PyTorch, for any system (run on the CPU): the frozen SmolVLM-256M
vision encoder and the heads, with the same maths as the MLX definitions (keypoints.Head,
find_dial_center.CenterSize, heads.NumberMap, heads.NumberReader, full_pipeline.encode,
heads.pooled). The heads load the very files the MLX build saves; an MLX convolution keeps its
weight as [out, kh, kw, in], PyTorch as [out, in, kh, kw], so those are transposed on load.

The encoder is HuggingFaceTB/SmolVLM-256M-Instruct, the model mlx-community's copy was converted
from; only its vision part is built and loaded. Float32 by default (GAUGE_TORCH_DTYPE=bfloat16 to
compute in bfloat16 like the MLX build); the features are rounded to float16 as the MLX build keeps
them, then the heads work in float32 as there.

Used through backend.py (GAUGE_BACKEND=torch).
"""

from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn.functional as F
from head_math import GRID
from PIL import Image
from safetensors.torch import load_file

MODEL = "HuggingFaceTB/SmolVLM-256M-Instruct"
REVISION = "d039ab0d4b9311b617e8ffec1d06c8464364aeb3"  # the revision the backend was checked with
DTYPE = {"float32": torch.float32, "bfloat16": torch.bfloat16}[os.environ.get("GAUGE_TORCH_DTYPE", "float32")]


def load_model(name: str = MODEL, revision: str | None = REVISION):
    """(model, processor, vision): here only the vision encoder is built; the other two are None."""
    from huggingface_hub import hf_hub_download
    from transformers import AutoConfig
    from transformers.models.smolvlm.modeling_smolvlm import SmolVLMVisionTransformer

    rev = revision if name == MODEL else None
    config = AutoConfig.from_pretrained(name, revision=rev).vision_config
    config._attn_implementation = "eager"
    vision = SmolVLMVisionTransformer(config)
    state = load_file(hf_hub_download(name, "model.safetensors", revision=rev))
    prefix = "model.vision_model."
    own = {k[len(prefix):]: v.float() for k, v in state.items() if k.startswith(prefix)}
    missing, unexpected = vision.load_state_dict(own, strict=False)
    assert not unexpected and all("position_ids" in k for k in missing), (missing, unexpected)
    return None, None, vision.to(DTYPE).eval()


@torch.inference_mode()
def encode(vision, image: Image.Image) -> torch.Tensor:
    """[1, 1024, 768] float16 features of a cut-out, as full_pipeline.encode."""
    x = np.asarray(image.convert("RGB").resize((512, 512)), dtype=np.float32)
    x = torch.from_numpy((x / 255.0 - 0.5) / 0.5).permute(2, 0, 1)[None].to(DTYPE)
    return vision(pixel_values=x).last_hidden_state.to(torch.float16)


@torch.inference_mode()
def pooled(vision, crop: Image.Image) -> torch.Tensor:
    """[16, 16, 768] float16: the features averaged over 2x2 cells, as heads.pooled."""
    f = encode(vision, crop)[0].reshape(32, 32, 768).float()
    f = f.reshape(16, 2, 16, 2, 768).mean(dim=(1, 3))
    return f.to(torch.float16)


def sigmoid(x):
    return torch.sigmoid(x)


def argmax(x, axis: int):
    return torch.argmax(x, dim=axis)


def stack(xs):
    return torch.stack(xs)


def numpy(x) -> np.ndarray:
    """A head's output as a numpy array: floats as float32, integers (argmax) as they are."""
    return x.float().numpy() if x.is_floating_point() else x.numpy()


def mean_max(feats) -> np.ndarray:
    """Mean and max of the features over the grid (the tachometer head's input)."""
    f32 = feats[0].float()
    return np.concatenate([f32.mean(0).numpy(), f32.max(0).values.numpy()])


def _grid():
    centers = (torch.arange(GRID, dtype=torch.float32) + 0.5) / GRID
    return centers[None, :].repeat(GRID, 1).reshape(-1), centers[:, None].repeat(1, GRID).reshape(-1)


class _Mlx(torch.nn.Module):
    """A head with MLX's layout: features last, convolutions over [B, H, W, C]."""

    def load_weights(self, path: str) -> None:
        state = load_file(str(path))
        own = self.state_dict()
        for k in list(state):
            if k in ("xs", "ys"):
                # the cells' positions: MLX trains every array a module holds, so these moved from the
                # even grid during training (by up to 0.7 of the side) and are part of the head
                v = state.pop(k).float()
                assert v.shape == getattr(self, k).shape, (path, k)
                setattr(self, k, v)
        for k, v in state.items():
            t = v.float()
            if k.endswith(".weight") and t.ndim == 4:
                t = t.permute(0, 3, 1, 2)
            assert own[k].shape == t.shape, (path, k, own[k].shape, t.shape)
            own[k] = t
        missing = set(self.state_dict()) - set(state)
        assert not missing, (path, missing)
        self.load_state_dict(own)
        self.eval()

    def _mix(self, h: torch.Tensor) -> torch.Tensor:
        """gelu(conv3x3(h)) + h on [B, H, W, C]."""
        return F.gelu(self.mix(h.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)) + h


class Head(_Mlx):
    """keypoints.Head: points by soft-argmax over the 32x32 grid."""

    def __init__(self, dims: int = 768, hidden: int = 256, points: int = 7):
        super().__init__()
        self.proj = torch.nn.Linear(dims, hidden)
        self.mix = torch.nn.Conv2d(hidden, hidden, kernel_size=3, padding=1)
        self.out = torch.nn.Linear(hidden, points)
        xs, ys = _grid()
        self.register_buffer("xs", xs, persistent=False)
        self.register_buffer("ys", ys, persistent=False)

    @torch.inference_mode()
    def cell_probs(self, f: torch.Tensor) -> torch.Tensor:
        b = f.shape[0]
        h = F.gelu(self.proj(f.float())).reshape(b, GRID, GRID, -1)
        logits = self.out(self._mix(h)).reshape(b, GRID * GRID, -1)
        return torch.softmax(logits * 1.0, dim=1)

    @torch.inference_mode()
    def __call__(self, f: torch.Tensor) -> torch.Tensor:
        w = self.cell_probs(f)
        x = (w * self.xs[None, :, None]).sum(dim=1)
        y = (w * self.ys[None, :, None]).sum(dim=1)
        return torch.stack([x, y], dim=-1)

    @torch.inference_mode()
    def spread(self, f: torch.Tensor) -> torch.Tensor:
        w = self.cell_probs(f)
        x = (w * self.xs[None, :, None]).sum(dim=1, keepdim=True)
        y = (w * self.ys[None, :, None]).sum(dim=1, keepdim=True)
        d2 = (self.xs[None, :, None] - x) ** 2 + (self.ys[None, :, None] - y) ** 2
        return torch.sqrt((w * d2).sum(dim=1))

    @torch.inference_mode()
    def peak(self, f: torch.Tensor, k: int = 3, r: int = 2) -> torch.Tensor:
        w = self.cell_probs(f).numpy()
        out = self(f).numpy().copy()
        for b in range(w.shape[0]):
            m = w[b, :, k].reshape(GRID, GRID)
            iy, ix = np.unravel_index(int(np.argmax(m)), m.shape)
            y0, y1, x0, x1 = max(0, iy - r), min(GRID, iy + r + 1), max(0, ix - r), min(GRID, ix + r + 1)
            sub = m[y0:y1, x0:x1]
            ys, xs = np.mgrid[y0:y1, x0:x1]
            out[b, k] = [((xs + 0.5) / GRID * sub).sum() / sub.sum(), ((ys + 0.5) / GRID * sub).sum() / sub.sum()]
        return torch.from_numpy(out)


class CenterSize(_Mlx):
    """find_dial_center.CenterSize: the dial's centre (soft-argmax) and log side."""

    def __init__(self, dims: int = 768, hidden: int = 256):
        super().__init__()
        self.proj = torch.nn.Linear(dims, hidden)
        self.mix = torch.nn.Conv2d(hidden, hidden, kernel_size=3, padding=1)
        self.center = torch.nn.Linear(hidden, 1)
        self.size = torch.nn.Linear(hidden, 1)
        xs, ys = _grid()
        self.register_buffer("xs", xs, persistent=False)
        self.register_buffer("ys", ys, persistent=False)

    @torch.inference_mode()
    def __call__(self, f: torch.Tensor) -> torch.Tensor:
        b = f.shape[0]
        h = F.gelu(self.proj(f.float())).reshape(b, GRID, GRID, -1)
        h = self._mix(h).reshape(b, GRID * GRID, -1)
        w = torch.softmax(self.center(h)[..., 0], dim=1)
        x = (w * self.xs[None]).sum(dim=1)
        y = (w * self.ys[None]).sum(dim=1)
        log_side = (w * self.size(h)[..., 0]).sum(dim=1)
        return torch.stack([x, y, log_side], dim=-1)


class NumberMap(_Mlx):
    """heads.NumberMap: one logit per grid cell (scale numbers, the needle line, the tip window)."""

    def __init__(self, dims: int = 768, hidden: int = 256):
        super().__init__()
        self.proj = torch.nn.Linear(dims, hidden)
        self.mix = torch.nn.Conv2d(hidden, hidden, kernel_size=3, padding=1)
        self.out = torch.nn.Linear(hidden, 1)

    @torch.inference_mode()
    def __call__(self, f: torch.Tensor) -> torch.Tensor:
        b = f.shape[0]
        h = F.gelu(self.proj(f.float())).reshape(b, GRID, GRID, -1)
        return self.out(self._mix(h))[..., 0]


class NumberReader(_Mlx):
    """heads.NumberReader: up to six characters of the number in a window, from 16x16 pooled features."""

    def __init__(self, dims: int = 768, hidden: int = 256, slots: int = 6, classes: int = 13):
        super().__init__()
        self.proj = torch.nn.Linear(dims, hidden)
        self.mix = torch.nn.Conv2d(hidden, hidden, kernel_size=3, padding=1)
        self.queries = torch.nn.Parameter(torch.zeros(slots, hidden))
        self.key = torch.nn.Linear(hidden, hidden)
        self.out = torch.nn.Linear(hidden, classes)

    @torch.inference_mode()
    def __call__(self, f: torch.Tensor) -> torch.Tensor:
        b = f.shape[0]
        h = F.gelu(self.proj(f.float()))
        h = self._mix(h).reshape(b, 256, -1)
        k = self.key(h)
        att = torch.softmax((self.queries[None] @ k.transpose(1, 2)) / 16.0, dim=-1)
        return self.out(att @ h)


class UnitHead(_Mlx):
    """heads.UnitHead: which unit the dial is in, from its 32x32 features."""

    def __init__(self, dims: int = 768, hidden: int = 256, classes: int = 26, queries: int = 2):
        super().__init__()
        self.proj = torch.nn.Linear(dims, hidden)
        self.queries = torch.nn.Parameter(torch.zeros(queries, hidden))
        self.out = torch.nn.Module()  # MLX's Sequential keeps its parts as out.layers.N
        self.out.layers = torch.nn.ModuleList([torch.nn.Linear(queries * hidden, hidden), torch.nn.GELU(),
                                               torch.nn.Linear(hidden, classes)])

    @torch.inference_mode()
    def __call__(self, f: torch.Tensor) -> torch.Tensor:
        x = self.proj(f.float())
        att = torch.softmax((self.queries[None] @ x.transpose(1, 2)) / np.sqrt(x.shape[-1]), dim=-1)
        z = (att @ x).reshape(x.shape[0], -1)
        for layer in self.out.layers:
            z = layer(z)
        return z


class PolarHead(_Mlx):
    """clock_heads.PolarHead (v1.4): the centre and the 12/3/6/9 marks by soft-argmax over the grid, and on each of 360
    rays from the centre a hand logit and a length, read from the grid features sampled along the ray (bilinear)."""

    RADII = (0.03, 0.06, 0.09, 0.12, 0.15, 0.18, 0.21, 0.25, 0.29, 0.33, 0.38, 0.43)  # as clock_heads.RADII
    MAX_LEN = 0.6

    def __init__(self, dims: int = 768, hidden: int = 128, ray_hidden: int = 256, roles: bool = False):
        super().__init__()
        self.roles = roles
        self.proj = torch.nn.Linear(dims, hidden)
        self.mix = torch.nn.Conv2d(hidden, hidden, kernel_size=3, padding=1)
        self.points = torch.nn.Linear(hidden, 5)
        self.ray = torch.nn.Module()  # MLX's Sequential keeps its parts as ray.layers.N
        self.ray.layers = torch.nn.ModuleList([torch.nn.Linear(len(self.RADII) * hidden, ray_hidden), torch.nn.GELU(),
                                               torch.nn.Linear(ray_hidden, 5 if roles else 2)])
        xs, ys = _grid()
        self.register_buffer("xs", xs, persistent=False)
        self.register_buffer("ys", ys, persistent=False)

    @torch.inference_mode()
    def __call__(self, f: torch.Tensor, center: torch.Tensor | None = None):
        """(points [B, 5, 2], hand logits [B, 360], lengths [B, 360]), as the MLX head."""
        b = f.shape[0]
        h = self._mix(F.gelu(self.proj(f.float())).reshape(b, GRID, GRID, -1))
        w = torch.softmax(self.points(h).reshape(b, GRID * GRID, -1), dim=1)
        pts = torch.stack([(w * self.xs[None, :, None]).sum(1), (w * self.ys[None, :, None]).sum(1)], dim=-1)
        c = pts[:, 0] if center is None else center
        a = torch.arange(360, dtype=torch.float32) * (np.pi / 180)
        r = torch.tensor(self.RADII, dtype=torch.float32)
        px = c[:, None, None, 0] + r[None, None, :] * torch.sin(a)[None, :, None]
        py = c[:, None, None, 1] - r[None, None, :] * torch.cos(a)[None, :, None]
        gx = torch.clamp(px * GRID - 0.5, 0, GRID - 1.001)
        gy = torch.clamp(py * GRID - 0.5, 0, GRID - 1.001)
        x0, y0 = torch.floor(gx), torch.floor(gy)
        wx, wy = gx - x0, gy - y0
        x0, y0 = x0.long(), y0.long()
        x1, y1 = torch.clamp(x0 + 1, max=GRID - 1), torch.clamp(y0 + 1, max=GRID - 1)
        flat = h.reshape(b, GRID * GRID, -1)
        rows = torch.arange(b)[:, None]

        def at(x, y):
            return flat[rows, (y * GRID + x).reshape(b, -1)].reshape(b, 360, len(self.RADII), -1)

        feat = (at(x0, y0) * ((1 - wx) * (1 - wy))[..., None] + at(x1, y0) * (wx * (1 - wy))[..., None]
                + at(x0, y1) * ((1 - wx) * wy)[..., None] + at(x1, y1) * (wx * wy)[..., None])
        z = feat.reshape(b, 360, -1)
        for layer in self.ray.layers:
            z = layer(z)
        if self.roles:
            return pts, z[..., 0], torch.sigmoid(z[..., 1]) * self.MAX_LEN, z[..., 2:]
        return pts, z[..., 0], torch.sigmoid(z[..., 1]) * self.MAX_LEN
