"""The clock reader (v1.4): a photo of an analog clock in, the time out.

    reader = ClockReader(dial="weights/clock_dial.safetensors", head="weights/clock_polar.safetensors")
    reader.read("clock.jpg")
    -> {"time": "10:08:37", "hour": 10, "minute": 8, "second": 37, "margin": 4.2, ...}

The steps (findings v1.4-5..9 in the write-up): the dial box from the gauge reader's dial head; a 512 px cut-out; the
clock head (clock_heads.PolarHead, or its PyTorch twin) gives the centre, the 12/3/6/9 marks and the hands as peaks on
360 rays; where the face it found fills under 75% of the cut-out (the dial head often takes the whole clock case), a
second, tighter cut-out around that face is read again; the dial's turn and tilt come from its numerals read by the
open text recognition, and where too few are read, no correction is made; the time is the one whose hand angles
agree best with the two strongest hands found (clock_math.time_joint). On real photos a third or fourth peak is more
often a pendulum or an ornament than a second hand, so the hour and minute come from the two strongest and the second
is not given (finding v1.4-12; a head that also tells the hands' roles read worse, v1.4-13). The photo is read three
times, with the dial box slightly moved, and the time most reads agree on is kept (finding v1.4-14).

usage: python read.py --clock photo.jpg
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
from backend import CenterSize, PolarHead, encode, load_model, numpy
from clock_math import (
    _time_from,
    apply,
    hand_angle,
    minutes_apart,
    numeral,
    orientation,
    peaks,
    time_joint,
)
from geometry import crop_box
from head_math import to_corners
from PIL import Image

READER_PEAKS = 2  # the hands the reader reads the time from: the two strongest peaks (finding v1.4-12)
VOTE_BOXES = [(0.0, 0.0, 1.0), (0.04, 0.0, 1.06), (-0.04, 0.04, 0.94), (0.0, -0.04, 1.1), (0.03, 0.03, 0.9)]  # (dx, dy, scale)


def square(frame: Image.Image):
    """The photo padded to a square with its mean colour (as the gauge reader sees it), and where it sits."""
    side = max(frame.size)
    ox, oy = (side - frame.width) // 2, (side - frame.height) // 2
    sq = Image.new("RGB", (side, side), tuple(int(v) for v in np.asarray(frame).reshape(-1, 3).mean(0)))
    sq.paste(frame, (ox, oy))
    return sq, side, ox, oy


def cut(frame: Image.Image, box) -> tuple[Image.Image, tuple[int, int, int]]:
    """The 512 px cut-out around a face box [x, y, w, h] (crop_box's margin) and its place: (left, top, side)."""
    left, top, right, _ = crop_box(box, frame.width, frame.height)
    side = right - left
    return frame.crop((left, top, right, top + side)).resize((512, 512), Image.LANCZOS), (left, top, side)


def zoom_box(r: dict, place: tuple[int, int, int]):
    """The second pass: when the face the head found (radius 1.2 x the median distance of its 12/3/6/9 marks from its
    centre) fills under 75% of the cut-out, the face box around it in the photo's pixels; else None. Marks closer than
    10 px or farther than 300 px from the centre: no second pass."""
    c = np.array(r["points"][0])
    rad = float(np.median([np.linalg.norm(np.array(q) - c) for q in r["points"][1:5]]))
    if not 10 <= rad <= 300 or 2 * 1.2 * rad >= 0.75 * 512:
        return None
    left, top, side = place
    k = side / 512
    cx, cy, radius = left + c[0] * k, top + c[1] * k, 1.2 * rad * k
    return [cx - radius, cy - radius, 2 * radius, 2 * radius]


def decide(r: dict, texts: list[dict], source: str = "numerals, else none", second_hand: bool | None = None, detail: bool = False,
           roles: list | None = None):
    """(time (h, m, s or None), margin) from one cut-out's head output and OCR texts, or None when no hand was found.
    `source` of the dial's orientation: "none" (12 straight up), "head marks" (the frontal view from the head's
    marks), "numerals" (the numerals, else the head marks), "numerals, else none" (the reader's rule).
    `second_hand`: whether one of the peaks is a second hand (default: when three or more are found). `detail`: also
    return the hands' angles in the corrected frame, strongest peak first. `roles`: per peak the head's (hour, minute,
    second) probabilities; then the hour is the likeliest hour peak, the minute the likeliest of the rest, the second
    the likeliest remaining one if over 0.5, and the time is read from them directly."""
    c = np.array(r["points"][0])
    pk = r["peaks"]
    if not pk:
        return None
    tips = np.array([c + q[1] * 512 * np.array([math.sin(math.radians(q[0])), -math.cos(math.radians(q[0]))]) for q in pk])
    sigma = max(float(np.median([q[1] * 512 * math.radians(q[2]) for q in pk])), 1.0)
    second = len(pk) >= 3 if second_hand is None else second_hand
    fmap = turn = None
    if source in ("head marks", "numerals"):
        from clock_math import frontal
        fmap, _ = frontal(tuple(c), {m: tuple(r["points"][j]) for j, m in ((1, 12), (2, 3), (3, 6), (4, 9))})
    if source in ("numerals", "numerals, else none"):
        nums = []
        for t in texts:
            n = numeral(t["text"])
            if n:
                bx, by, bw, bh = t["box"]
                nums.append((n, np.array([bx + bw / 2, by + bh / 2])))
        turn, _, tilt = orientation(c, nums)
        if tilt is not None:
            fmap, turn = tilt, None
        elif turn is not None:
            fmap = None
    if fmap is not None:
        q = apply(fmap, np.vstack([c[None], tips]))
        hands = [(hand_angle(q[0], t), float(np.linalg.norm(t - q[0])) * 512) for t in q[1:]]  # frontal unit dial
        sigma_f = sigma / max(float(np.linalg.norm(tips - c, axis=1).max()), 1.0) * 512
        t, _, margin = time_joint(hands, second, tip_sigma=sigma_f)
    else:
        hands = [((hand_angle(c, t) - (turn or 0.0)) % 360, float(np.linalg.norm(t - c))) for t in tips]
        t, _, margin = time_joint(hands, second, tip_sigma=sigma)
    if roles is not None and len(pk) >= 2:
        rp = np.array(roles)
        ih = int(np.argmax(rp[:, 0]))
        rest = [i for i in range(len(pk)) if i != ih]
        im = max(rest, key=lambda i: rp[i, 1])
        rest = [i for i in rest if i != im]
        is_ = max(rest, key=lambda i: rp[i, 2]) if rest else None
        a_s = hands[is_][0] if is_ is not None and rp[is_, 2] > 0.5 else None
        t, _, _ = _time_from(hands[ih][0], hands[im][0], a_s)
        margin = float(rp[ih, 0] * rp[im, 1])
    return (t, margin, [a for a, _ in hands]) if detail else (t, margin)


def answer(t) -> str:
    h, m, s = t
    return f"{h or 12}:{m:02d}" + (f":{s:02d}" if s is not None else "")


class ClockReader:
    def __init__(self, dial, head, model=None):
        from safetensors import safe_open
        with safe_open(str(head), "numpy") as f:  # a head with role outputs has 5 per ray
            self.roles = f.get_slice("ray.layers.2.weight").get_shape()[0] == 5
        self.vision = (model or load_model())[2]
        self.dial, self.head = CenterSize(), PolarHead(roles=self.roles)
        self.dial.load_weights(str(dial))
        self.head.load_weights(str(head))

    def head_read(self, crop: Image.Image) -> dict:
        pts, logits, lengths, *role = (numpy(x) for x in self.head(encode(self.vision, crop)))
        pk = peaks(logits[0], lengths[0])
        out = {}
        if role:  # each peak's role probabilities, averaged over the rays within 2 degrees
            z = role[0][0]
            prob = np.exp(z - z.max(-1, keepdims=True))
            prob /= prob.sum(-1, keepdims=True)
            out["roles"] = [prob[[(round(a) + k) % 360 for k in range(-2, 3)]].mean(0).round(3).tolist() for a, _, _ in pk]
        return {**out, "points": (pts[0] * 512).tolist(), "peaks": pk,
                "rays": [np.round(logits[0], 2).tolist(), np.round(lengths[0], 4).tolist()]}  # every ray: hand logit, length

    def read(self, path, texts_of=None, keep: bool = False, votes: int = 3) -> dict:
        """The time of the clock in a photo. `texts_of`: a function from a cut-out's path to its OCR texts (default:
        the gauge reader's text recognition). `keep`: also return the final cut-out's head output and texts ("kept").
        `votes`: read with up to 5 slightly moved dial boxes (VOTE_BOXES) and keep the time most reads agree on within
        a minute (the first read's on a tie); "agreement" is the share of reads that agree."""
        if texts_of is None:
            from scale_reader import run_ocr

            def texts_of(p):
                return run_ocr([p]).get(str(p), [])
        frame = Image.open(path).convert("RGB")
        sq, side, ox, oy = square(frame)
        (x0, y0), (x1, y1) = to_corners(numpy(self.dial(encode(self.vision, sq)))[0])
        base = [x0 * side - ox, y0 * side - oy, (x1 - x0) * side, (y1 - y0) * side]
        reads = [self._read_box(frame, base, j, texts_of) for j in VOTE_BOXES[:votes]]
        timed = [x for x in reads if x[0] is not None]
        best = max(timed, key=lambda x: sum(minutes_apart(x[0][0], y[0][0]) <= 1 for y in timed), default=reads[0])
        d, r, texts, zoomed = best
        out = {"time": None, "hour": None, "minute": None, "second": None, "margin": None, "hands_found": len(r["peaks"]),
               "second_pass": zoomed, "numerals_read": sum(numeral(t["text"]) is not None for t in texts)}
        if d:
            (h, m, s), margin = d
            out.update({"time": answer((h, m, s)), "hour": h or 12, "minute": m, "second": s, "margin": round(float(margin), 2),
                        "agreement": round(sum(minutes_apart(d[0], y[0][0]) <= 1 for y in timed) / len(reads), 2)})
        if keep:
            out["kept"] = {**r, "texts": texts}  # with "rays": peaks can be found again with another threshold
        return out

    def _read_box(self, frame, base, jitter, texts_of):
        """One read: the dial box moved by `jitter` (dx, dy as shares of its side, scale), cut, head, second pass, OCR,
        the time. Returns (decision or None, the head's output, the OCR texts, whether the second pass ran)."""
        x, y, w, h = base
        dx, dy, k = jitter
        box = [x + w / 2 + dx * w - k * w / 2, y + h / 2 + dy * h - k * h / 2, k * w, k * h]
        crop, place = cut(frame, box)
        r = self.head_read(crop)
        zbox, zoomed = zoom_box(r, place), False
        if zbox is not None:
            crop, _ = cut(frame, zbox)
            r, zoomed = self.head_read(crop), True
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "cut.png"
            crop.save(p)
            texts = texts_of(p)
        if "roles" in r:  # the head says which peak is which hand
            d = decide(r, texts, roles=r["roles"])
        else:
            d = decide({**r, "peaks": r["peaks"][:READER_PEAKS]}, texts)
        return d, r, texts, zoomed
