"""The gauge reader as one call: camera frame in, reading and confidence out.

    reader = GaugeReader()
    reader.read("frame.png")
    -> {"value": 3.41, "confidence": 0.93, "decision": "answer", ...}

Inside, the same steps as full_pipeline.py: find the dial, cut it out, find the
pivot, needle tip and low tick end, read every printed number with the
built-in text recognition (or, if fewer than two are found, three numbers with
SmolVLM-256M), interpolate the needle between the numbers. Then the router
(router.py) turns the self-checks into the chance that the reading is within
2% of the scale. Below the threshold the decision is "check": the number is
still returned, flagged, so whoever uses it can ask a person or a heavier
model instead of trusting it.

The default threshold is the one at which the router, cross-validated on 402
frames, answered 80% of frames alone; on those it was right within 2% of the
scale for 84% (within 5%: 95%), against 75% (88%) when answering everything.

usage: reader.py frame.png [frame2.png ...] [--share-alone 0.8]
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
from pathlib import Path

import backend
import numpy as np
from backend import CenterSize, Head, NumberMap, NumberReader, encode, pooled
from geometry import read_value
from head_math import decode, mirror, needle_angle, peaks, scale_checks, self_checks, tip_window, to_corners, window
from number_marks import multiplier, scale_numbers
from PIL import Image
from geometry import crop_box
from router import FEATURES
from scale_reader import apply_beyond_numbers, numbers_v2, numbers_with_confidence, past_the_last_number, read_v2, run_ocr
from scale_reader import read as read_by_numbers
from scale_reader import scale_row
from geometry import angle
from geometry_from_numbers import believable, circle

DAY = "2026-11-23"


def as_number(text):
    try:
        return float(text) if text and text not in ("-", ".") else None
    except ValueError:
        return None
RUNS = Path(__file__).resolve().parent.parent / "runs"


class GaugeReader:
    def __init__(
        self,
        model: str | None = None,  # the encoder's model; None: the backend's (backend.MODEL)
        dial: Path = RUNS / f"{DAY}_find-dial-center",
        points4: Path = RUNS / f"{DAY}_keypoints-siglip-head",
        points7: Path = RUNS / f"{DAY}_keypoints7-siglip-head",
        router: Path = RUNS / f"{DAY}_router",
        share_alone: float = 0.8,
        letterbox: bool = False,
        rotations: tuple[float, ...] = (25.0, -25.0),
        fallback: bool = True,
        scale_rules: str = "v2",
        numbers: Path | None = None,
        needle: Path | None = None,
        router_real: Path | None = None,
        share_alone_real: float = 0.3,
        reader: Path | None = None,
        reader_mode: str = "fixes",
        tipwin: Path | None = None,
        tipwin_rule: str = "strongest",
        scale_filter: str = "none",
        mult_rule: str = "v1",
        n2_guard: float = 0.0,
        points4_extra: Path | None = None,
        tta: int = 0,
        tip_peak: bool = False,
        tip_ring: float = 0.0,
        tipwin_rounds: int = 1,
        points4_tail: Path | None = None,
        rim: Path | None = None,
        rim_min_tilt: float = 0.04,
        tach: Path | None = None,
        radius_tol: float = 0.0,
        vote: int = 1,
        beyond_numbers: bool = True,
        past_last: bool = True,
    ):
        self.model, self.processor, self.vision = backend.load_model(model or backend.MODEL)
        self.dial, self.head4, self.head7 = CenterSize(), Head(points=4), Head(points=7)
        # A head is given as its file, or as a run folder holding head.safetensors.
        for head, where in ((self.dial, dial), (self.head4, points4), (self.head7, points7)):
            where = Path(where)
            head.load_weights(str(where if where.is_file() else where / "head.safetensors"))
        # Number-map head (number_marks.py): with scale rules v2, the scale
        # numbers are the recognised ones near its marks plus marked places
        # read again, times a printed multiplier. None: v2 alone.
        # Needle-line head : the pivot from a
        # circle through the scale numbers when believable, and the needle
        # direction always from the line head, from that pivot. None: the
        # pivot and tip of the points head.
        self.needle = None
        if needle is not None:
            self.needle = NumberMap()
            where = Path(needle)
            self.needle.load_weights(str(where if where.is_file() else where / "needle.safetensors"))
        # Number-reader head on windows around the
        # number head's marks: "fixes" swaps a recognised number for the
        # reader's value at the same place when the scale row gets longer,
        # "plus" adds the reader at marked places still empty, "both" does
        # both, "only" uses the reader's values at the marks and no text
        # values at all. On RPM-10K "plus" and "only" help (3.7 -> 6-7% within
        # 1%), "fixes" does not; on MeasureBench "fixes" helps most.
        self.reader_head, self.reader_mode = None, reader_mode
        if reader is not None:
            self.reader_head = NumberReader()
            where = Path(reader)
            self.reader_head.load_weights(str(where if where.is_file() else where / "reader.safetensors"))
        # Tip-window head : the tip found again on
        # a window of side 0.5 x face width around the first guess, cut from
        # the photo at full resolution; kept if its strongest mark is > 0.3.
        # tipwin_rule "weighted": the mark with the best score x
        # exp(-(distance from the guess / 128 px of the window)^2), kept if
        # that is > 0.3 (tipwin_rules.py: drawn set 65.2 -> 84.4% within 2%,
        # photos almost as with "strongest"; the strongest mark far away was
        # often a thick scale mark).
        self.tipwin, self.tipwin_rule = None, tipwin_rule
        # scale_filter "row": after the reader, keep only the numbers on one
        # straight angle -> value row with a round step (scale_row, the reader
        # teacher's rule), when such a row of 3+ exists (scale_filter.py:
        # MeasureBench 26.9 -> 32.2% offline; extra numbers from elsewhere were
        # the main cause of off-scale answers).
        assert scale_filter in ("none", "row")
        self.scale_filter = scale_filter
        # mult_rule "v2" (mult_rule.py): also "Х1000" / "к1000" / "*1000" for
        # scale numbers up to 20, and rpm words for numbers up to 12 -> x1000.
        assert mult_rule in ("v1", "v2")
        self.mult_rule = mult_rule
        # n2_guard (degrees, 0 = off): when the needle-line direction and
        # the points head's tip differ by more than this, the line is taken to
        # point the wrong way (often at the counterweight on industrial panels)
        # and the head's tip is kept. 90: RPM-10K off-scale answers 35.3 ->
        # 27.5%, MeasureBench 35.0 -> 35.7% (offline on WR runs).
        self.n2_guard = n2_guard
        # points4_extra: a second 4-point head whose points are averaged with
        # the first (e.g. the old head and the one with hand labels). tta: also
        # read the points on N slightly moved or resized cut-outs and average
        # them in the frame (precision: a third of MeasureBench answers land
        # close but outside the interval). Both off by default.
        self.head4b = None
        # tip_peak: the tip from the strongest peak of the points head's map, not
        # the map's mean (two pointers -> two peaks -> the mean lies between them)
        self.tip_peak = tip_peak
        # tip_ring: the main needle's tip lies near the ring of printed numbers. When
        # the tip found is nearer the pivot than tip_ring x that ring's radius, it is most
        # likely on a small inner dial's needle (the fuel gauge inside a car speedometer:
        # 6 of 24 MeasureBench speedometer/tachometer misses), and the tip is found again on
        # the points head's map, only between tip_ring and 1.4 radii of the ring. 0 = off.
        self.tip_ring = tip_ring
        # tipwin_rounds: the tip-window head run again on a
        # window re-centred on its own last answer, same weights, until the tip moves < 2 px
        self.tipwin_rounds = tipwin_rounds
        # points4_tail (train_tail.py, an experiment, off by default): the 4 points come from the last k encoder layers
        # trained with the head; the other heads keep the frozen encoder. The cut-out goes
        # through the shared first layers once, then through both tails.
        self.tail, self._prefix = None, None
        if points4_tail is not None:
            assert backend.NAME == "mlx", "points4_tail (an experiment) runs on MLX only"
            import json as _json
            import mlx.core as mx
            from keypoints import Head as _Head
            from heads import Tail
            where = Path(points4_tail)
            k = _json.loads((where / "log.json").read_text())["k"]
            self.tail = Tail(self.vision, k, _Head(points=4))
            self.tail.set_dtype(mx.float32)
            self.tail.load_weights(str(where / "tail.safetensors"))
            self._tail_k = k
        if points4_extra is not None:
            self.head4b = Head(points=4)
            where = Path(points4_extra)
            self.head4b.load_weights(str(where if where.is_file() else where / "points4.safetensors"))
        self.tta = tta
        # vote: read the whole photo N times (3 or 5) with the dial box slightly
        # resized or moved, as much as two dial finders differ (median 4% in
        # size, 2.5% in place), and answer with the read whose value is the
        # median. Builds that differ only in the box changed 148 of 546
        # MeasureBench answers both ways; agreeing builds were right 59%,
        # disagreeing 20%. Off (1) by default.
        self.vote = vote
        # v1.5 (finding v1.5-8): a needle beyond the read numbers, on the final answer (scale_reader.beyond_numbers)
        self.beyond_numbers = beyond_numbers
        # v1.6 (rule R2): no answer below 0 on a scale printed without minus (scale_reader.past_the_last_number)
        self.past_last = past_last
        self._variant = (1.0, 0.0, 0.0)
        self._dial_cache = None
        # rim (train_rim.py): four points of the face circle; when the face looks
        # tilted (axes differ by more than rim_min_tilt, or are not square to
        # each other), the cut-out is straightened by the homography that
        # sends them to a circle, and everything after reads the straightened
        # cut-out (windows cut from the photo map through the homography). Off
        # by default.
        self.rim, self.rim_min_tilt, self._H, self._Hi = None, rim_min_tilt, None, None
        # tach (kind_head.py): tachometer or not from the picture; a tachometer
        # printed up to 12 with no multiplier read means x1000. radius_tol: drop
        # scale numbers farther than this share from the row's median radius.
        self.tach = json.loads(Path(tach).read_text()) if tach else None
        self.radius_tol = radius_tol
        if rim is not None:
            self.rim = Head(points=4)
            where = Path(rim)
            self.rim.load_weights(str(where if where.is_file() else where / "rim.safetensors"))
        assert tipwin_rule in ("strongest", "weighted")
        if tipwin is not None:
            self.tipwin = NumberMap()
            where = Path(tipwin)
            self.tipwin.load_weights(str(where if where.is_file() else where / "tipwin.safetensors"))
        self.numbers = None
        if numbers is not None:
            self.numbers = NumberMap()
            where = Path(numbers)
            self.numbers.load_weights(str(where if where.is_file() else where / "numbers.safetensors"))
        # Step 0 squeezes the frame to 512x512; a 16:9 photo would flatten the
        # round dial. With letterbox the frame is first padded to a square.
        self.letterbox = letterbox
        # Rotation check (idea from uhyon/mv2npp-gauge-reading): the cut-out is
        # read again turned by these angles; how far the points and the value
        # move is stored as extra self-checks. It does not change the answer
        # or the decision (the router does not use these signals yet).
        self.rotations = rotations
        # The fallback (SmolVLM reads three numbers) gave 0 right answers on
        # 546 real photos in two runs and takes ~5 of ~6 s per photo; it can
        # be switched off for quick comparisons.
        self.fallback = fallback
        # v2: wider ring, whole-number texts, one arc, straight line when the
        # numbers agree (chosen on real photos, checked half-and-half); v1: as before.
        self.scale_rules = scale_rules
        self.router = json.loads((Path(router) / "router.json").read_text())
        self.threshold = self.router["thresholds"][str(share_alone)]
        # Router learnt on real photos (router_real.py: self-checks + heatmap
        # spread); its threshold answers alone on that share of
        # the photos that have an answer.
        self.router_real = None
        if router_real is not None:
            self.router_real = json.loads((Path(router_real) / "router_real.json").read_text())
            self.threshold = self.router_real["thresholds"][str(share_alone_real)]
        self.prompt = None
        if fallback:  # only the fallback asks SmolVLM itself
            assert backend.NAME == "mlx", "the fallback (SmolVLM reads three numbers) runs on MLX only: pass fallback=False"
            from mlx_vlm.prompt_utils import apply_chat_template
            from read_scale import QUESTION
            self.prompt = apply_chat_template(self.processor, self.model.config, QUESTION, num_images=1)
        self.tmp = Path(tempfile.mkdtemp())

    def _to_frame(self, p, box):
        """A point of the (maybe straightened) cut-out -> the photo."""
        if self._Hi is not None:
            v = self._Hi @ np.array([p[0], p[1], 1.0])
            p = (v[0] / v[2], v[1] / v[2])
        k = (box[2] - box[0]) / 512.0
        return box[0] + p[0] * k, box[1] + p[1] * k

    def _from_frame(self, q, box):
        k = (box[2] - box[0]) / 512.0
        p = ((q[0] - box[0]) / k, (q[1] - box[1]) / k)
        if self._H is not None:
            v = self._H @ np.array([p[0], p[1], 1.0])
            p = (v[0] / v[2], v[1] / v[2])
        return p

    def _straighten(self, crop):
        """Rim head -> homography to a circle, if the face looks tilted."""
        self._H = self._Hi = None
        if self.rim is None:
            return crop
        rp = backend.numpy(self.rim(encode(self.vision, crop)))[0] * 512  # up, right, down, left
        v1, v2 = rp[2] - rp[0], rp[1] - rp[3]  # vertical and horizontal diameters
        l1, l2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if min(l1, l2) < 80:
            return crop
        cos = abs(float(v1 @ v2) / (l1 * l2))
        if abs(l1 / l2 - 1) < self.rim_min_tilt and cos < self.rim_min_tilt:
            return crop
        r = (l1 + l2) / 4
        dst = [(256, 256 - r), (256 + r, 256), (256, 256 + r), (256 - r, 256)]
        from geometry import homography
        H = homography([tuple(q) for q in rp], dst)
        H = H / H[2, 2]
        Hi = np.linalg.inv(H)
        Hi = Hi / Hi[2, 2]
        self._H, self._Hi = H, Hi
        return crop.transform((512, 512), Image.PERSPECTIVE, tuple(Hi.flatten()[:8]), Image.BICUBIC)

    def _apply_reader(self, frame, box, face_share, w, found, marks, center):
        """Scale numbers after the reader head (see __init__); found as
        (value, x, y, confidence) on the cut-out."""
        face_w = face_share * w
        wins = backend.stack([pooled(self.vision, window(frame, *self._to_frame((a, b), box), face_w)) for a, b, _ in marks])
        reads = [as_number(decode(q)) for q in backend.numpy(backend.argmax(self.reader_head(wins), axis=-1))]
        info = {"reads": reads, "mode": self.reader_mode, "changed": 0}
        near = lambda a, b, x, y: math.dist((a, b), (x, y)) <= 24.0  # noqa: E731
        if self.reader_mode == "only":
            return [(v, a, b, 0.0) for (a, b, _), v in zip(marks, reads) if v is not None], info
        if self.reader_mode == "plus":
            extra = [(v, a, b, 0.0) for (a, b, _), v in zip(marks, reads)
                     if v is not None and not any(near(a, b, x, y) for _, x, y, _ in found)]
            info["changed"] = len(extra)
            return found + extra, info
        out = list(found)
        if self.reader_mode == "both":  # fixes first, then the reader at marked places still empty
            out += [(v, a, b, 0.0) for (a, b, _), v in zip(marks, reads)
                    if v is not None and not any(near(a, b, x, y) for _, x, y, _ in found)]
            info["added"] = len(out) - len(found)
        if len(out) >= 3:
            row = lambda ns: scale_row([{"x": x, "y": y, "angle": angle((x, y), center), "value": v, "text": ""} for v, x, y, _ in ns])  # noqa: E731
            now = row(out)
            for j, (v, x, y, c) in enumerate(out):
                alt = [rv for (a, b, _), rv in zip(marks, reads) if rv is not None and rv != v and near(a, b, x, y)]
                if alt:
                    trial = list(out)
                    trial[j] = (alt[0], x, y, c)
                    new = row(trial)
                    if len(new) > len(now):
                        out, now = trial, new
                        info["changed"] += 1
        return out, info

    def _confidence_real(self, signals: dict, spread4, spread7, geometry=None, reader_info=None, n_numbers=0) -> float:
        rr = self.router_real
        s = dict(signals)
        med = rr["radius_share_median"]
        s["radius_off"] = abs(s["radius_share"] - med) / med
        s["fallback"] = float(s.get("fallback", False))
        x = [float(s.get(k, 0.0)) for k in FEATURES]
        if "spread" in rr["chosen"]:
            x += [float(v) for v in spread4] + [float(np.mean(spread7)), float(np.max(spread7))]
        if "new checks" in rr["chosen"]:
            g, rd = geometry or {}, reader_info or {}
            x += [float(g.get("tip_window_moved", 0.0)) / 512, float(g.get("tip_window_score", 0.0)),
                  float(rd.get("changed", 0)), float(rd.get("added", 0)), 1.0 if g.get("pivot_from") == "numbers" else 0.0,
                  float(n_numbers)]
        p = rr["params"]
        z = (np.array(x) - np.array(p["mean"])) / np.array(p["std"])
        return float(1 / (1 + np.exp(-(z @ np.array(p["weights"]) + p["bias"]))))

    def _confidence(self, signals: dict) -> float:
        s = dict(signals)
        median = self.router["radius_share_median"]
        s["radius_off"] = abs(s["radius_share"] - median) / median
        s["fallback"] = float(s.get("fallback", False))
        x = np.array([float(s.get(k, 0.0)) for k in FEATURES])
        z = (x - np.array(self.router["mean"])) / np.array(self.router["std"])
        return float(1 / (1 + np.exp(-(z @ np.array(self.router["weights"]) + self.router["bias"]))))

    def _read_number(self, crop: Image.Image, xy) -> float | None:
        from mlx_vlm import generate
        from read_scale import BOX, first_number
        x, y = xy
        path = self.tmp / "label.png"
        crop.crop((int(x - BOX / 2), int(y - BOX / 2), int(x + BOX / 2), int(y + BOX / 2))).resize((256, 256), Image.LANCZOS).save(path)
        text = generate(self.model, self.processor, self.prompt, image=[str(path)], max_tokens=8, temperature=0.0, verbose=False).text
        return first_number(text)

    def _turned_points(self, crop: Image.Image, angle: float) -> np.ndarray:
        """The 4-point head on the cut-out turned by `angle` degrees
        (counter-clockwise as seen), its points turned back into the upright
        cut-out's coordinates."""
        mean = tuple(int(v) for v in np.asarray(crop).reshape(-1, 3).mean(0))
        turned = crop.rotate(angle, resample=Image.BICUBIC, fillcolor=mean)
        q = backend.numpy(self.head4(encode(self.vision, turned)))[0] * 512
        a, c = math.radians(angle), 256.0
        dx, dy = q[:, 0] - c, q[:, 1] - c
        return np.stack([c + dx * math.cos(a) - dy * math.sin(a), c + dx * math.sin(a) + dy * math.cos(a)], -1)

    def _rotation_checks(self, crop, center, tip, radius, value, read_at) -> dict:
        """Spread of the value over the upright and turned reads, as a share of
        the scale span, and how far the tip and pivot move (share of radius)."""
        values, tips, centers = [value], [], []
        for turn in self.rotations:
            q = self._turned_points(crop, turn)
            c_r, t_r, m_r = tuple(q[2]), tuple(q[3]), tuple(q[1])
            tips.append(math.dist(t_r, tip) / max(radius, 1.0))
            centers.append(math.dist(c_r, center) / max(radius, 1.0))
            values.append(read_at(c_r, t_r, m_r))
        out = {"rot_tip": float(np.mean(tips)), "rot_center": float(np.mean(centers)), "rot_values": values}
        return out

    def _enc(self, image):
        """Frozen features as encode(); with a trained tail the shared prefix is kept for _points4."""
        if self.tail is None:
            return encode(self.vision, image)
        import mlx.core as mx
        from heads import prefix
        h = prefix(self.vision, image, self._tail_k)[None]
        self._prefix = h
        x = h
        for layer in self.vision.encoder.layers[len(self.vision.encoder.layers) - self._tail_k:]:
            x = layer(x, mask=None)
        return self.vision.post_layernorm(x).astype(mx.float16)

    def _points4(self, feats):
        if self.tail is not None and self._prefix is not None:
            import mlx.core as mx
            p = np.array(self.tail(self._prefix.astype(mx.float32)))[0] * 512
            if self.head4b is not None:
                p = (p + backend.numpy(self.head4b(feats))[0] * 512) / 2
            return p
        p = backend.numpy(self.head4.peak(feats) if self.tip_peak else self.head4(feats))[0] * 512
        if self.head4b is not None:
            p = (p + backend.numpy(self.head4b(feats))[0] * 512) / 2
        return p

    # box scale, shift right, shift down (shares of the box side). The first five are V5;
    # 6-9 (set before any of them was measured) go further: x0.88, x1.12, 3% left, 3% up.
    VOTE_VARIANTS = [(1.0, 0.0, 0.0), (1.06, 0.0, 0.0), (0.94, 0.0, 0.0), (1.0, 0.03, 0.0), (1.0, 0.0, 0.03),
                     (0.88, 0.0, 0.0), (1.12, 0.0, 0.0), (1.0, -0.03, 0.0), (1.0, 0.0, -0.03)]

    def read(self, frame_path: str | Path) -> dict:
        best = self._read_votes(frame_path)
        best = apply_beyond_numbers(best) if self.beyond_numbers else best
        return past_the_last_number(best) if self.past_last else best

    def _read_votes(self, frame_path: str | Path) -> dict:
        if self.vote <= 1:
            return self._read_one(frame_path)
        t0 = time.time()
        outs = []
        for v in self.VOTE_VARIANTS[: self.vote]:
            self._variant = v
            outs.append(self._read_one(frame_path))
        self._variant, self._dial_cache = (1.0, 0.0, 0.0), None
        vals = [o["value"] for o in outs if o["value"] is not None]
        if not vals:
            best = outs[0]
        else:
            m = float(np.median(vals))
            best = min((o for o in outs if o["value"] is not None), key=lambda o: abs(o["value"] - m))  # ties: the plain box
        best = dict(best)
        best["seconds"] = round(time.time() - t0, 2)
        best["signals"] = {**best["signals"], "vote_values": [o["value"] for o in outs],
                           # every read, to study smaller votes and early answers offline
                           "vote_reads": [{"value": o["value"], "numbers_read": o["numbers_read"], "confidence": o["confidence"],
                                           "seconds": o.get("seconds"), "dial_box": (o.get("steps") or {}).get("dial_box"),
                                           "signals": {k: v for k, v in (o.get("signals") or {}).items() if k != "vote_values"}}
                                          for o in outs]}
        return best

    def _read_one(self, frame_path: str | Path) -> dict:
        t0 = time.time()
        frame = Image.open(frame_path).convert("RGB")
        ox = oy = 0
        if self.letterbox and frame.width != frame.height:
            side = max(frame.size)
            ox, oy = (side - frame.width) // 2, (side - frame.height) // 2
            mean = tuple(int(v) for v in np.asarray(frame).reshape(-1, 3).mean(0))
            square = Image.new("RGB", (side, side), mean)
            square.paste(frame, (ox, oy))
            frame = square
        if self._dial_cache is not None and self._dial_cache[0] == str(frame_path):
            (x0, y0), (x1, y1) = self._dial_cache[1]
        else:
            (x0, y0), (x1, y1) = to_corners(backend.numpy(self.dial(encode(self.vision, frame)))[0])
            self._dial_cache = (str(frame_path), ((x0, y0), (x1, y1)))
        s, dx, dy = self._variant
        if (s, dx, dy) != (1.0, 0.0, 0.0):
            cx, cy, bw, bh = (x0 + x1) / 2 + dx * (x1 - x0), (y0 + y1) / 2 + dy * (y1 - y0), (x1 - x0) * s, (y1 - y0) * s
            x0, y0, x1, y1 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
        w, h = frame.size
        box = crop_box([x0 * w, y0 * h, (x1 - x0) * w, (y1 - y0) * h], w, h)
        crop = frame.crop(box).resize((512, 512), Image.LANCZOS)
        crop = self._straighten(crop)
        feats = self._enc(crop)
        p4 = self._points4(feats)
        if self.tta:
            side = box[2] - box[0]
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            acc = [p4]
            for s, dx, dy in [(1.06, 0, 0), (0.94, 0, 0), (1.0, 0.03, 0), (1.0, -0.03, 0), (1.0, 0, 0.03), (1.0, 0, -0.03)][: self.tta]:
                s2 = side * s
                b2 = (cx + dx * side - s2 / 2, cy + dy * side - s2 / 2, cx + dx * side + s2 / 2, cy + dy * side + s2 / 2)
                c2 = frame.crop(tuple(int(round(v)) for v in b2)).resize((512, 512), Image.LANCZOS)
                q = self._points4(self._enc(c2))
                fx = b2[0] + q[:, 0] * s2 / 512
                fy = b2[1] + q[:, 1] * s2 / 512
                acc.append(np.stack([(fx - box[0]) * 512 / side, (fy - box[1]) * 512 / side], axis=1))
            p4 = np.mean(acc, axis=0)
        p7 = backend.numpy(self.head7(feats))[0] * 512
        center, tip, min_end = tuple(p4[2]), tuple(p4[3]), tuple(p4[1])
        radius = float(np.hypot(min_end[0] - center[0], min_end[1] - center[1]))
        signals = self_checks(p4, p7, radius)
        # How smeared each point's heatmap is (share of the cut-out side): a
        # free sign of doubt for the router , stored for now.
        spread4 = backend.numpy(self.head4.spread(feats))[0]
        spread7 = backend.numpy(self.head7.spread(feats))[0]

        crop_path = self.tmp / "crop.jpg"
        crop.save(crop_path, quality=92)
        texts = run_ocr([crop_path])[str(crop_path)]
        marks, windows, mult, reader_info = None, 0, 1.0, None
        if self.scale_rules == "v2" and self.numbers is not None:
            prob = backend.numpy(backend.sigmoid(self.numbers(feats)))[0]
            found, marks, windows = scale_numbers(crop, texts, center, radius, prob, self.tmp)
            mult = multiplier(texts)
            if self.reader_head is not None and marks:
                found, reader_info = self._apply_reader(frame, box, x1 - x0, w, found, marks, center)
            if self.scale_filter == "row" and len(found) >= 3:
                kept = scale_row([{"x": x, "y": y, "angle": angle((x, y), center), "value": v, "text": "", "item": (v, x, y, c)}
                                  for v, x, y, c in found])
                if kept:
                    found = [k["item"] for k in kept]
            if self.radius_tol and len(found) >= 4:
                rad = np.array([math.dist((x, y), center) for _, x, y, _ in found])
                med = float(np.median(rad))
                keep = [f_ for f_, r_ in zip(found, rad) if abs(r_ - med) <= self.radius_tol * med]
                if len(keep) >= 3:
                    found = keep
            if self.mult_rule == "v2" and found:
                from mult_rule import multiplier2
                mult = multiplier2([t["text"] for t in texts], max(v for v, *_ in found))
            vals = sorted({v for v, *_ in found})
            steps_ = [b - a for a, b in zip(vals, vals[1:])]
            # a tachometer scale: whole numbers, step 1, up to 6-12 (without this the
            # head also fired on industrial 0-10 gauges of RPM-10K, 14 photos, 7 right broken)
            tach_like = (len(vals) >= 3 and all(abs(v - round(v)) < 1e-6 for v in vals) and min(steps_) >= 1
                         and 5 <= vals[-1] <= 12 and sorted(steps_)[len(steps_) // 2] == 1)
            if self.tach is not None and mult == 1.0 and tach_like:
                x = backend.mean_max(feats)
                z =(x - np.array(self.tach["mu"])) / np.array(self.tach["sd"])
                if 1 / (1 + math.exp(-(float(z @ np.array(self.tach["w"])) + self.tach["b"]))) >= self.tach["threshold"]:
                    mult = 1000.0
            read_numbers = lambda c, t, pairs: (lambda v: None if v is None else v * mult)(read_v2(c, t, pairs))  # noqa: E731
        elif self.scale_rules == "v2":
            found = numbers_v2(texts, center, radius)
            read_numbers = read_v2
        else:
            found = numbers_with_confidence(texts, center, radius)
            read_numbers = read_by_numbers
        if self.tip_ring and len(found) >= 3:
            ring = float(np.median([math.dist((x, y), center) for _, x, y, _ in found]))
            if math.dist(tip, center) < self.tip_ring * ring:
                w4 = backend.numpy(self.head4.cell_probs(feats))[0, :, 3].reshape(32, 32)
                gy, gx = (np.mgrid[0:32, 0:32] + 0.5) * 16.0
                d = np.hypot(gx - center[0], gy - center[1])
                m = np.where((d >= self.tip_ring * ring) & (d <= 1.4 * ring), w4, 0.0)
                if m.sum() > 1e-3:
                    new_tip = (float((m * gx).sum() / m.sum()), float((m * gy).sum() / m.sum()))
                    signals["tip_ring_moved"] = round(math.dist(new_tip, tip), 1)
                    tip = new_tip
        signals.update(scale_checks(found, center, tip))
        geometry = None
        if self.needle is not None and len(found) >= 2:
            pivot_from = "head"
            if len(found) >= 3:
                pts = [(x, y) for _, x, y, _ in found]
                c, rad, off = circle(pts)
                if believable(c, rad, off, pts):
                    center, pivot_from = c, "numbers"
            length = math.dist(center, tip)
            a_tip = math.degrees(math.atan2(tip[1] - center[1], tip[0] - center[0])) % 360
            a = needle_angle(backend.numpy(backend.sigmoid(self.needle(feats)))[0], center, length)
            disagree = abs((a - a_tip + 180) % 360 - 180)
            if not (self.n2_guard and disagree > self.n2_guard):
                tip = (center[0] + length * math.cos(math.radians(a)), center[1] + length * math.sin(math.radians(a)))
            geometry = {"pivot_from": pivot_from, "line_angle": round(a, 2), "tip_angle": round(a_tip, 2),
                        "line_kept": not (self.n2_guard and disagree > self.n2_guard)}
        for rnd in range(self.tipwin_rounds if self.tipwin is not None and len(found) >= 2 else 0):
            win, wbox = tip_window(frame, *self._to_frame(tip, box), (x1 - x0) * w)
            pk = peaks(backend.numpy(backend.sigmoid(self.tipwin(encode(self.vision, win))))[0])
            moved = 0.0
            if pk:
                if self.tipwin_rule == "weighted":
                    def weight(q):
                        return q[2] * math.exp(-(math.dist(q[:2], (256, 256)) / 128) ** 2)
                    px, py, ps = max(pk, key=weight)
                    ok = weight((px, py, ps)) >= 0.3
                else:
                    px, py, ps = max(pk, key=lambda q: q[2])
                    ok = ps >= 0.3
                if ok:
                    fx = wbox[0] + px * (wbox[2] - wbox[0]) / 512
                    fy = wbox[1] + py * (wbox[3] - wbox[1]) / 512
                    new_tip = self._from_frame((fx, fy), box)
                    moved = math.dist(new_tip, tip)
                    geometry = dict(geometry or {}, tip_window_moved=round(moved, 1), tip_window_score=round(ps, 3), tip_window_rounds=rnd + 1)
                    tip = new_tip
            if moved < 2.0:
                break
        value = read_numbers(center, tip, [(v, x, y) for v, x, y, _ in found])
        path = "scale numbers (text recognition)"
        low = second = high = None
        fallback_reads = None
        if value is None and self.fallback:
            low_xy, second_xy = tuple(p7[4]), tuple(p7[5])
            high_xy = (2 * p7[2][0] - p7[4][0], p7[4][1])
            low, second, high = (self._read_number(crop, xy) for xy in (low_xy, second_xy, high_xy))
            fallback_reads = [low, second, high]
            if low is not None and high is not None:
                from read_scale import choose_low
                low = choose_low(abs(low), second, high)
                value = read_value(center, tip, min_end, mirror(center, min_end), low, high)
            path = "fallback: three numbers read by SmolVLM"
        signals["fallback"] = path.startswith("fallback")

        rotation = {}
        if self.rotations and value is not None:
            if path.startswith("fallback"):
                read_at = lambda c, t, m: read_value(c, t, m, mirror(c, m), low, high)  # noqa: E731
                span = abs(high - low)
            else:
                pairs = [(v, x, y) for v, x, y, _ in found]
                read_at = lambda c, t, m: read_numbers(c, t, pairs)  # noqa: E731
                span = (max(v for v, *_ in found) - min(v for v, *_ in found)) * mult
            try:
                rotation = self._rotation_checks(crop, center, tip, radius, value, read_at)
                vals = [v for v in rotation["rot_values"] if v is not None]
                rotation["rot_spread"] = (max(vals) - min(vals)) / span if span and len(vals) == len(rotation["rot_values"]) else None
            except Exception as e:  # a check must never break the reading
                rotation = {"rot_error": repr(e)}

        if value is None:
            confidence = 0.0
        elif self.router_real is not None:
            confidence = self._confidence_real(signals, spread4, spread7, geometry, reader_info, len(found))
        else:
            confidence = self._confidence(signals)
        return {
            "value": None if value is None else round(value, 3),
            "confidence": round(confidence, 3),
            "decision": "answer" if value is not None and confidence >= self.threshold else "check",
            "scale_path": path,
            # times the printed multiplier, so the evaluation rounds to the right step
            "numbers_read": [v * mult for v, *_ in found],
            "seconds": round(time.time() - t0, 2),
            "signals": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in signals.items()},
            # Where each step looked, for drawing: the dial box in the frame,
            # points and numbers in the 512x512 cut-out.
            "steps": {
                "dial_box": [int(box[0] - ox), int(box[1] - oy), int(box[2] - ox), int(box[3] - oy)],
                # the dial face found by step 0, before the margin, in the photo's own pixels
                "face_box": [round(float(x0 * w - ox), 1), round(float(y0 * h - oy), 1), round(float((x1 - x0) * w), 1), round(float((y1 - y0) * h), 1)],
                "center": [round(float(v), 1) for v in center],
                "tip": [round(float(v), 1) for v in tip],
                "min_end": [round(float(v), 1) for v in min_end],
                "numbers": [[v, round(x, 1), round(y, 1)] for v, x, y, _ in found],
            },
            # Everything needed to re-score other scale rules and router
            # signals later without running the models again.
            "raw": {
                "p4": np.round(p4, 3).tolist(),
                "p7": np.round(p7, 3).tolist(),
                "radius": round(radius, 3),
                "ocr": texts,
                "fallback_reads": fallback_reads,
                "fallback_low_high": None if fallback_reads is None else [low, high],
                "rotation": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rotation.items()},
                "spread4": np.round(spread4, 4).tolist(),
                "spread7": np.round(spread7, 4).tolist(),
                "marks": None if marks is None else [[round(a, 1), round(b, 1), round(s, 3)] for a, b, s in marks],
                "windows_read": windows,
                "multiplier": mult,
                "geometry": geometry,
                "reader": reader_info,
            },
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("frames", nargs="+")
    ap.add_argument("--share-alone", type=float, default=0.8, choices=(1.0, 0.9, 0.8, 0.7, 0.6, 0.5))
    args = ap.parse_args()
    reader = GaugeReader(share_alone=args.share_alone)
    for frame in args.frames:
        print(json.dumps({"frame": str(frame), **reader.read(frame)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
