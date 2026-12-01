"""Procedural dial generator: many different single-needle dials, exact labels.

Why: the heads were trained on one drawn pressure gauge (Meter_Reading). Here
every picture is a different dial: scale sweep (80 to 310 degrees), pivot in
the middle or low (meter-style sectors), range and step of the numbers (0-1.6,
-1-9, 0-250, -40-120 ...), uneven printed numbers, small ticks, fonts, numbers
inside or outside the tick ring, upright or turned along the scale, colour
bands, a second inner scale, needle shape and colour, face and bezel colours,
units and other text, then a scene: background, tilt and turn, size and place
in the frame, light, glare, blur, noise, JPEG.

Labels are exact because the dial is drawn from them: the points the heads
learn (max_end, min_end = outer ends of the highest and lowest ticks, the
pivot, the needle tip, and the low, second and high printed numbers), the face
box, the value and the range, every printed number with its place, and the tips
of the other pointers if any (marker_tips, frame pixels like the points).

Fonts: --fonts takes a folder of .ttf/.otf files (or a comma-separated list). Without it the
generator uses the system's fonts: the macOS list below (the one the released weights were trained
with), else common Linux or Windows fonts, else Pillow's built-in font. Any font works; open ones
(SIL OFL, Apache, Ubuntu Font Licence) let you publish the pictures too.

usage: synth_dials.py --out data/synth --count 3000 [--seed 0] [--workers 6] [--fonts DIR]
       [--panel-share 0.0] [--second-needle-share 0.0] [--real-markers] [--two-scale-share 0.0]
       [--append]  (append: add to the existing splits)
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

FRAME = 1024
D = 1400  # dial drawing canvas, drawn large and shrunk for smooth edges

_FONT_FILES = [
    "/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/HelveticaNeue.ttc",
    "/System/Library/Fonts/Avenir Next Condensed.ttc", "/System/Library/Fonts/Avenir Next.ttc",
    "/System/Library/Fonts/Supplemental/Futura.ttc", "/System/Library/Fonts/Supplemental/DIN Alternate Bold.ttf",
    "/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/Supplemental/Arial Narrow.ttf",
    "/System/Library/Fonts/Supplemental/Arial Narrow Bold.ttf", "/System/Library/Fonts/Supplemental/Tahoma.ttf",
    "/System/Library/Fonts/Supplemental/Tahoma Bold.ttf", "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
    "/System/Library/Fonts/Supplemental/Georgia.ttf", "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
    "/System/Library/Fonts/Supplemental/GillSans.ttc", "/System/Library/Fonts/Optima.ttc",
    "/System/Library/Fonts/Supplemental/Impact.ttf", "/System/Library/Fonts/SFCompact.ttf",
]
_OTHER_SYSTEMS = [  # tried when none of the macOS fonts is there
    "/usr/share/fonts/truetype/dejavu/DejaVuSans*.ttf", "/usr/share/fonts/truetype/liberation*/Liberation*.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-*.ttf", "/usr/share/fonts/truetype/freefont/FreeSans*.ttf",
    "/usr/share/fonts/truetype/ubuntu/Ubuntu-*.ttf", "/usr/share/fonts/dejavu*/DejaVuSans*.ttf",
    "/usr/share/fonts/liberation*/Liberation*.ttf", "C:/Windows/Fonts/arial*.ttf", "C:/Windows/Fonts/tahoma*.ttf",
    "C:/Windows/Fonts/times*.ttf", "C:/Windows/Fonts/georgia*.ttf", "C:/Windows/Fonts/impact.ttf",
    "C:/Windows/Fonts/cour*.ttf", "C:/Windows/Fonts/verdana*.ttf",
]


def find_fonts(spec: str | None = None) -> list[str]:
    """Font files for the dial text: `spec` (a folder or a comma-separated list), else the system's."""
    if spec:
        paths = [Path(s) for s in spec.split(",")]
        files = [str(f) for p in paths for f in (sorted(p.glob("*.[ot]t[fc]")) if p.is_dir() else [p]) if f.exists()]
        if not files:
            raise SystemExit(f"no .ttf/.otf/.ttc fonts in {spec}")
        return files
    mac = [f for f in _FONT_FILES if Path(f).exists()]
    if mac:
        return mac
    import glob
    return sorted({f for pat in _OTHER_SYSTEMS for f in glob.glob(pat)})


FONTS = find_fonts()  # empty -> Pillow's built-in font (see load_font)


def set_fonts(files: list[str]) -> None:
    global FONTS
    FONTS = files


def font_file(rng: random.Random) -> str | None:
    """A random font of the set (drawn before the size, as the released weights' data was), or None."""
    return rng.choice(FONTS) if FONTS else None


def load_font(file: str | None, size: int):
    """The font at this size; Pillow's own scalable font when there are no font files."""
    return ImageFont.truetype(file, size) if file else ImageFont.load_default(size=size)
UNITS = ["bar", "psi", "MPa", "kPa", "kgf/cm²", "°C", "°F", "V", "A", "mA", "kV", "km/h", "MPH",
         "x1000 r/min", "RPM", "%RH", "mmHg", "inHg", "mbar", "kg", "W", "Hz", "µA", ""]
OTHER_TEXT = ["MANOMETER", "PRESSURE", "Cl. 1.6", "Cl. 2.5", "EN 837-1", "GAUGE", "DN63", "DN100",
              "TEMP", "AMPERE", "VOLT", "Made in", "No. 4521", "1.5", "IP65", "OIL", "WATER", "GAS", "AIR"]


# ---------------------------------------------------------------- the scale

def pick_scale(rng: random.Random, most: int = 10) -> dict:
    """Printed numbers, the value each one stands for, the minor ticks."""
    if rng.random() < 0.88:
        step = rng.choice([0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000])
        n = rng.randint(3, most)
        r = rng.random()
        if r < 0.72:
            start = 0.0
        elif r < 0.9:
            start = -step * rng.randint(1, max(1, n // 2))
        else:
            start = step * rng.randint(1, 3)
        values = [start + i * step for i in range(n + 1)]
        decimals = max(0, -math.floor(math.log10(step) + 1e-9)) if step < 1 else 0
        if step in (0.25, 2.5, 25, 250) and step < 1:
            decimals = 2
        elif step == 2.5:
            decimals = 1
        printed = [fmt(v, decimals, rng) for v in values]
    else:
        # A range divided evenly and printed rounded, like -1 0.8 2.5 4.3 6.
        low, high = rng.choice([(-1, 6), (-1, 9), (-1, 15), (0, 0.6), (0, 6), (-0.1, 0.6), (0, 1.6), (0, 7)])
        k = rng.choice([4, 5, 6])
        values = [low + (high - low) * i / k for i in range(k + 1)]
        printed = [fmt(round(v, 1), 1, rng) for v in values]
    minor = rng.choice([1, 2, 4, 5, 5, 10, 10])
    return {"values": values, "printed": printed, "minor": minor}


def fmt(v: float, decimals: int, rng: random.Random) -> str:
    s = f"{v:.{decimals}f}"
    if decimals and rng.random() < 0.5:
        s = s.rstrip("0").rstrip(".")
    if s in ("-0", "-0.0"):
        s = "0"
    return s


# ---------------------------------------------------------------- geometry

def polar(p, r, phi):
    """Point at distance r from p, at angle phi degrees clockwise from 12 o'clock."""
    a = math.radians(phi)
    return (p[0] + r * math.sin(a), p[1] - r * math.cos(a))


def homography(src, dst) -> np.ndarray:
    a = []
    for (x, y), (u, v) in zip(src, dst):
        a.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        a.append([0, 0, 0, x, y, 1, -v * x, -v * y])
    h = np.linalg.solve(np.array(a, float), np.array([c for uv in dst for c in uv], float))
    return np.append(h, 1).reshape(3, 3)


def apply(h: np.ndarray, p) -> tuple[float, float]:
    x, y, w = h @ np.array([p[0], p[1], 1.0])
    return (float(x / w), float(y / w))


def colour(rng, base, spread=18):
    return tuple(int(min(255, max(0, c + rng.randint(-spread, spread)))) for c in base)


# ---------------------------------------------------------------- the dial

# v1.6: unit pairs of real two-scale dials: (main unit, second unit, factor, offset), second = main * factor + offset
SCALE_PAIRS = [("bar", "psi", 14.5038, 0.0), ("MPa", "psi", 145.038, 0.0), ("kgf/cm²", "psi", 14.2233, 0.0),
               ("kPa", "psi", 0.145038, 0.0), ("psi", "bar", 0.0689476, 0.0), ("psi", "kPa", 6.89476, 0.0),
               ("°C", "°F", 1.8, 32.0), ("°F", "°C", 1 / 1.8, -32 / 1.8), ("km/h", "MPH", 0.621371, 0.0),
               ("MPH", "km/h", 1.60934, 0.0), ("kg", "lb", 2.20462, 0.0), ("mbar", "inHg", 0.0295300, 0.0),
               ("kPa", "mmHg", 7.50062, 0.0), ("bar", "kPa", 100.0, 0.0)]
NICE_STEPS = [0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 2500, 5000]


def second_values(low: float, high: float, factor: float, offset: float) -> tuple[list[float], float] | None:
    """The second scale's printed values over the main range: a round step giving 3 to 10 numbers."""
    a, b = sorted((low * factor + offset, high * factor + offset))
    for step in NICE_STEPS:
        k0, k1 = math.ceil(a / step - 1e-9), math.floor(b / step + 1e-9)
        if 2 <= k1 - k0 <= 9:
            return [round(k * step, 6) for k in range(k0, k1 + 1)], step
    return None


def draw_second_scale(rng, d, p, angle_of, low, high, r_out, r_in, gap, font_px, major_len, width, labels_outside, ink):
    """A second scale inside the first (v1.6): its own ticks and numbers at the angles its values fall on.
    Returns its labels in dial-canvas pixels, or None when it does not fit."""
    main, unit, factor, offset = rng.choice(SCALE_PAIRS)
    vals = second_values(low, high, factor, offset)
    colour = rng.choice([(200, 30, 30), (200, 30, 30), (30, 60, 170), ink])
    minor = rng.choice([1, 2, 5])
    f2_px = font_px * rng.uniform(0.6, 0.85)
    f2_file = font_file(rng)
    r2_out = (r_in - gap * 0.6) if labels_outside else (r_in - gap * 2 - font_px * 2.2)
    len2 = major_len * rng.uniform(0.4, 0.7)
    r2_num = r2_out - len2 - gap * 0.6 - f2_px * 0.7
    if vals is None or r2_num < 0.38 * r_out:
        return None
    values, step = vals
    gaps = [abs(angle_of((b - offset) / factor) - angle_of((a - offset) / factor)) for a, b in itertools.pairwise(values)]
    spacing = r2_num * math.radians(min(gaps)) if gaps else r2_num
    widest = max(len(fmt(v, 2, random.Random(0))) for v in values)
    f2_px = min(f2_px, 0.6 * spacing, 0.85 * spacing / (0.62 * widest))
    if f2_px < 0.035 * r_out:  # too crowded to print
        return None
    f2 = load_font(f2_file, max(10, int(f2_px)))
    labels, ticks = [], []
    for i, v2 in enumerate(values):
        for j in range(minor if i < len(values) - 1 else 1):
            w = v2 + step * j / minor
            v = (w - offset) / factor
            if not (min(low, high) - 1e-9 <= v <= max(low, high) + 1e-9):
                continue
            phi = angle_of(v)
            length = len2 if j == 0 else len2 * 0.5
            d.line((*polar(p, r2_out, phi), *polar(p, r2_out - length, phi)), fill=tuple(colour) + (255,), width=max(1, width if j == 0 else width // 2 or 1))
            ticks.append([float(w), j == 0, polar(p, r2_out, phi), polar(p, r2_out - length, phi)])
        phi = angle_of((v2 - offset) / factor)
        text = fmt(v2, 0 if step >= 1 else (1 if step >= 0.1 and step not in (0.25,) else 2), rng)
        x, y = polar(p, r2_num, phi)
        bx = d.textbbox((0, 0), text, font=f2)
        d.text((x - (bx[0] + bx[2]) / 2, y - (bx[1] + bx[3]) / 2), text, font=f2, fill=tuple(colour) + (255,))
        labels.append([float(v2), text, x, y])
    return {"main_unit": main, "unit": unit, "factor": factor, "offset": offset, "colour": list(colour),
            "labels": labels, "ticks": ticks, "inner_room": r2_num - f2_px}


def draw_dial(rng: random.Random, scale: dict, panel: bool = False, second_share: float = 0.0, real_markers: bool = False,
              two_scale_share: float = 0.0) -> tuple[Image.Image, dict]:
    """A round gauge, or (panel=True) a panel meter: a rectangular face in a
    dark case, pivot at the bottom, a sector scale of about 90 degrees with the
    numbers above the arc, the pivot often hidden under a cover plate."""
    img = Image.new("RGBA", (D, D), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    c = (D / 2, D / 2)
    rb = 0.49 * D
    rf = rb * (1 - rng.uniform(0.03, 0.14))
    dark = rng.random() < (0.05 if panel else 0.2)
    face = colour(rng, rng.choice([(20, 20, 22), (30, 30, 60)]) if dark else rng.choice(
        [(250, 250, 248), (245, 240, 225), (235, 235, 235), (250, 248, 240), (225, 230, 225)]), 10)
    ink = colour(rng, (240, 240, 240) if dark else rng.choice([(15, 15, 15), (30, 30, 40), (20, 20, 80)]), 10)

    if panel:
        fw = rf * 2 * rng.uniform(0.8, 0.98)
        fh = fw * rng.uniform(0.6, 1.0)
        case = colour(rng, rng.choice([(25, 25, 28), (60, 60, 65), (200, 200, 200), (40, 40, 40)]), 10)
        cw, ch = fw / 2 + rf * rng.uniform(0.04, 0.12), fh / 2 + rf * rng.uniform(0.04, 0.12)
        d.rounded_rectangle((c[0] - cw, c[1] - ch, c[0] + cw, c[1] + ch), radius=int(rf * 0.05), fill=case + (255,))
        face_box = (c[0] - fw / 2, c[1] - fh / 2, c[0] + fw / 2, c[1] + fh / 2)
        d.rectangle(face_box, fill=face + (255,))
        outline = [(face_box[0], face_box[1]), (face_box[2], face_box[1]), (face_box[2], face_box[3]), (face_box[0], face_box[3])]
    else:
        # Bezel: metal, black or brass, shaded in rings.
        bezel = rng.choice([(200, 200, 205), (40, 40, 42), (180, 150, 80), (150, 150, 155), (230, 230, 230)])
        for i in range(24):
            t = i / 23
            shade = 0.75 + 0.45 * math.sin(math.pi * t)
            r = rb - (rb - rf) * t
            d.ellipse((c[0] - r, c[1] - r, c[0] + r, c[1] + r), fill=tuple(int(min(255, v * shade)) for v in bezel) + (255,))
        for i in range(12):
            r = rf * (1 - i / 12)
            f = 1 - 0.06 * (1 - i / 11) * rng.random()
            d.ellipse((c[0] - r, c[1] - r, c[0] + r, c[1] + r), fill=tuple(int(v * f) for v in face) + (255,))
        outline = [(c[0] + rf * math.cos(t), c[1] + rf * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 72)]

    # Scale sweep and pivot.
    kind = rng.random()
    if kind < 0.45:
        sweep, py = 270.0, 0.0
    elif kind < 0.6:
        sweep, py = rng.uniform(230, 250), 0.0
    elif kind < 0.72:
        sweep, py = rng.uniform(170, 200), rng.choice([0.0, 0.0, 0.15])
    elif kind < 0.78:
        sweep, py = rng.uniform(280, 310), 0.0
    elif kind < 0.9:
        sweep, py = rng.uniform(80, 120), rng.uniform(0.25, 0.45)
    else:
        sweep, py = rng.uniform(200, 230), 0.0
    centre_angle = rng.uniform(-25, 25) if rng.random() < 0.15 else 0.0
    clockwise = rng.random() < 0.95
    p = (c[0], c[1] + py * rf)

    labels_outside = rng.random() < (0.5 if py > 0 else 0.15)
    font_px = rf * rng.uniform(0.07, 0.12) * (0.8 if py > 0 else 1.0)
    major_len = rf * rng.uniform(0.07, 0.14)
    room = 0.93 * rf - (font_px * 1.4 if labels_outside else 0)

    def fits(r):
        return all(math.dist(polar(p, r, centre_angle - sweep / 2 + sweep * t), c) <= room for t in np.linspace(0, 1, 25))

    lo, hi = 0.2 * rf, 2.0 * rf
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if fits(mid) else (lo, mid)
    r_out = lo * rng.uniform(0.92, 1.0)

    if panel:
        sweep, centre_angle = rng.uniform(80, 100), 0.0
        labels_outside = rng.random() < 0.85
        font_px = fh * rng.uniform(0.06, 0.1)
        major_len = fh * rng.uniform(0.05, 0.1)
        p = (c[0], face_box[3] - fh * rng.uniform(0.0, 0.12))
        # Arc top a little below the face top, leaving room for the numbers;
        # arc ends inside the face sideways.
        top_room = fh * rng.uniform(0.12, 0.2) + (font_px * 1.4 if labels_outside else 0)
        r_out = min(p[1] - (face_box[1] + top_room), 0.44 * fw / math.sin(math.radians(sweep / 2)))
        py = (p[1] - c[1]) / rf
    r_in = r_out - major_len
    values, printed, minor = scale["values"], scale["printed"], scale["minor"]
    low, high = values[0], values[-1]

    def angle_of(v):
        t = (v - low) / (high - low)
        if not clockwise:
            t = 1 - t
        return centre_angle - sweep / 2 + sweep * t

    # Colour bands.
    if rng.random() < 0.3:
        for _ in range(rng.randint(1, 3)):
            a, b = sorted(rng.uniform(low, high) for _ in range(2))
            band = rng.choice([(40, 170, 60), (230, 40, 40), (240, 200, 30)])
            a0, a1 = sorted((angle_of(a), angle_of(b)))
            w = int(major_len * rng.uniform(0.3, 0.8))
            r = r_in + w / 2 if rng.random() < 0.5 else r_out - w / 2
            d.arc((p[0] - r, p[1] - r, p[0] + r, p[1] + r), a0 - 90, a1 - 90, fill=band + (255,), width=w)

    # Arc line and ticks.
    width = max(2, int(rf * rng.uniform(0.006, 0.016)))
    a0, a1 = sorted((angle_of(low), angle_of(high)))
    if rng.random() < 0.6:
        r = r_out if rng.random() < 0.6 else r_in + major_len * 0.4
        d.arc((p[0] - r, p[1] - r, p[0] + r, p[1] + r), a0 - 90, a1 - 90, fill=ink + (255,), width=width)
    major_w = int(width * rng.choice([1.5, 2, 2.5]))
    ticks = []  # [value, major, outer end, inner end] for the labels
    for i in range(len(values) - 1):
        for j in range(minor):
            v = values[i] + (values[i + 1] - values[i]) * j / minor
            if j == 0:
                length, w = major_len, major_w
            else:
                length, w = major_len * (0.6 if (minor == 10 and j == 5) else 0.4), width
            phi = angle_of(v)
            d.line((*polar(p, r_out, phi), *polar(p, r_out - length, phi)), fill=ink + (255,), width=w)
            ticks.append([float(v), j == 0, polar(p, r_out, phi), polar(p, r_out - length, phi)])
    d.line((*polar(p, r_out, angle_of(high)), *polar(p, r_in, angle_of(high))), fill=ink + (255,), width=major_w)
    ticks.append([float(high), True, polar(p, r_out, angle_of(high)), polar(p, r_in, angle_of(high))])

    # Printed numbers.
    # No bigger than the room between neighbouring numbers along the arc.
    spacing = r_out * math.radians(sweep) / max(1, len(values) - 1)
    widest = max(len(t) for t in scale["printed"])
    font_px = min(font_px, 0.6 * spacing, 0.85 * spacing / (0.62 * widest))
    font = load_font(font_file(rng), max(10, int(font_px)))
    turned = rng.random() < 0.15
    gap = rf * rng.uniform(0.03, 0.07)
    label_points = []
    red_from = len(values) - rng.randint(1, 2) if rng.random() < 0.1 else len(values)
    for i, (v, text) in enumerate(zip(values, printed)):
        phi = angle_of(v)
        tw, th = text_size(font, text)
        extent = max(tw, th) / 2 if not turned else th / 2
        r = (r_out + gap + extent) if labels_outside else (r_in - gap - extent)
        x, y = polar(p, r, phi)
        fill = (210, 30, 30) if i >= red_from else ink
        if turned:
            put_turned(img, text, font, (x, y), phi, fill)
        else:
            bx = d.textbbox((0, 0), text, font=font)
            d.text((x - (bx[0] + bx[2]) / 2, y - (bx[1] + bx[3]) / 2), text, font=font, fill=fill + (255,))
        label_points.append((x, y))

    # Second scale. v1.6 (--two-scale-share): a labelled second scale inside the first, in its own unit, numbers at
    # their own places (psi under bar, °F under °C), so that a head can learn which numbers are the main scale's.
    # Without it, the older unlabelled inner scale below (kept so that seeds draw the same dials).
    second_scale = None
    if two_scale_share > 0:
        if rng.random() < two_scale_share and py == 0 and not panel:
            second_scale = draw_second_scale(rng, d, p, angle_of, low, high, r_out, r_in, gap, font_px, major_len,
                                             width, labels_outside, ink)
    elif rng.random() < 0.15 and not labels_outside and py == 0:
        factor = rng.choice([14.5, 0.1, 10, 1.8])
        r2 = r_in - gap * 2 - font_px * 2.2
        f2 = load_font(font_file(rng), max(10, int(font_px * 0.7)))
        red = (200, 30, 30)
        for v in values[:: max(1, len(values) // 4)]:
            phi = angle_of(v)
            d.line((*polar(p, r2, phi), *polar(p, r2 - major_len * 0.5, phi)), fill=red + (255,), width=width)
            text = f"{v * factor:.0f}"
            bx = d.textbbox((0, 0), text, font=f2)
            x, y = polar(p, r2 - major_len * 0.5 - font_px * 0.6, phi)
            d.text((x - (bx[0] + bx[2]) / 2, y - (bx[1] + bx[3]) / 2), text, font=f2, fill=red + (255,))

    # Units and other text near the pivot.
    small_file = font_file(rng)
    small = load_font(small_file, max(10, int(font_px * rng.uniform(0.6, 1.1))))
    texts = [rng.choice(UNITS)] + rng.sample(OTHER_TEXT, rng.randint(0, 2))
    if second_scale:
        texts[0] = second_scale["main_unit"]
    for k, text in enumerate(t for t in texts if t):
        side = 1 if py == 0 else -1
        y = p[1] + side * (r_in * (0.3 + 0.18 * k)) if py == 0 else p[1] - r_in * (0.35 + 0.15 * k)
        if second_scale:  # inside the second scale's ring
            if k > 1:
                break
            y = p[1] + min(r_in * (0.3 + 0.18 * k), second_scale["inner_room"] * (0.35 + 0.3 * k))
        bx = d.textbbox((0, 0), text, font=small)
        d.text((p[0] - (bx[0] + bx[2]) / 2, y - (bx[1] + bx[3]) / 2), text, font=small, fill=ink + (255,))
    if second_scale:  # its unit above the pivot, in its colour
        text = second_scale["unit"]
        bx = d.textbbox((0, 0), text, font=small)
        y = p[1] - min(r_in * rng.uniform(0.25, 0.4), 0.6 * second_scale["inner_room"])
        d.text((p[0] - (bx[0] + bx[2]) / 2, y - (bx[1] + bx[3]) / 2), text, font=small, fill=tuple(second_scale["colour"]) + (255,))

    # The needle.
    value = rng.uniform(low, high)
    phi = angle_of(value)
    length = r_out * rng.uniform(0.85, 1.02) if not labels_outside else r_out * rng.uniform(0.9, 1.0)
    tip = polar(p, length, phi)
    base = rf * rng.uniform(0.012, 0.04)
    tail = length * rng.uniform(0.0, 0.28)
    if real_markers:  # as on real dials: a dark main needle mostly (white on dark faces), a red one now and then
        needle_colour = rng.choices([(10, 10, 10), (20, 20, 120), (240, 240, 240) if dark else (10, 10, 10), (200, 20, 20), (220, 60, 20)],
                                    weights=[0.6, 0.1, 0.15, 0.1, 0.05])[0]
    else:
        needle_colour = rng.choice([(10, 10, 10), (200, 20, 20), (220, 60, 20), (20, 20, 120), (240, 240, 240) if dark else (10, 10, 10)])
    u = (math.sin(math.radians(phi)), -math.cos(math.radians(phi)))
    n = (-u[1], u[0])
    back = (p[0] - u[0] * tail, p[1] - u[1] * tail)
    if rng.random() < 0.3:  # shadow
        sh = Image.new("RGBA", img.size, (0, 0, 0, 0))
        ImageDraw.Draw(sh).line((*back, *tip), fill=(0, 0, 0, 90), width=int(base))
        sh = sh.filter(ImageFilter.GaussianBlur(base * 0.6))
        img.alpha_composite(sh, (int(base * 0.6), int(base * 0.8)))
        d = ImageDraw.Draw(img)
    # A second, thinner pointer (a red max/drag pointer or a set-point hand),
    # at another value, under or over the main needle. The main needle is the
    # labelled tip; the pointers' tips are saved apart (marker_tips, every
    # pointer drawn). Drawn only when asked, so older seeds draw the same dials.
    # With --real-markers a dial missing the first draw gets a second chance
    # below (the older kind of pointer): the share of dials with a pointer is
    # 1 - (1 - S)^2, 0.84 for S = 0.6 (kept so that seeds draw the same dials).
    second = None
    markers = []
    if real_markers and second_share > 0 and rng.random() < second_share:
        # set-point and max (drag) pointers as on real gauges: mostly red or orange, thin, reaching
        # the scale; one or two; a drag pointer often just past the needle
        dark_main = sum(needle_colour) < 200
        for _ in range(1 if rng.random() < 0.8 else 2):
            near = rng.random() < 0.3
            v2 = value + (high - low) * rng.uniform(0.02, 0.12) * rng.choice([-1, 1]) if near else rng.uniform(low, high)
            markers.append({
                "phi": angle_of(min(max(v2, low), high)),
                "len": r_out * rng.uniform(0.85, 1.05),
                "col": rng.choices([(210, 25, 25), (230, 120, 20), (30, 130, 40), (230, 200, 30), (200, 20, 20) if dark_main else (40, 40, 40)],
                                   weights=[0.55, 0.15, 0.1, 0.05, 0.15])[0],
                "w": max(2, int(base * rng.uniform(0.15, 0.4))),
                "over": rng.random() < 0.4,
                "knob": rng.random() < 0.5,
            })
        second = markers[0]
    elif second_share > 0 and rng.random() < second_share:
        second = {
            "phi": angle_of(rng.uniform(low, high)),
            "len": r_out * rng.uniform(0.8, 1.0),
            "col": rng.choice([(210, 25, 25), (230, 120, 20), (30, 130, 40), (40, 40, 40)]),
            "w": max(2, int(base * rng.uniform(0.2, 0.45))),
            "over": rng.random() < 0.4,
            "knob": rng.random() < 0.5,
        }

    markers = markers or ([second] if second else [])

    def draw_second(draw, second):
        t2, b2 = polar(p, second["len"], second["phi"]), polar(p, -second["len"] * 0.12, second["phi"])
        draw.line((*b2, *t2), fill=second["col"] + (255,), width=second["w"])
        if second["knob"]:
            k = rf * 0.035
            draw.ellipse((p[0] - k, p[1] - k, p[0] + k, p[1] + k), fill=second["col"] + (255,))

    for m in markers:
        if not m["over"]:
            draw_second(d, m)
    if rng.random() < 0.65:
        tip_w = base * rng.uniform(0.05, 0.25)
        poly = [
            (tip[0] + n[0] * tip_w, tip[1] + n[1] * tip_w),
            (p[0] + n[0] * base / 2, p[1] + n[1] * base / 2),
            (back[0] + n[0] * base * 0.35, back[1] + n[1] * base * 0.35),
            (back[0] - n[0] * base * 0.35, back[1] - n[1] * base * 0.35),
            (p[0] - n[0] * base / 2, p[1] - n[1] * base / 2),
            (tip[0] - n[0] * tip_w, tip[1] - n[1] * tip_w),
        ]
        d.polygon(poly, fill=needle_colour + (255,))
    else:
        d.line((*back, *tip), fill=needle_colour + (255,), width=max(2, int(base * 0.4)))
        if tail > 0 and rng.random() < 0.5:
            q = (p[0] - u[0] * tail * 0.8, p[1] - u[1] * tail * 0.8)
            rr = base * 0.9
            d.ellipse((q[0] - rr, q[1] - rr, q[0] + rr, q[1] + rr), fill=needle_colour + (255,))
    for m in markers:
        if m["over"]:
            draw_second(d, m)
    cap = rf * rng.uniform(0.03, 0.09)
    cap_colour = rng.choice([needle_colour, (60, 60, 60), (190, 190, 195), (160, 30, 30)])
    d.ellipse((p[0] - cap, p[1] - cap, p[0] + cap, p[1] + cap), fill=cap_colour + (255,))

    covered = panel and rng.random() < 0.7
    if covered:  # the plate over the pivot, with a zero-adjust screw
        top = p[1] - fh * rng.uniform(0.2, 0.4)
        plate = colour(rng, rng.choice([(30, 30, 32), (70, 70, 75), (150, 150, 155), (200, 200, 205)]), 12)
        d.rectangle((face_box[0], top, face_box[2], face_box[3]), fill=plate + (rng.randint(215, 255),))
        sr = fh * 0.05
        sx, sy = c[0] + rng.uniform(-0.1, 0.1) * fw, (top + face_box[3]) / 2
        d.ellipse((sx - sr, sy - sr, sx + sr, sy + sr), fill=colour(rng, (120, 120, 120), 30) + (255,))

    # Glass glare.
    if rng.random() < 0.4:
        glare = Image.new("RGBA", img.size, (0, 0, 0, 0))
        gx, gy = c[0] + rng.uniform(-0.4, 0.4) * rf, c[1] + rng.uniform(-0.5, 0.1) * rf
        gw, gh = rf * rng.uniform(0.3, 0.9), rf * rng.uniform(0.1, 0.35)
        ImageDraw.Draw(glare).ellipse((gx - gw, gy - gh, gx + gw, gy + gh), fill=(255, 255, 255, rng.randint(40, 130)))
        glare = glare.filter(ImageFilter.GaussianBlur(rf * 0.06))
        mask = Image.new("L", img.size, 0)
        ImageDraw.Draw(mask).polygon(outline, fill=255)
        glare.putalpha(Image.fromarray(np.minimum(np.array(glare.getchannel("A")), np.array(mask))))
        img.alpha_composite(glare)

    ordered = sorted(range(len(values)), key=lambda i: values[i])
    points = {
        "max_end": polar(p, r_out, angle_of(high)),
        "min_end": polar(p, r_out, angle_of(low)),
        "center": p,
        "tip": tip,
        "label_min": label_points[ordered[0]],
        "label_second": label_points[ordered[1]],
        "label_max": label_points[ordered[-1]],
    }
    info = {
        "points": points, "value": value, "low": low, "high": high,
        "labels": [[float(v), t, *label_points[i]] for i, (v, t) in enumerate(zip(values, printed))],
        "ticks": ticks,
        "marker_tips": [polar(p, m["len"], m["phi"]) for m in markers],
        "outline": outline, "round": not panel, "bottom": (c[0], c[1] + rb),
        "unit": texts[0],
        "second_scale": second_scale,
        "style": {"panel": panel, "covered": covered, "second_needle": bool(second), "markers": len(markers), "sweep": round(sweep), "pivot_low": round(py, 2),
                  "clockwise": clockwise, "dark": dark, "labels_outside": labels_outside,
                  "turned_numbers": turned, "minor": minor},
    }
    return img, info


def text_size(font, text):
    bx = font.getbbox(text)
    return bx[2] - bx[0], bx[3] - bx[1]


def put_turned(img, text, font, xy, phi, fill):
    bx = font.getbbox(text)
    w, h = bx[2] - bx[0] + 8, bx[3] - bx[1] + 8
    t = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(t).text((4 - bx[0], 4 - bx[1]), text, font=font, fill=fill + (255,))
    t = t.rotate(-phi if -90 <= ((phi + 180) % 360 - 180) <= 90 else 180 - phi, expand=True, resample=Image.BICUBIC)
    img.alpha_composite(t, (int(xy[0] - t.width / 2), int(xy[1] - t.height / 2)))


# ---------------------------------------------------------------- the scene

def background(rng: random.Random) -> Image.Image:
    g = np.random.default_rng(rng.randint(0, 2**31))
    # Mostly shades of one colour, a little tint: real walls and machines, not a rainbow.
    small = 0.8 * g.random((6, 6, 1)) + 0.2 * g.random((6, 6, 3))
    base = np.array(colour(rng, rng.choice([(120, 120, 120), (90, 100, 110), (150, 140, 120), (60, 60, 60), (200, 200, 195)]), 40), float)
    field = Image.fromarray((small * 255).astype(np.uint8)).resize((FRAME, FRAME), Image.BICUBIC)
    arr = np.array(field, float) / 255.0
    img = np.clip(base[None, None] * (0.6 + 0.8 * arr), 0, 255).astype(np.uint8)
    bg = Image.fromarray(img).convert("RGBA")
    d = ImageDraw.Draw(bg)
    for _ in range(rng.randint(2, 9)):
        col = colour(rng, rng.choice([(80, 80, 85), (170, 170, 175), (140, 60, 40), (40, 90, 140), (200, 180, 60), (30, 30, 30)]), 30)
        shape = rng.random()
        if shape < 0.45:  # pipe
            x0, y0 = rng.uniform(-100, FRAME), rng.uniform(-100, FRAME)
            if rng.random() < 0.5:
                d.rectangle((-10, y0, FRAME + 10, y0 + rng.uniform(30, 160)), fill=col + (255,))
            else:
                d.rectangle((x0, -10, x0 + rng.uniform(30, 160), FRAME + 10), fill=col + (255,))
        elif shape < 0.75:
            x0, y0 = rng.uniform(-200, FRAME), rng.uniform(-200, FRAME)
            d.rectangle((x0, y0, x0 + rng.uniform(80, 500), y0 + rng.uniform(80, 500)), fill=col + (255,))
        else:
            x0, y0, r = rng.uniform(0, FRAME), rng.uniform(0, FRAME), rng.uniform(20, 160)
            d.ellipse((x0 - r, y0 - r, x0 + r, y0 + r), fill=col + (255,))
    return bg.filter(ImageFilter.GaussianBlur(rng.uniform(0, 6)))


def make(index: int, seed: int, panel_share: float = 0.0, second_share: float = 0.0, real_markers: bool = False,
         two_scale_share: float = 0.0) -> dict:
    rng = random.Random(seed * 1_000_003 + index)
    panel = rng.random() < panel_share
    scale = pick_scale(rng, most=6 if panel else 10)
    dial, info = draw_dial(rng, scale, panel=panel, second_share=second_share, real_markers=real_markers,
                           two_scale_share=two_scale_share)

    size = int(FRAME * rng.uniform(0.3, 0.92))
    dial = dial.resize((size, size), Image.LANCZOS)
    s = size / D
    half = size / 2
    turn = math.radians(rng.uniform(-20, 20) if rng.random() < 0.7 else rng.uniform(-6, 6))
    jitter = rng.uniform(0.0, 0.12) * size
    ox = rng.uniform(half * 0.9, FRAME - half * 0.9)
    oy = rng.uniform(half * 0.9, FRAME - half * 0.9)
    src = [(0, 0), (size, 0), (size, size), (0, size)]
    dst = []
    for x, y in src:
        dx, dy = x - half, y - half
        rx = dx * math.cos(turn) - dy * math.sin(turn)
        ry = dx * math.sin(turn) + dy * math.cos(turn)
        dst.append((ox + rx + rng.uniform(-jitter, jitter), oy + ry + rng.uniform(-jitter, jitter)))
    h = homography(src, dst)
    inv = np.linalg.inv(h)
    inv = inv / inv[2, 2]
    warped = dial.transform((FRAME, FRAME), Image.PERSPECTIVE, tuple(inv.flatten()[:8]), Image.BICUBIC)

    frame = background(rng)
    fd = ImageDraw.Draw(frame)
    if info["round"] and rng.random() < 0.4:  # the stem the gauge sits on
        bottom = apply(h, (info["bottom"][0] * s, info["bottom"][1] * s))
        w = size * rng.uniform(0.08, 0.16)
        metal = colour(rng, (170, 160, 120) if rng.random() < 0.5 else (150, 150, 155), 20)
        fd.rectangle((bottom[0] - w, bottom[1] - w, bottom[0] + w, bottom[1] + size * 0.35), fill=metal + (255,))
    frame.alpha_composite(warped)

    # Light, colour, blur, noise.
    rgb = frame.convert("RGB")
    rgb = ImageEnhance.Brightness(rgb).enhance(rng.uniform(0.6, 1.3))
    rgb = ImageEnhance.Contrast(rgb).enhance(rng.uniform(0.6, 1.3))
    rgb = ImageEnhance.Color(rgb).enhance(rng.uniform(0.4, 1.3))
    arr = np.array(rgb, float)
    yy, xx = np.mgrid[0:FRAME, 0:FRAME] / FRAME
    gx, gy = rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5)
    arr *= (1 + gx * (xx - 0.5) + gy * (yy - 0.5))[..., None]
    arr += np.random.default_rng(index + seed).normal(0, rng.uniform(0, 8), arr.shape)
    rgb = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    blur = rng.uniform(0, 0.8) if rng.random() < 0.6 else rng.uniform(0.8, 2.2)
    rgb = rgb.filter(ImageFilter.GaussianBlur(blur))

    pts = {k: apply(h, (x * s, y * s)) for k, (x, y) in info["points"].items()}
    ring = [apply(h, (x * s, y * s)) for x, y in info["outline"]]
    xs, ys = [q[0] for q in ring], [q[1] for q in ring]
    face_box = [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]
    labels = [[v, t, *apply(h, (x * s, y * s))] for v, t, x, y in info["labels"]]
    ticks = [[round(v, 6), bool(major), *[round(c, 1) for c in apply(h, (a[0] * s, a[1] * s))], *[round(c, 1) for c in apply(h, (b[0] * s, b[1] * s))]]
             for v, major, a, b in info["ticks"]]
    # Four points of the face circle (12, 3, 6 and 9 o'clock of the face, in the
    # frame) - with them a tilted round dial can be straightened (rim head).
    rim = [ring[54], ring[0], ring[18], ring[36]] if info["round"] and len(ring) == 72 else None
    row = {
        "id": f"s_{seed}_{index:05d}", "rgb": rgb, "quality": rng.randint(45, 95),
        "rim": None if rim is None else [[round(v, 1) for v in q] for q in rim],
        "face_box": [round(v, 1) for v in face_box],
        "points": {k: [round(v, 1) for v in q] for k, q in pts.items()},
        "value": info["value"], "low": info["low"], "high": info["high"],
        "labels": [[v, t, round(x, 1), round(y, 1)] for v, t, x, y in labels],
        # every tick: value, major or not, outer end x y, inner end x y (frame pixels)
        "ticks": ticks,
        "style": info["style"],
        # the tips of set-point / drag pointers (--real-markers), frame pixels; not the labelled needle
        "marker_tips": [[round(c, 1) for c in apply(h, (x * s, y * s))] for x, y in info.get("marker_tips", [])],
        "unit": info.get("unit", ""),  # the unit text printed near the pivot ("" = none)
    }
    second = info.get("second_scale")
    if second:  # v1.6 (--two-scale-share): the second scale's numbers and ticks, frame pixels; not the main scale
        row["second_scale"] = {
            "unit": second["unit"], "factor": second["factor"], "offset": second["offset"], "colour": second["colour"],
            "labels": [[v, t, *[round(c, 1) for c in apply(h, (x * s, y * s))]] for v, t, x, y in second["labels"]],
            "ticks": [[round(v, 6), bool(major), *[round(c, 1) for c in apply(h, (a[0] * s, a[1] * s))],
                       *[round(c, 1) for c in apply(h, (b[0] * s, b[1] * s))]] for v, major, a, b in second["ticks"]]}
    return row


def work(args):
    index, seed, out, panel_share, second_share, real_markers, *rest = args
    two_scale_share = rest[0] if rest else 0.0
    row = make(index, seed, panel_share, second_share, real_markers, two_scale_share)
    rgb, quality = row.pop("rgb"), row.pop("quality")
    row["image"] = f"images/{row['id']}.jpg"
    rgb.save(Path(out) / row["image"], quality=quality)
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synth")
    ap.add_argument("--count", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--panel-share", type=float, default=0.0, help="share of panel meters")
    ap.add_argument("--second-needle-share", type=float, default=0.0,
                    help="share of dials with a second pointer (with --real-markers: 1 - (1 - S)^2, see draw_dial)")
    ap.add_argument("--real-markers", action="store_true",
                    help="needle and pointer colours as on real gauges: dark main needle, red/orange set-point or drag pointers, "
                         "one or two, a drag pointer often just past the needle")
    ap.add_argument("--two-scale-share", type=float, default=0.0,
                    help="v1.6: share of round dials with a labelled second scale inside the first (psi under bar, °F under °C); "
                         "its numbers and ticks are saved apart (second_scale), the main scale stays the labelled one")
    ap.add_argument("--append", action="store_true")
    ap.add_argument("--fonts", help="folder of .ttf/.otf fonts (or a comma-separated list); default: the system's")
    args = ap.parse_args()
    fonts = find_fonts(args.fonts)
    print(f"{len(fonts)} fonts" if fonts else "no font files found: Pillow's built-in font", flush=True)
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    jobs = [(i, args.seed, str(out), args.panel_share, args.second_needle_share, args.real_markers, args.two_scale_share)
            for i in range(args.count)]
    rows = []
    with Pool(args.workers, initializer=set_fonts, initargs=(fonts,)) as pool:
        for n, row in enumerate(pool.imap(work, jobs, chunksize=8), 1):
            rows.append(row)
            if n % 100 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)} dials drawn", flush=True)
    # 80% train, 10% valid, 10% test, in order (each dial is drawn independently).
    k1, k2 = int(0.8 * len(rows)), int(0.9 * len(rows))
    for name, part in (("train", rows[:k1]), ("valid", rows[k1:k2]), ("test", rows[k2:])):
        with (out / f"{name}.jsonl").open("a" if args.append else "w") as f:
            for row in part:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
