"""Procedural analog clocks with exact labels, for a clock-reading head.

Why: 118 of the 711 MeasureBench dials are clocks and watches (time to the
minute, 51 of them to the second); the gauge pipeline cannot read them, and
the big models' dial score (Gemini 2.5 Pro 31.5%) includes them.

Each picture: a clock face (round mostly, sometimes square or rounded), hour
marks as Arabic or Roman numerals (all twelve, only 12-3-6-9, or none), bars,
dots, minute ticks; hour, minute and (60%) second hands of different shapes
and colours, a centre cap, brand text, sometimes a date window; then the same
scene as synth_dials.py: background, tilt and turn, size and place, light,
blur, noise, JPEG.

Labels: points center, hour (tip of the hour hand), minute, second (tip of
the second hand; the centre when there is none), twelve (the 12 o'clock mark
on the face edge, so a turned clock can still be read), three (the 3 o'clock
mark: with twelve, a tilted face can be straightened before angles); the face box; the
time h:m:s and whether a second hand is drawn.

Profile v2 (v1.4, after the literature review, notes/release/plan-v1.4.md): stronger perspective (half the clocks
with corners moved by up to 25% of the size, as SynClock does [1]: perspective gave +31.5 points there), hand
shadows, thin stray lines and glass glare; the hands' roles not tied to their look (a quarter
with the hour hand 0.8-1.0 of the minute hand's length, a third with the hour hand no thicker), "spade" hands, an alarm
hand as a decoy, a wall clock case with a pendulum below the dial; the 6 and 9 marks labelled too. Profile v1 draws
exactly what it drew before.

usage: synth_clocks.py --out data/clocks --count 4000 [--seed 0] [--workers 6] [--profile v1|v2]

[1] C. Yang, W. Xie, A. Zisserman. It's About Time: Analog Clock Reading in the Wild. CVPR 2022. arXiv:2111.09162.
    SynClock, their generator: https://github.com/charigyang/itsabouttime (MIT). Only its ideas are used here (the
    kinds of randomisation listed above); no code is copied, and the drawing is this file's own.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont
from synth_dials import FONTS, FRAME, apply, background, colour, homography, put_turned

D = 1400
ROMAN = ["XII", "I", "II", "III", "IIII", "V", "VI", "VII", "VIII", "IX", "X", "XI"]
BRANDS = ["QUARTZ", "SWISS MADE", "AUTOMATIC", "WATER RESIST", "SEIKO-like", "CITIZEN-like", "TIMEX-like", "Since 1890",
          "Bahnhof", "STATION", "London", "Paris", "WALL CLOCK", ""]


def point(c, r, deg):
    """deg: clockwise from 12 o'clock."""
    a = math.radians(deg - 90)
    return (c[0] + r * math.cos(a), c[1] + r * math.sin(a))


def hand(draw, c, deg, length, width, tail, style, fill):
    tip = point(c, length, deg)
    back = point(c, -tail, deg)
    side = lambda p, w: [point(p, w, deg - 90), point(p, w, deg + 90)]  # noqa: E731
    if style == "line":
        draw.line([back, tip], fill=fill, width=max(2, int(width)))
    elif style == "taper":
        b0, b1 = side(back, width * 0.8)
        draw.polygon([b0, b1, tip], fill=fill)
    elif style == "leaf":
        mid = point(c, length * 0.55, deg)
        m0, m1 = side(mid, width * 1.4)
        draw.polygon([back, m0, tip, m1], fill=fill)
    elif style == "spade":  # a bar with a widening near the end, as ornate clock hands
        near = point(c, length * 0.72, deg)
        b0, b1 = side(back, width / 2)
        n0, n1 = side(near, width / 2)
        draw.polygon([b0, n0, n1, b1], fill=fill)
        q = width * 1.5
        bulb = point(c, length * 0.8, deg)
        draw.ellipse((bulb[0] - q, bulb[1] - q, bulb[0] + q, bulb[1] + q), fill=fill)
        draw.line([bulb, tip], fill=fill, width=max(2, int(width * 0.6)))
    else:  # "bar" with a pointed end
        near = point(c, length * 0.9, deg)
        b0, b1 = side(back, width / 2)
        n0, n1 = side(near, width / 2)
        draw.polygon([b0, n0, tip, n1, b1], fill=fill)
    return tip


def draw_clock(rng: random.Random, profile: str = "v1"):
    img = Image.new("RGBA", (D, D), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    c = (D / 2, D / 2)
    shape = "round" if rng.random() < 0.82 else ("square" if rng.random() < 0.5 else "rounded")
    r = D * 0.44
    case = profile == "v2" and rng.random() < 0.12
    if case:  # a wall clock: a wooden case, the dial in its upper part, a pendulum below (a decoy for the hands)
        r, c = D * 0.27, (D / 2, D * 0.33)
        wood = colour(rng, rng.choice([(110, 65, 35), (70, 40, 20), (150, 100, 60)]), 15)
        d.rectangle((c[0] - r * 1.4, c[1] - r * 1.4, c[0] + r * 1.4, D * 0.99), fill=wood + (255,))
        bob_y = D * rng.uniform(0.78, 0.9)
        swing = rng.uniform(-0.25, 0.25) * r
        brass = colour(rng, (190, 160, 80), 20) + (255,)
        d.line([(c[0], c[1] + r), (c[0] + swing, bob_y)], fill=brass, width=max(3, int(r * 0.03)))
        q = r * rng.uniform(0.15, 0.25)
        d.ellipse((c[0] + swing - q, bob_y - q, c[0] + swing + q, bob_y + q), fill=brass)
    dark = rng.random() < 0.25
    face = colour(rng, rng.choice([(20, 25, 35), (10, 40, 90), (40, 40, 40)]) if dark else
                  rng.choice([(245, 245, 240), (240, 230, 205), (225, 225, 225), (250, 250, 250), (200, 210, 220)]), 12)
    ink = colour(rng, (235, 235, 230) if dark else rng.choice([(20, 20, 20), (40, 40, 60), (60, 30, 20)]), 10)
    bezel = colour(rng, rng.choice([(30, 30, 30), (180, 180, 185), (190, 160, 90), (120, 70, 40), (230, 230, 230)]), 15)
    bw = r * rng.uniform(0.03, 0.12)
    box = (c[0] - r - bw, c[1] - r - bw, c[0] + r + bw, c[1] + r + bw)
    inner = (c[0] - r, c[1] - r, c[0] + r, c[1] + r)
    if shape == "round":
        d.ellipse(box, fill=bezel + (255,))
        d.ellipse(inner, fill=face + (255,))
    else:
        rad = 0 if shape == "square" else r * 0.25
        d.rounded_rectangle(box, rad + bw, fill=bezel + (255,))
        d.rounded_rectangle(inner, rad, fill=face + (255,))
    rim = r * rng.uniform(0.9, 0.97)
    # Minute ticks and hour marks.
    if rng.random() < 0.7:
        for m in range(60):
            if m % 5:
                a, b = point(c, rim, m * 6), point(c, rim * rng.uniform(0.95, 0.97), m * 6)
                d.line([a, b], fill=ink + (255,), width=max(2, int(r * 0.006)))
    marks = rng.choice(["arabic", "arabic", "roman", "bars", "bars", "dots", "four", "none"])
    font = ImageFont.truetype(rng.choice(FONTS), int(r * rng.uniform(0.11, 0.19)))
    ring = rim * rng.uniform(0.75, 0.84)
    upright = rng.random() < 0.8
    for h in range(12):
        deg = h * 30
        if marks in ("bars", "four") or (marks in ("arabic", "roman") and rng.random() < 0.0):
            if marks == "four" and h % 3:
                a, b = point(c, rim, deg), point(c, rim * 0.9, deg)
                d.line([a, b], fill=ink + (255,), width=max(3, int(r * 0.02)))
                continue
            if marks == "bars":
                a, b = point(c, rim, deg), point(c, rim * rng.uniform(0.82, 0.9), deg)
                d.line([a, b], fill=ink + (255,), width=max(3, int(r * (0.045 if h % 3 == 0 else 0.025))))
                continue
        if marks == "dots":
            p = point(c, rim * 0.92, deg)
            q = r * (0.035 if h % 3 == 0 else 0.022)
            d.ellipse((p[0] - q, p[1] - q, p[0] + q, p[1] + q), fill=ink + (255,))
            continue
        if marks == "none":
            continue
        text = (str(12 if h == 0 else h) if marks in ("arabic", "four") else ROMAN[h])
        if marks == "four" and h % 3:
            continue
        p = point(c, ring, deg)
        put_turned(img, text, font, p, 0 if upright else deg - 90 if False else deg, ink)
    if rng.random() < 0.6:
        btxt = rng.choice(BRANDS)
        if btxt:
            f2 = ImageFont.truetype(rng.choice(FONTS), int(r * rng.uniform(0.05, 0.08)))
            put_turned(img, btxt, f2, (c[0], c[1] - r * rng.uniform(0.3, 0.45)), 0, ink)
    if rng.random() < 0.15:  # date window at 3 o'clock
        p = point(c, r * 0.6, 90)
        w, h_ = r * 0.12, r * 0.08
        d.rectangle((p[0] - w / 2, p[1] - h_ / 2, p[0] + w / 2, p[1] + h_ / 2), fill=(250, 250, 250, 255), outline=ink + (255,))
        f3 = ImageFont.truetype(rng.choice(FONTS), int(h_ * 0.8))
        put_turned(img, str(rng.randint(1, 31)), f3, p, 0, (20, 20, 20))
    # The time and the hands.
    hh, mm, ss = rng.randint(0, 11), rng.randint(0, 59), rng.randint(0, 59)
    has_second = rng.random() < 0.6
    sec_f = ss if has_second else rng.uniform(0, 60)
    m_deg = (mm + sec_f / 60) * 6
    h_deg = (hh + (mm + sec_f / 60) / 60) * 30
    extras = {}
    if profile == "v1":
        style = rng.choice(["line", "taper", "leaf", "bar"])
        hcol = colour(rng, (235, 235, 230) if dark else rng.choice([(15, 15, 15), (30, 30, 70), (150, 120, 50)]), 8) + (255,)
        h_tip = hand(d, c, h_deg, rim * rng.uniform(0.45, 0.62), r * rng.uniform(0.035, 0.06), r * rng.uniform(0.0, 0.15), style, hcol)
        m_tip = hand(d, c, m_deg, rim * rng.uniform(0.78, 0.95), r * rng.uniform(0.025, 0.045), r * rng.uniform(0.0, 0.18), style, hcol)
        s_tip = c
        if has_second:
            scol = colour(rng, rng.choice([(200, 30, 30), (200, 30, 30), (20, 20, 20), (230, 120, 20)]), 15) + (255,)
            s_deg = ss * 6
            s_tip = hand(d, c, s_deg, rim * rng.uniform(0.82, 0.97), r * rng.uniform(0.008, 0.014), r * rng.uniform(0.1, 0.25), "line", scol)
    else:
        style = rng.choice(["line", "taper", "leaf", "bar", "spade", "spade"])
        hcol = colour(rng, (235, 235, 230) if dark else rng.choice([(15, 15, 15), (30, 30, 70), (150, 120, 50)]), 8) + (255,)
        similar = rng.random() < 0.25  # the hour hand nearly as long as the minute hand (never longer)
        thin_hour = rng.random() < 0.3  # the hour hand no thicker than the minute hand
        m_len, m_w = rim * rng.uniform(0.78, 0.95), r * rng.uniform(0.025, 0.045)
        h_len = m_len * rng.uniform(0.8, 1.0) if similar else rim * rng.uniform(0.45, 0.62)
        h_w = m_w * rng.uniform(0.6, 1.0) if thin_hour else r * rng.uniform(0.035, 0.06)
        h_tail, m_tail = r * rng.uniform(0.0, 0.15), r * rng.uniform(0.0, 0.18)
        s_deg, s_len, s_w, s_tail = ss * 6, rim * rng.uniform(0.82, 0.97), r * rng.uniform(0.008, 0.014), r * rng.uniform(0.1, 0.25)
        scol = colour(rng, rng.choice([(200, 30, 30), (200, 30, 30), (20, 20, 20), (230, 120, 20)]), 15) + (255,)
        alarm = rng.random() < 0.2
        if alarm:  # an alarm hand: short, thin, its own colour, anywhere; drawn under the others, not labelled
            acol = colour(rng, rng.choice([(200, 160, 40), (40, 120, 200), (200, 30, 30)]), 15) + (255,)
            hand(d, c, rng.uniform(0, 360), rim * rng.uniform(0.3, 0.5), r * rng.uniform(0.01, 0.02), 0, "taper", acol)
        shadow = rng.random() < 0.4
        if shadow:  # the hands' shadow on the face, offset and soft
            sh = Image.new("RGBA", (D, D), (0, 0, 0, 0))
            sd = ImageDraw.Draw(sh)
            off = (r * rng.uniform(0.01, 0.03), r * rng.uniform(0.01, 0.03))
            oc = (c[0] + off[0], c[1] + off[1])
            hand(sd, oc, h_deg, h_len, h_w, h_tail, style, (0, 0, 0, 110))
            hand(sd, oc, m_deg, m_len, m_w, m_tail, style, (0, 0, 0, 110))
            if has_second:
                hand(sd, oc, s_deg, s_len, s_w, s_tail, "line", (0, 0, 0, 110))
            img.alpha_composite(sh.filter(ImageFilter.GaussianBlur(r * 0.01)))
            d = ImageDraw.Draw(img)
        h_tip = hand(d, c, h_deg, h_len, h_w, h_tail, style, hcol)
        m_tip = hand(d, c, m_deg, m_len, m_w, m_tail, style, hcol)
        s_tip = hand(d, c, s_deg, s_len, s_w, s_tail, "line", scol) if has_second else c
        lines = rng.randint(0, 3) if rng.random() < 0.5 else 0
        for _ in range(lines):  # thin stray lines across the face (SynClock's artefacts)
            a0, a1 = rng.uniform(0, 360), rng.uniform(0, 360)
            p0, p1 = point(c, rim * rng.uniform(0.2, 1.0), a0), point(c, rim * rng.uniform(0.2, 1.0), a1)
            d.line([p0, p1], fill=colour(rng, (60, 60, 60), 60) + (255,), width=max(1, int(r * rng.uniform(0.002, 0.008))))
        glare = rng.random() < 0.3
        extras = {"similar_hands": similar, "thin_hour": thin_hour, "alarm": alarm, "shadow": shadow, "lines": lines,
                  "glare": glare, "case": case}
    cap = r * rng.uniform(0.025, 0.06)
    d.ellipse((c[0] - cap, c[1] - cap, c[0] + cap, c[1] + cap), fill=hcol)
    if extras.get("glare"):  # a soft white glare on the glass
        gl = Image.new("RGBA", (D, D), (0, 0, 0, 0))
        gd = ImageDraw.Draw(gl)
        gc = point(c, r * rng.uniform(0.2, 0.6), rng.uniform(0, 360))
        gr = r * rng.uniform(0.2, 0.5)
        gd.ellipse((gc[0] - gr, gc[1] - gr * 0.6, gc[0] + gr, gc[1] + gr * 0.6), fill=(255, 255, 255, rng.randint(50, 110)))
        img.alpha_composite(gl.filter(ImageFilter.GaussianBlur(gr * 0.3)))
    twelve = point(c, rim, 0)
    outline = [point(c, r + bw, a) for a in range(0, 360, 10)] if shape == "round" else \
        [(box[0], box[1]), (box[2], box[1]), (box[2], box[3]), (box[0], box[3])]
    pts = {"center": c, "hour": h_tip, "minute": m_tip, "second": s_tip, "twelve": twelve, "three": point(c, rim, 90)}
    if profile == "v2":
        pts.update(six=point(c, rim, 180), nine=point(c, rim, 270))
    return img, {"points": pts, "outline": outline, "time": [hh, mm, ss], "second_hand": has_second,
                 "style": {"shape": shape, "marks": marks, "hands": style, "dark": dark, "profile": profile, **extras}}


def make(index: int, seed: int, profile: str = "v1") -> dict:
    rng = random.Random(seed * 1_000_003 + index + 777)
    clock, info = draw_clock(rng, profile)
    size = int(FRAME * rng.uniform(0.3, 0.92))
    clock = clock.resize((size, size), Image.LANCZOS)
    s = size / D
    half = size / 2
    turn = math.radians(rng.uniform(-25, 25) if rng.random() < 0.6 else rng.uniform(-5, 5))
    if profile == "v1":
        jitter = rng.uniform(0.0, 0.14) * size
    else:  # half mild, half strong (corners moved by up to a quarter of the size)
        jitter = (rng.uniform(0.0, 0.14) if rng.random() < 0.5 else rng.uniform(0.14, 0.25)) * size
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
    warped = clock.transform((FRAME, FRAME), Image.PERSPECTIVE, tuple(inv.flatten()[:8]), Image.BICUBIC)
    frame = background(rng)
    frame.alpha_composite(warped)
    rgb = frame.convert("RGB")
    rgb = ImageEnhance.Brightness(rgb).enhance(rng.uniform(0.6, 1.3))
    rgb = ImageEnhance.Contrast(rgb).enhance(rng.uniform(0.6, 1.3))
    rgb = ImageEnhance.Color(rgb).enhance(rng.uniform(0.4, 1.3))
    arr = np.array(rgb, float)
    arr += np.random.default_rng(index + seed + 5).normal(0, rng.uniform(0, 8), arr.shape)
    rgb = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    blur = rng.uniform(0, 0.8) if rng.random() < 0.6 else rng.uniform(0.8, 2.2)
    rgb = rgb.filter(ImageFilter.GaussianBlur(blur))
    pts = {k: apply(h, (x * s, y * s)) for k, (x, y) in info["points"].items()}
    ring = [apply(h, (x * s, y * s)) for x, y in info["outline"]]
    xs, ys = [q[0] for q in ring], [q[1] for q in ring]
    return {"id": f"k_{seed}_{index:05d}", "rgb": rgb, "quality": rng.randint(45, 95),
            "face_box": [round(min(xs), 1), round(min(ys), 1), round(max(xs) - min(xs), 1), round(max(ys) - min(ys), 1)],
            "points": {k: [round(v, 1) for v in q] for k, q in pts.items()},
            "time": info["time"], "second_hand": info["second_hand"], "style": info["style"]}


def work(args):
    index, seed, out, profile = args
    row = make(index, seed, profile)
    rgb, quality = row.pop("rgb"), row.pop("quality")
    row["image"] = f"images/{row['id']}.jpg"
    rgb.save(Path(out) / row["image"], quality=quality)
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/clocks")
    ap.add_argument("--count", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--profile", default="v1", choices=("v1", "v2"))
    args = ap.parse_args()
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    jobs = [(i, args.seed, str(out), args.profile) for i in range(args.count)]
    rows = []
    with Pool(args.workers) as pool:
        for n, row in enumerate(pool.imap(work, jobs, chunksize=8), 1):
            rows.append(row)
            if n % 200 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)} clocks drawn", flush=True)
    k1, k2 = int(0.8 * len(rows)), int(0.9 * len(rows))
    for name, part in (("train", rows[:k1]), ("valid", rows[k1:k2]), ("test", rows[k2:])):
        with (out / f"{name}.jsonl").open("w") as f:
            for row in part:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
