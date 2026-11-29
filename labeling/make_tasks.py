"""Build a labelling job from a folder of gauge or clock photos: <out>/site with the page, the photos and tasks.json.

With --prelabel the reader proposes the dial box, the pivot, the needle tip, both scale ends, the lowest
and highest number and the reading, and the person only approves or drags a point (one read per photo,
a few seconds each). Without it, the points start in the middle of the photo.

With --kind clock the job is clocks: the person taps the centre, the 12, 3, 6 and 9 marks and the hour,
minute and second hand tips in turn, and the dial box follows the marks (no proposals: there is no clock
reader yet).

An optional sources.jsonl next to the photos gives each one a title, author, licence and page
({"file": "a.jpg", "title": ..., "author": ..., "license": ..., "page": "https://..."}); the page shows
them under the photo.

usage: python labeling/make_tasks.py photos/ --out my-labels [--prelabel | --kind clock]
       python labeling/server.py --dir my-labels
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
EXT = {".jpg", ".jpeg", ".png", ".webp"}
CLOCK_ORDER = ["center", "twelve", "three", "six", "nine", "hour", "minute", "second"]  # the order the page asks for them
TICKS = {"twelve": 0, "three": 90, "six": 180, "nine": 270}


def on_circle(cx: float, cy: float, rad: float, deg: float) -> list[float]:
    """The point at `deg` clockwise from 12 o'clock on a circle (image y points down)."""
    return [round(cx + rad * math.sin(math.radians(deg)), 1), round(cy - rad * math.cos(math.radians(deg)), 1)]


def clock_task(w: int, h: int) -> dict:
    """A clock to label from scratch: every point is placed by a tap; the start values only keep the page whole."""
    cx, cy, rad = w / 2, h / 2, 0.4 * min(w, h)
    pre = {"center": [cx, cy], "box": [cx - rad, cy - rad, cx + rad, cy + rad], "hour": on_circle(cx, cy, 0.5 * rad, 300),
           "minute": on_circle(cx, cy, 0.75 * rad, 60), "second": on_circle(cx, cy, 0.8 * rad, 180), "time": None}
    pre |= {k: on_circle(cx, cy, 0.85 * rad, a) for k, a in TICKS.items()}
    return {"kind": "clock", "pre": pre, "place": CLOCK_ORDER, "box_from_marks": True}


def gauge_pre(p: Path, w: int, h: int, reader) -> dict:
    """Start points for a gauge: the reader's proposal with --prelabel, else a guess in the middle of the photo."""
    s = min(w, h)
    pre = {"center": [w / 2, h / 2], "tip": [w / 2, h / 2 - s / 4], "min_end": [w / 2 - s / 4, h / 2 + s / 4],
           "max_end": [w / 2 + s / 4, h / 2 + s / 4], "box": [w / 2 - s / 2.2, h / 2 - s / 2.2, w / 2 + s / 2.2, h / 2 + s / 2.2],
           "low": None, "high": None, "reading": None}
    if reader:
        r = reader.read(str(p))
        x0, y0, x1, _ = r["steps"]["dial_box"]
        k = (x1 - x0) / 512.0
        to_img = lambda q: [round(x0 + q[0] * k, 1), round(y0 + q[1] * k, 1)]  # noqa: E731  (cut-out -> photo pixels)
        p4, fb = r["raw"]["p4"], r["steps"]["face_box"]
        nums = sorted(r.get("numbers_read") or [])
        pre = {"center": to_img(p4[2]), "tip": to_img(p4[3]), "min_end": to_img(p4[1]), "max_end": to_img(p4[0]),
               "box": [round(fb[0], 1), round(fb[1], 1), round(fb[0] + fb[2], 1), round(fb[1] + fb[3], 1)],
               "low": nums[0] if nums else None, "high": nums[-1] if len(nums) > 1 else None, "reading": r.get("value")}
    return pre


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("photos")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prelabel", action="store_true", help="let the reader propose the points (needs the reader's environment)")
    ap.add_argument("--kind", choices=["gauge", "clock"], default="gauge")
    args = ap.parse_args()
    if args.prelabel and args.kind == "clock":
        ap.error("--prelabel reads gauges only; clock points are placed by hand")
    src, out = Path(args.photos), Path(args.out)
    site = out / "site"
    (site / "img").mkdir(parents=True, exist_ok=True)
    shutil.copy(HERE / "index.html", site / "index.html")
    meta = {}
    if (src / "sources.jsonl").exists():
        lines = (src / "sources.jsonl").read_text().splitlines()
        meta = {m["file"]: m for m in (json.loads(line) for line in lines if line.strip())}
    reader = None
    if args.prelabel:
        sys.path.insert(0, str(HERE.parent))
        from read import build  # noqa: E402  (read.py at the package root)
        reader = build(votes=1)
    tasks = []
    photos = sorted(p for p in src.iterdir() if p.suffix.lower() in EXT)
    for i, p in enumerate(photos, 1):
        tid = re.sub(r"[^A-Za-z0-9_-]", "_", p.stem)
        img = Image.open(p).convert("RGB")
        w, h = img.size
        img.save(site / "img" / f"{tid}.jpg", quality=90)
        m = meta.get(p.name, {})
        info = {"id": tid, "src": f"img/{tid}.jpg", "w": w, "h": h, "title": m.get("title", p.name),
                "author": m.get("author", ""), "license": m.get("license", ""), "page": m.get("page", "")}
        tasks.append(info | (clock_task(w, h) if args.kind == "clock" else {"pre": gauge_pre(p, w, h, reader)}))
        if i % 25 == 0 or i == len(photos):
            print(f"{i}/{len(photos)} photos", flush=True)
    (site / "tasks.json").write_text(json.dumps(tasks, ensure_ascii=False) + "\n")
    print(f"{len(tasks)} tasks -> {site / 'tasks.json'}; next: python {HERE.name}/server.py --dir {out}")


if __name__ == "__main__":
    main()
