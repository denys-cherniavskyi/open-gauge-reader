"""Build a labelling job from a folder of gauge photos: <out>/site with the page, the photos and tasks.json.

With --prelabel the reader proposes the dial box, the pivot, the needle tip, both scale ends, the lowest
and highest number and the reading, and the person only approves or drags a point (one read per photo,
a few seconds each). Without it, the points start in the middle of the photo.

An optional sources.jsonl next to the photos gives each one a title, author, licence and page
({"file": "a.jpg", "title": ..., "author": ..., "license": ..., "page": "https://..."}); the page shows
them under the photo.

usage: python labeling/make_tasks.py photos/ --out my-labels [--prelabel]
       python labeling/server.py --dir my-labels
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
EXT = {".jpg", ".jpeg", ".png", ".webp"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("photos")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prelabel", action="store_true", help="let the reader propose the points (needs the reader's environment)")
    args = ap.parse_args()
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
        tasks.append({"id": tid, "src": f"img/{tid}.jpg", "w": w, "h": h, "title": m.get("title", p.name),
                      "author": m.get("author", ""), "license": m.get("license", ""), "page": m.get("page", ""), "pre": pre})
        if i % 25 == 0 or i == len(photos):
            print(f"{i}/{len(photos)} photos", flush=True)
    (site / "tasks.json").write_text(json.dumps(tasks, ensure_ascii=False) + "\n")
    print(f"{len(tasks)} tasks -> {site / 'tasks.json'}; next: python {HERE.name}/server.py --dir {out}")


if __name__ == "__main__":
    main()
