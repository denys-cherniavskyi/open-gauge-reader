"""Backlog N9: teacher labels for the number reader on real photos.

The teacher is the built-in text recognition, but only where its numbers
form a believable printed scale: their angle around the pivot grows evenly
with the value (one straight line within 6 degrees), at least 3 different
values, a round step (1, 2, 2.5, 5 x 10^n). A misread number does not fit such
a row, so unlike the pseudo-labelled points, a wrong label needs two errors
that happen to agree. Every number of the row becomes a window (side 0.2 of
the dial face, as in train_reader.py) labelled with the text as read.

Rows come from finished reader runs with raw data kept:
  open   runs/2026-11-24_open-read     Commons and Openverse photos (open licences)
  rpm    runs/2026-11-23_rpm-train-read RPM-10K training photos (licence "TBD":
                                        research only, no published weights)
Never MeasureBench: it is the benchmark.

Writes data/reader-real/{train,valid}.jsonl (valid: one photo in ten).

usage: build_reader_windows.py [--runs open=runs/... rpm=runs/...]
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import re
from pathlib import Path

from geometry import angle
from scale_grammar import is_round_step

ROOT = Path(__file__).resolve().parent.parent
RPM_IMAGES = ROOT / "data" / "RPM-10K" / "RPM-10K" / "images"
NUM = re.compile(r"^-?\d+(?:\.\d+)?$")
TOL = 6.0


def candidates(texts, center, radius):
    out = []
    for t in texts:
        for tok in t["text"].replace("−", "-").replace("–", "-").replace(",", ".").split():
            if not NUM.match(tok) or len(tok.lstrip("-")) > 5:
                continue
            x, y, w, h = t["box"]
            cx, cy = x + w / 2, y + h / 2
            d = math.dist((cx, cy), center) / max(radius, 1.0)
            if 0.25 <= d <= 2.5:
                out.append({"x": cx, "y": cy, "angle": angle((cx, cy), center), "value": float(tok), "text": tok})
    return out


def scale_row(cands):
    """The longest row of candidates on one straight angle -> value line, or []."""
    best = []
    for direction in (-1.0, 1.0):
        for i, j in itertools.permutations(range(len(cands)), 2):
            ci, cj = cands[i], cands[j]
            pos = lambda c: (direction * (c["angle"] - ci["angle"])) % 360.0  # noqa: E731
            pj = pos(cj)
            if pj < 3 or pj > 345 or cj["value"] <= ci["value"]:
                continue
            a = (cj["value"] - ci["value"]) / pj
            row = []
            for c in cands:
                p = pos(c)
                if p > 345:
                    p -= 360.0
                if abs((c["value"] - ci["value"]) / a - p) <= TOL:
                    row.append(c)
            vals = [c["value"] for c in row]
            if len(set(vals)) >= 3 and is_round_step(vals) and len(row) > len(best):
                best = row
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["open=runs/2026-11-24_open-read", "rpm=runs/2026-11-23_rpm-train-read"])
    ap.add_argument("--out", default="data/reader-real")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows_out = {"train": [], "valid": []}
    # open photos that look like a MeasureBench photo (our test) never teach
    near_path = ROOT / "data" / "labeling" / "near_measurebench.json"
    near = {h["id"] for h in json.loads(near_path.read_text())} if near_path.exists() else set()
    stats = {}
    for spec in args.runs:
        source, run = spec.split("=", 1)
        n_photos = n_rows = 0
        for l in (Path(run) / "answers.jsonl").read_text().splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            if not r.get("raw") or r["id"] in near:
                continue
            n_photos += 1
            p4 = r["raw"]["p4"]
            center = tuple(p4[2])
            row = scale_row(candidates(r["raw"]["ocr"], center, r["raw"]["radius"]))
            if not row:
                continue
            n_rows += 1
            x0, y0, x1, _ = r["steps"]["dial_box"]
            k = (x1 - x0) / 512.0
            frame = r.get("frame") or str(RPM_IMAGES / r["id"])
            part = "valid" if int(hashlib.md5(r["id"].encode()).hexdigest(), 16) % 10 == 0 else "train"
            for c in row:
                rows_out[part].append({"frame": frame, "x": round(x0 + c["x"] * k, 1), "y": round(y0 + c["y"] * k, 1),
                                       "face_w": r["steps"]["face_box"][2], "text": c["text"], "source": source, "photo": r["id"]})
        stats[source] = {"photos": n_photos, "photos_with_a_scale_row": n_rows}
    for part, rows in rows_out.items():
        (out / f"{part}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    stats["windows"] = {p: len(v) for p, v in rows_out.items()}
    stats["windows_by_source"] = {s: sum(1 for p in rows_out.values() for x in p if x["source"] == s) for s in stats if s != "windows"}
    (out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
