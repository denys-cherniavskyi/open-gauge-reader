"""Read RPM-10K photos with the reader, for two uses.

  --split test     2 000 test photos: a second check on real photos, in our own
                   measure (error as a share of the scale range; RPM-10K gives
                   the reading and the range), comparable with DialBench's
                   "within 1% of the range" (their table 4).
  --split train    the 3 000 training photos picked in data/RPM-10K/
                   train_subset.json: material for pseudo-labels. A photo whose
                   reading matches the label within 2% of the range almost
                   surely has its points right, so its points become training
                   labels (pseudo_labels.py).

RPM-10K's license is "TBD": used here to measure and to try pseudo-labels, not
for published weights.

usage: rpm_read.py --split test|train --out runs/<name> [--dial ...] [--points4 ...] [--points7 ...]
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "reader"))  # the reader's modules

import argparse
import re
import json
import time
from pathlib import Path

import numpy as np
from reader import GaugeReader

ROOT = Path(__file__).resolve().parent.parent
RPM = ROOT / "data" / "RPM-10K" / "RPM-10K"


def number(text):
    try:
        return float(str(text).replace(",", "."))
    except ValueError:
        return None


_SPAN = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*[-~]\s*(-?\d+(?:\.\d+)?)\s*$")


def span_of(rng):
    """Test labels give the range as a number (the span); training labels as a
    string "low-high", e.g. "0-3"."""
    v = number(rng)
    if v is not None:
        return v
    m = _SPAN.match(str(rng))
    return float(m.group(2)) - float(m.group(1)) if m else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("test", "train"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dial")
    ap.add_argument("--points4")
    ap.add_argument("--points7")
    ap.add_argument("--numbers")
    ap.add_argument("--needle")
    ap.add_argument("--reader")
    ap.add_argument("--reader-mode", default="fixes", choices=("fixes", "plus", "both", "only"))
    ap.add_argument("--tipwin", help="tip-window head")
    ap.add_argument("--router", help="the router's folder (router.json)")
    ap.add_argument("--tipwin-rule", default="strongest", choices=("strongest", "weighted"), help="which window mark moves the tip")
    ap.add_argument("--scale-filter", default="none", choices=("none", "row"), help="keep only numbers on one scale row")
    ap.add_argument("--mult-rule", default="v1", choices=("v1", "v2"), help="v2: wider x1000 spellings (mult_rule.py)")
    ap.add_argument("--n2-guard", type=float, default=0.0, help="keep the head tip when the needle line disagrees by more (deg)")
    ap.add_argument("--points4-extra", help="second 4-point head, averaged")
    ap.add_argument("--tta", type=int, default=0, help="extra moved cut-outs for the points, averaged")
    ap.add_argument("--rim", help="rim head (train_rim.py): straighten tilted dials")
    ap.add_argument("--tach", help="tachometer head (kind_head.py tachometer.json)")
    ap.add_argument("--radius-tol", type=float, default=0.0)
    ap.add_argument("--tip-peak", action="store_true", help="tip from the strongest peak of the points head's map, not its mean")
    ap.add_argument("--tipwin-rounds", type=int, default=1, help="run the tip-window head again on a window re-centred on its answer, up to N rounds")
    ap.add_argument("--points4-tail", help="train_tail.py run: the 4 points from a trained encoder tail")
    ap.add_argument(
        "--tip-ring", type=float, default=0.0, help="refind a tip nearer the pivot than this share of the number ring's radius (0.6), within the ring"
    )
    ap.add_argument("--vote", type=int, default=1, help="read N times with the dial box slightly changed, answer with the median read")
    args = ap.parse_args()
    labels = json.loads((RPM / "labels" / f"{args.split}.json").read_text())
    if args.split == "train":
        keep = set(json.loads((ROOT / "data" / "RPM-10K" / "train_subset.json").read_text()))
        labels = [d for d in labels if d["image"] in keep]
    labels = [d for d in labels if (RPM / "images" / d["image"]).exists() and span_of(d.get("range")) and number(d.get("reading")) is not None]
    if args.limit:
        labels = labels[: args.limit]
    if not labels:
        raise SystemExit("no photos to read: check the labels and the images folder")
    chosen = {
        k: getattr(args, k)
        for k in (
            "dial",
            "points4",
            "points7",
            "numbers",
            "needle",
            "reader",
            "router",
            "reader_mode",
            "tipwin",
            "tipwin_rule",
            "scale_filter",
            "mult_rule",
            "n2_guard",
            "points4_extra",
            "tta",
            "rim",
            "tach",
            "radius_tol",
            "vote",
            "tip_peak",
            "tip_ring",
            "tipwin_rounds",
            "points4_tail",
        )
        if getattr(args, k)
    }
    # No fallback (0 right answers on real photos), no rotation check (speed).
    reader = GaugeReader(letterbox=True, fallback=False, rotations=(), **chosen)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "settings.json").write_text(json.dumps({"split": args.split, "scale_rules": reader.scale_rules, **chosen}, indent=2) + "\n")
    rows, t0 = [], time.time()
    with (out / "answers.jsonl").open("w") as f:
        for i, d in enumerate(labels, 1):
            r = reader.read(RPM / "images" / d["image"])
            truth, span = number(d["reading"]), span_of(d["range"])
            err = None if r["value"] is None else abs(r["value"] - truth) / span
            row = {
                "id": d["image"],
                "reading": truth,
                "range": span,
                "value": r["value"],
                "error": err,
                "meter_type": d.get("meter_type"),
                "conditions": d.get("environment_conditions"),
                "numbers_read": r["numbers_read"],
                "confidence": r["confidence"],
                "signals": r["signals"],
                "steps": r["steps"],
                "raw": r["raw"],
            }
            rows.append(row)
            f.write(json.dumps(row) + "\n")
            if i % 50 == 0 or i == len(labels):
                errs = [x["error"] for x in rows]
                share = lambda t: np.mean([e is not None and e <= t for e in errs])  # noqa: E731
                print(
                    f"{i}/{len(labels)}  within 1%: {share(0.01):.1%}  2%: {share(0.02):.1%}  5%: {share(0.05):.1%}  "
                    f"answered {np.mean([e is not None for e in errs]):.0%}  {(time.time() - t0) / i:.2f} s/photo",
                    flush=True,
                )
    errs = [x["error"] for x in rows]
    summary = {"split": args.split, "photos": len(rows), "answered": round(float(np.mean([e is not None for e in errs])), 3)}
    for t in (0.01, 0.02, 0.05, 0.10):
        summary[f"within_{int(t * 100)}pct"] = round(float(np.mean([e is not None and e <= t for e in errs])), 3)
    vals = [e for e in errs if e is not None]
    summary["median_error_answered"] = round(float(np.median(vals)), 4) if vals else None
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
