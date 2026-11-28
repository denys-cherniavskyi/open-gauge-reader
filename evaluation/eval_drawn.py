"""The reader (GaugeReader, any heads and options) on the drawn gauge set
(goodcoffee/Meter_Reading test, 302 frames, data/sft/test.jsonl): share of
readings within 2% and 5% of the scale. A check that changes made for real
photos do not break what already worked on drawn gauges (before: 80.5% / 91.4%
with full_pipeline.py and scale rules v2).

usage: eval_drawn.py --out runs/<name> [head options as eval_measurebench.py]
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "reader"))  # the reader's modules

import argparse
import json
from pathlib import Path

import numpy as np
from reader import GaugeReader

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    for k in ("dial", "points4", "points7", "numbers", "needle", "reader", "router", "router_real", "tipwin"):
        ap.add_argument("--" + k.replace("_", "-"))
    ap.add_argument("--reader-mode", default="fixes", choices=("fixes", "plus", "both", "only"))
    ap.add_argument("--tipwin-rule", default="strongest", choices=("strongest", "weighted"))
    ap.add_argument("--scale-filter", default="none", choices=("none", "row"))
    ap.add_argument("--mult-rule", default="v1", choices=("v1", "v2"))
    ap.add_argument("--n2-guard", type=float, default=0.0)
    ap.add_argument("--points4-extra")
    ap.add_argument("--tta", type=int, default=0)
    ap.add_argument("--rim")
    ap.add_argument("--tach")
    ap.add_argument("--radius-tol", type=float, default=0.0)
    ap.add_argument("--tip-peak", action="store_true", help="tip from the strongest peak of the points head's map, not its mean")
    ap.add_argument("--tipwin-rounds", type=int, default=1, help="run the tip-window head again on a window re-centred on its answer, up to N rounds")
    ap.add_argument("--points4-tail", help="train_tail.py run: the 4 points from a trained encoder tail")
    ap.add_argument(
        "--tip-ring", type=float, default=0.0, help="refind a tip nearer the pivot than this share of the number ring's radius (0.6), within the ring"
    )
    ap.add_argument("--vote", type=int, default=1, help="read N times with the dial box slightly changed, answer with the median read")
    args = ap.parse_args()
    chosen = {k: getattr(args, k) for k in ("dial", "points4", "points7", "numbers", "needle", "reader", "router", "router_real", "tipwin") if getattr(args, k)}
    if args.reader:
        chosen["reader_mode"] = args.reader_mode
    if args.tipwin:
        chosen["tipwin_rule"] = args.tipwin_rule
    chosen["scale_filter"] = args.scale_filter
    chosen["mult_rule"] = args.mult_rule
    chosen["n2_guard"] = args.n2_guard
    if args.points4_extra:
        chosen["points4_extra"] = args.points4_extra
    chosen["tta"] = args.tta
    if args.rim:
        chosen["rim"] = args.rim
    if args.tach:
        chosen["tach"] = args.tach
    chosen["radius_tol"] = args.radius_tol
    chosen["vote"] = args.vote
    chosen["tip_peak"] = args.tip_peak
    chosen["tip_ring"] = args.tip_ring
    if args.points4_tail:
        chosen["points4_tail"] = args.points4_tail
    chosen["tipwin_rounds"] = args.tipwin_rounds
    rows = [json.loads(l) for l in (ROOT / "data" / "sft" / "test.jsonl").read_text().splitlines() if l.strip()]
    rows = rows[: args.limit] if args.limit else rows
    reader = GaugeReader(letterbox=True, fallback=False, rotations=(), **chosen)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "settings.json").write_text(json.dumps(chosen, indent=2, default=str) + "\n")
    errs = []
    with (out / "answers.jsonl").open("w") as f:
        for i, d in enumerate(rows, 1):
            r = reader.read(ROOT / "data" / "Meter_Reading" / "data" / f"{d['id']}.png")
            e = None if r["value"] is None else abs(r["value"] - d["value"]) / (d["high"] - d["low"])
            errs.append(e)
            f.write(
                json.dumps(
                    {
                        "id": d["id"],
                        "truth": d["value"],
                        "low": d["low"],
                        "high": d["high"],
                        "value": r["value"],
                        "error": e,
                        "decision": r["decision"],
                        "signals": r.get("signals"),
                        "steps": r["steps"],
                        "raw": r.get("raw"),
                    }
                )
                + "\n"
            )
            if i % 50 == 0 or i == len(rows):
                print(f"{i}/{len(rows)}  within 2%: {np.mean([x is not None and x <= 0.02 for x in errs]):.1%}", flush=True)
    summary = {
        "frames": len(errs),
        "answered": round(float(np.mean([e is not None for e in errs])), 3),
        **{f"within_{t}pct": round(float(np.mean([e is not None and e <= t / 100 for e in errs])), 3) for t in (2, 5)},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
