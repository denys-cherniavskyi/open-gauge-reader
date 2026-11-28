"""Run the reader over MeasureBench dials of one kind that the main check
leaves out (compass, clock, gas_meter ...) and keep everything (raw), so a
kind-specific reading can be built offline. Saves the question and the
answer intervals too.

usage: read_kind.py --kind compass --out runs/<name> [reader options as eval_measurebench.py]
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "reader"))  # the reader's modules

import argparse
import io
import json
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image
from reader import GaugeReader

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True)
    ap.add_argument("--out", required=True)
    for k in ("dial", "points4", "points7", "numbers", "needle", "reader", "tipwin", "router"):
        ap.add_argument("--" + k)
    ap.add_argument("--limit", type=int, default=0, help="only the first N photos (0: all)")
    ap.add_argument("--reader-mode", default="both")
    ap.add_argument("--tipwin-rule", default="weighted")
    ap.add_argument("--scale-filter", default="none")
    ap.add_argument("--mult-rule", default="v1")
    ap.add_argument("--n2-guard", type=float, default=0.0)
    ap.add_argument("--tach")
    ap.add_argument("--radius-tol", type=float, default=0.0)
    ap.add_argument("--tip-peak", action="store_true", help="tip from the strongest peak of the points head's map, not its mean")
    ap.add_argument("--tipwin-rounds", type=int, default=1, help="run the tip-window head again on a window re-centred on its answer, up to N rounds")
    ap.add_argument(
        "--tip-ring", type=float, default=0.0, help="refind a tip nearer the pivot than this share of the number ring's radius (0.6), within the ring"
    )
    ap.add_argument("--vote", type=int, default=1, help="read N times with the dial box slightly changed, answer with the median read")
    args = ap.parse_args()
    chosen = {k: getattr(args, k) for k in ("dial", "points4", "points7", "numbers", "needle", "reader", "tipwin", "router") if getattr(args, k)}
    chosen.update(reader_mode=args.reader_mode, tipwin_rule=args.tipwin_rule, scale_filter=args.scale_filter, mult_rule=args.mult_rule, n2_guard=args.n2_guard)
    if args.tach:
        chosen["tach"] = args.tach
    chosen["radius_tol"] = args.radius_tol
    chosen["vote"] = args.vote
    chosen["tip_peak"] = args.tip_peak
    chosen["tip_ring"] = args.tip_ring
    chosen["tipwin_rounds"] = args.tipwin_rounds
    table = pq.read_table(ROOT / "data" / "MeasureBench" / "real_world.parquet").to_pylist()
    rows = [r for r in table if r["question_id"].rsplit("_", 1)[0] == args.kind]
    rows = rows[: args.limit] if args.limit else rows
    images = ROOT / "data" / "MeasureBench" / "images"
    reader = GaugeReader(letterbox=True, fallback=False, rotations=(), **chosen)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "answers.jsonl").open("w") as f:
        for i, r in enumerate(rows, 1):
            path = images / f"{r['question_id']}.png"
            if not path.exists():
                Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB").save(path)
            res = reader.read(path)
            kw = json.loads(r["evaluator_kwargs"])
            f.write(
                json.dumps(
                    {
                        "id": r["question_id"],
                        "question": r["question"],
                        "intervals": kw.get("intervals") or [kw["interval"]],
                        "value": res["value"],
                        "numbers_read": res["numbers_read"],
                        "steps": res["steps"],
                        "raw": res.get("raw"),
                    }
                )
                + "\n"
            )
            print(f"{i}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
