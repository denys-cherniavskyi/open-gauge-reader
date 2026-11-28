"""Read a set of photos with the reader and keep everything (raw), for photos
without readings: the open photos collected for hand labelling
(data/labeling/found.jsonl + images/). The rows feed teacher labels for the
number reader (build_reader_windows.py) and later checks.

usage: read_folder.py --out runs/<name> [--dir data/labeling] [--ids-prefix co]
       [--dial <file> --points4 <file> --points7 <file> --numbers <file> ...]
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "reader"))  # the reader's modules

import argparse
import json
from pathlib import Path

from reader import GaugeReader

ROOT = Path(__file__).resolve().parent.parent
# Without head arguments: the heads of the first read of the open photos (the number reader's real
# windows and the tachometer head came from it), or, where those runs are missing, the released ones.
FIRST = dict(dial="runs/2026-11-23_heads-mixed-dial/dial.safetensors",
             points4="runs/2026-11-23_heads-mixed-points/points4.safetensors",
             points7="runs/2026-11-23_heads-mixed-points/points7.safetensors",
             numbers="runs/2026-11-23_numbers-head/numbers.safetensors")
HEADS = ({k: ROOT / v for k, v in FIRST.items()} if all((ROOT / v).exists() for v in FIRST.values())
         else {k: ROOT / "weights" / f"{k}.safetensors" for k in FIRST})
# the router changes only the confidence and the decision, not what is kept
ROUTER = ROOT / "runs/2026-11-23_router" if (ROOT / "runs/2026-11-23_router").exists() else ROOT / "weights" / "router"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--dir", default="data/labeling")
    ap.add_argument("--ids-prefix", default="co", help="first letters of the ids to read (c: Commons, o: Openverse)")
    # a build as in eval_measurebench.py (any of these given -> they replace the old default heads)
    for k in ("--dial", "--points4", "--points7", "--numbers", "--needle", "--reader", "--tipwin", "--points4-extra", "--rim", "--tach", "--router"):
        ap.add_argument(k)
    ap.add_argument("--reader-mode", default="fixes", choices=("fixes", "plus", "both", "only"))
    ap.add_argument("--tipwin-rule", default="strongest", choices=("strongest", "weighted"))
    ap.add_argument("--scale-filter", default="none", choices=("none", "row"))
    ap.add_argument("--mult-rule", default="v1", choices=("v1", "v2"))
    ap.add_argument("--n2-guard", type=float, default=0.0)
    ap.add_argument("--tta", type=int, default=0)
    ap.add_argument("--radius-tol", type=float, default=0.0)
    ap.add_argument("--tip-peak", action="store_true", help="tip from the strongest peak of the points head's map, not its mean")
    ap.add_argument("--tipwin-rounds", type=int, default=1, help="run the tip-window head again on a window re-centred on its answer, up to N rounds")
    ap.add_argument(
        "--tip-ring", type=float, default=0.0, help="refind a tip nearer the pivot than this share of the number ring's radius (0.6), within the ring"
    )
    ap.add_argument("--vote", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="read only the first N photos, for a quick check")
    args = ap.parse_args()
    base = Path(args.dir)
    found = [json.loads(l) for l in (base / "found.jsonl").read_text().splitlines() if l.strip()]
    todo = [s for s in found if s["id"][0] in args.ids_prefix and (base / "images" / f"{s['id']}.jpg").exists()]
    todo = todo[: args.limit] if args.limit else todo
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    done = set()
    path = out / "answers.jsonl"
    if path.exists():
        done = {json.loads(l)["id"] for l in path.read_text().splitlines() if l.strip()}
    chosen = (
        {
            k: getattr(args, k)
            for k in (
                "dial",
                "points4",
                "points7",
                "numbers",
                "needle",
                "reader",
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
                "router",
            )
            if getattr(args, k)
        }
        if args.dial
        else dict(HEADS)
    )
    chosen.setdefault("router", ROUTER)
    (out / "settings.json").write_text(json.dumps({k: str(v) for k, v in chosen.items()}, indent=2) + "\n")
    reader = GaugeReader(letterbox=True, fallback=False, rotations=(), **chosen)
    with path.open("a") as f:
        for i, s in enumerate(todo, 1):
            if s["id"] in done:
                continue
            r = reader.read(base / "images" / f"{s['id']}.jpg")
            f.write(json.dumps({"id": s["id"], "frame": str(base / "images" / f"{s['id']}.jpg"), "license": s["license"], **r}) + "\n")
            f.flush()
            if i % 25 == 0 or i == len(todo):
                print(f"{i}/{len(todo)} read", flush=True)
    print(f"done -> {path}")


if __name__ == "__main__":
    main()
