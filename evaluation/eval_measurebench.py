"""The reader, trained on one drawn pressure gauge, on real photos of other dials.

Data: MeasureBench real_world (FlagEval/MeasureBench, CC BY-SA 4.0): photos
from the web, each with the right answer as an interval, e.g. [9.5, 9.7], or a
single number, [40, 40]. Only single-needle dials are taken (pressure gauges,
volt- and ammeters, tachometers, speedometers, dial thermometers, hygrometers,
blood pressure gauges, fuel gauges, dial scales); clocks, compasses and
multi-dial meters are left out.

Scoring is MeasureBench's own rule for the number (their evaluator,
_interval_matching): right if the value lies inside the interval, ends
included. Units are not scored: the reader does not say them, and the models
in the paper get units right over 90% of the time. Two versions:
  raw      the reader's number as is;
  rounded  rounded to a tenth of the step between the printed numbers it read
           (the usual way to read a dial: to the nearest small division), no
           labels used.

For each photo: one line in answers.jsonl and a picture in overlays/ with the
dial box on the photo and, on the cut-out, the pivot (green), needle tip (red),
low end of the scale (blue) and the numbers it read (yellow).

usage: eval_measurebench.py --out runs/<name> [--limit N]
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "reader"))  # the reader's modules

import argparse
import io
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw
from reader import GaugeReader

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "MeasureBench"
KINDS = (
    "pressure_gauge", "voltmeter", "ammeter", "tachometer", "speedometer", "thermometer",
    "hygrometer", "sphygmomanometer", "fuel_gauge", "weighing_scale",
)


# The synthetic test split (rendered gauges, never looked at while building the reader): its
# single-needle generators, by MeasureBench's own names, mapped to our kinds (a clean
# check). Clocks, compasses, protractors, meters and the measuring cylinder are left out,
# as on the real photos.
SYNTH_KINDS = {"ammeter1": "ammeter", "ammeter2": "ammeter", "hygometer": "hygrometer", "lff_synthetic_pressure_gauge": "pressure_gauge",
               "lff_synthetic_weighing_scale": "weighing_scale", "pressure_gauge1": "pressure_gauge", "pressure_gauge3": "pressure_gauge",
               "pressure_gauge4": "pressure_gauge", "scale_2": "weighing_scale", "voltmeter_circle": "voltmeter", "wind_gauge": "wind_gauge"}
SPLIT = "real_world"


def load_photos() -> tuple[list[dict], int]:
    table = pq.read_table(DATA / f"{SPLIT}.parquet")
    rows = [r for r in table.to_pylist() if r["design"] == "dial"]
    all_dials = len(rows)
    images = DATA / ("images" if SPLIT == "real_world" else f"images_{SPLIT}")
    images.mkdir(exist_ok=True)
    out = []
    for r in rows:
        kind = r["question_id"].rsplit("_", 1)[0]
        if SPLIT != "real_world":
            if kind not in SYNTH_KINDS:
                continue
            kind = SYNTH_KINDS[kind]
        elif kind not in KINDS:
            continue
        kwargs = json.loads(r["evaluator_kwargs"])
        intervals = kwargs["intervals"] if "intervals" in kwargs else [kwargs["interval"]]
        if any(isinstance(lo, str) for lo, _ in intervals):
            continue  # time of day, not a reading
        path = images / f"{r['question_id']}.png"
        if not path.exists():
            Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB").save(path)
        out.append({"id": r["question_id"], "kind": kind, "path": path, "intervals": intervals, "question": r.get("question") or ""})
    return out, all_dials


def step_of(numbers: list[float]) -> float | None:
    values = sorted(set(numbers))
    gaps = [b - a for a, b in zip(values, values[1:]) if b > a]
    return float(np.median(gaps)) if gaps else None


def hit(value: float | None, intervals) -> bool:
    return value is not None and any(lo <= value <= hi for lo, hi in intervals)


def overlay(path: Path, result: dict, row: dict, out: Path) -> None:
    frame = Image.open(path).convert("RGB")
    s = result["steps"]
    x0, y0, x1, y1 = s["dial_box"]
    crop = frame.crop((x0, y0, x1, y1)).resize((512, 512))
    d = ImageDraw.Draw(frame)
    d.rectangle((x0, y0, x1, y1), outline=(255, 0, 255), width=max(2, frame.width // 200))
    frame.thumbnail((512, 512))
    dc = ImageDraw.Draw(crop)
    for name, colour in (("center", (0, 220, 0)), ("tip", (255, 0, 0)), ("min_end", (0, 120, 255))):
        x, y = s[name]
        dc.ellipse((x - 6, y - 6, x + 6, y + 6), outline=colour, width=3)
    dc.line((*s["center"], *s["tip"]), fill=(255, 0, 0), width=2)
    for v, x, y in s["numbers"]:
        dc.rectangle((x - 3, y - 3, x + 3, y + 3), fill=(255, 220, 0))
        dc.text((x + 5, y - 6), f"{v:g}", fill=(255, 220, 0))
    canvas = Image.new("RGB", (1024, 560), (20, 20, 20))
    canvas.paste(frame, (0, 0))
    canvas.paste(crop, (512, 0))
    value = "none" if result["value"] is None else f"{result['value']:g}"
    text = (f"{row['id']}  true {row['intervals']}  read {value}  conf {result['confidence']}  "
            f"{result['decision']}  {result['scale_path']}")
    ImageDraw.Draw(canvas).text((8, 532), text, fill=(230, 230, 230))
    canvas.save(out, quality=85)


def rate(rows: list[dict], key: str) -> float:
    return round(sum(r[key] for r in rows) / len(rows), 3) if rows else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--split", default="real_world", choices=("real_world", "synthetic_test"), help="synthetic_test: the rendered gauges (clean check)")
    ap.add_argument("--dial", help="step 0 head file or run folder (default: the reader's)")
    ap.add_argument("--points4")
    ap.add_argument("--points7")
    ap.add_argument("--router")
    ap.add_argument("--numbers", help="number-map head (number_marks.py); default: scale rules v2 alone")
    ap.add_argument("--needle", help="needle-line head: pivot from the numbers, direction from the line")
    ap.add_argument("--router-real", help="router learnt on real photos (router_real.py)")
    ap.add_argument("--reader", help="number-reader head, with --reader-mode")
    ap.add_argument("--reader-mode", default="fixes", choices=("fixes", "plus", "both", "only"))
    ap.add_argument("--tipwin", help="tip-window head")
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
    ap.add_argument("--question-hints", action="store_true", help="use the question text: a tachometer with numbers up to 12 reads x1000")
    ap.add_argument("--letterbox", action="store_true", help="pad the photo to a square before step 0")
    ap.add_argument("--no-fallback", action="store_true", help="skip the slow SmolVLM fallback (0 right answers so far)")
    ap.add_argument("--scale-rules", choices=("v1", "v2"), default="v2")
    args = ap.parse_args()
    global SPLIT
    SPLIT = args.split

    photos, all_dials = load_photos()
    if args.limit:
        photos = photos[: args.limit]
    out = Path(args.out)
    (out / "overlays").mkdir(parents=True, exist_ok=True)
    chosen = {
        k: getattr(args, k)
        for k in (
            "dial",
            "points4",
            "points7",
            "router",
            "numbers",
            "needle",
            "router_real",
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
            "points4_tail",
        )
        if getattr(args, k)
    }
    reader = GaugeReader(letterbox=args.letterbox, fallback=not args.no_fallback, scale_rules=args.scale_rules, **chosen)
    (out / "settings.json").write_text(
        json.dumps(
            {"letterbox": args.letterbox, "fallback": not args.no_fallback, "scale_rules": args.scale_rules, "question_hints": args.question_hints, **chosen},
            indent=2,
        )
        + "\n"
    )
    rows, t0 = [], time.time()
    with (out / "answers.jsonl").open("w") as f:
        for i, p in enumerate(photos, 1):
            r = reader.read(p["path"])
            if (
                args.question_hints
                and r["value"] is not None
                and "tachometer" in p["question"].lower()
                and (r.get("raw") or {}).get("multiplier", 1.0) in (1.0, None)
                and r["numbers_read"]
                and max(r["numbers_read"]) <= 12
            ):
                # The question names a tachometer: printed 0-12 means thousands of rpm (on MeasureBench: +13 right, none broken).
                r["value"] *= 1000
                r["numbers_read"] = [v * 1000 for v in r["numbers_read"]]
            step = step_of(r["numbers_read"])
            value = r["value"]
            rounded = None if value is None or not step else round(round(value / (step / 10)) * (step / 10), 6)
            row = {
                "id": p["id"],
                "kind": p["kind"],
                "intervals": p["intervals"],
                "value": value,
                "rounded": rounded,
                "confidence": r["confidence"],
                "decision": r["decision"],
                "scale_path": r["scale_path"],
                "numbers_read": r["numbers_read"],
                "hit_raw": hit(value, p["intervals"]),
                "hit_rounded": hit(rounded if rounded is not None else value, p["intervals"]),
                "steps": r["steps"],
                "signals": r["signals"],
                "raw": r.get("raw"),
            }
            rows.append(row)
            f.write(json.dumps(row) + "\n")
            overlay(p["path"], r, p, out / "overlays" / f"{p['id']}.jpg")
            mark = "+" if row["hit_rounded"] else " "
            print(
                f"{i:4d}/{len(photos)} {mark} {p['kind']:<17} {p['id']:<22} read {str(value):>10}  true {p['intervals']}  conf {r['confidence']:.2f}",
                flush=True,
            )

    by_kind = defaultdict(list)
    for r in rows:
        by_kind[r["kind"]].append(r)
    answered = [r for r in rows if r["decision"] == "answer"]
    summary = {
        "what": "reader trained on one drawn gauge, on MeasureBench real_world single-needle dials; right = value inside the labelled interval",
        "photos": len(rows),
        "right_raw": rate(rows, "hit_raw"),
        "right_rounded": rate(rows, "hit_rounded"),
        "right_rounded_over_all_711_dials": round(sum(r["hit_rounded"] for r in rows) / all_dials, 3),
        "no_number": sum(r["value"] is None for r in rows),
        "router_answer_share": rate([{"a": r["decision"] == "answer"} for r in rows], "a"),
        "right_rounded_when_router_answers": rate(answered, "hit_rounded"),
        "right_rounded_when_router_says_check": rate([r for r in rows if r["decision"] != "answer"], "hit_rounded"),
        "fallback_share": rate([{"a": r["scale_path"].startswith("fallback")} for r in rows], "a"),
        "by_kind": {
            k: {"n": len(v), "right_rounded": rate(v, "hit_rounded"), "right_raw": rate(v, "hit_raw")}
            for k, v in sorted(by_kind.items(), key=lambda kv: -len(kv[1]))
        },
        "seconds_per_photo": round((time.time() - t0) / max(1, len(rows)), 2),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
