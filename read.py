"""Read analog dial gauges from photos: the value, the scale numbers it was read between, a confidence.

usage: python read.py photo.jpg [photo2.jpg ...] [--votes 5] [--question "What is the reading of the tachometer?"]
       python read.py --clock clock.jpg   (an analog clock: the time, reader/clock_reader.py)
       GAUGE_WEIGHTS=runs/train/weights python read.py photo.jpg   (your own heads)

One JSON line per photo. The settings are those of the build measured in the README (V5R):
five reads with slightly changed dial boxes, the median kept.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "reader"))
os.environ.setdefault("GAUGE_OCR", "rapid")  # open text recognition (RapidOCR); GAUGE_OCR=vision on a Mac with reader/ocr/ocr built for macOS Vision

from question_hints import with_question  # noqa: E402
from reader import GaugeReader  # noqa: E402

W = Path(os.environ.get("GAUGE_WEIGHTS") or HERE / "weights")  # GAUGE_WEIGHTS: a folder of heads you trained (training/README.md)


def build(votes: int = 5) -> GaugeReader:
    return GaugeReader(
        letterbox=True, fallback=False,
        dial=W / "dial.safetensors", points4=W / "points4.safetensors", points7=W / "points7.safetensors",
        router=W / "router", numbers=W / "numbers.safetensors", needle=W / "needle.safetensors",
        reader=W / "reader.safetensors", reader_mode="both", tipwin=W / "tipwin.safetensors", tipwin_rule="weighted",
        scale_filter="row", mult_rule="v2", n2_guard=90.0, tach=W / "tachometer.json", radius_tol=0.25, tip_ring=0.6,
        vote=votes,
    )


def step_of(numbers):
    values = sorted(set(numbers))
    gaps = sorted(b - a for a, b in zip(values, values[1:]) if b > a)
    if not gaps:
        return None
    mid = len(gaps) // 2
    return gaps[mid] if len(gaps) % 2 else (gaps[mid - 1] + gaps[mid]) / 2


def answer(reader: GaugeReader, photo, question: str | None = None) -> dict:
    """One photo's reading as read.py prints it: the value rounded to a tenth of the scale step,
    and the pivot and the tip in the photo's own pixels. With a question, its rules (reader/question_hints.py)."""
    r = reader.read(photo)
    if question:
        r = with_question(r, question)
    step = step_of(r.get("numbers_read") or [])
    value = r.get("value")
    rounded = None if value is None or not step else round(round(value / (step / 10)) * (step / 10), 6)
    s = r.get("steps") or {}
    box = s.get("dial_box")
    reads = [v for v in (r.get("signals") or {}).get("vote_values") or [] if v is not None]
    spread = round((max(reads) - min(reads)) / step, 2) if len(reads) >= 2 and step else None  # in scale steps

    def to_photo(p):  # the reader keeps points in the 512 x 512 dial cut-out
        if not box or not p:
            return None
        return [round(box[0] + p[0] * (box[2] - box[0]) / 512, 1), round(box[1] + p[1] * (box[3] - box[1]) / 512, 1)]
    return {
        "photo": str(photo), "value": rounded if rounded is not None else value, "value_raw": value,
        "scale_numbers": r.get("numbers_read"), "confidence": r.get("confidence"), "decision": r.get("decision"),
        "reads_spread_steps": spread,  # how far the reads differ, in scale steps: the smaller, the likelier right
        "dial_box": box, "pivot": to_photo(s.get("center")), "tip": to_photo(s.get("tip")),  # photo pixels
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("photos", nargs="+")
    ap.add_argument("--votes", type=int, default=5, choices=range(1, 10), help="reads per photo (1 is about 5x faster)")
    ap.add_argument("--clock", action="store_true", help="the photos are of analog clocks: print the time")
    ap.add_argument("--question", help="the question asked about the photos: a tachometer's multiplier, fuel gauges (reader/question_hints.py)")
    args = ap.parse_args()
    if args.clock:
        from clock_reader import ClockReader
        clocks = ClockReader(dial=W / "clock_dial.safetensors", head=W / "clock_polar.safetensors")
        for photo in args.photos:
            print(json.dumps({"photo": str(photo), **clocks.read(photo)}), flush=True)
        return
    reader = build(args.votes)
    for photo in args.photos:
        print(json.dumps(answer(reader, photo, args.question)), flush=True)


if __name__ == "__main__":
    main()
