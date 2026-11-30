"""MeasureBench's 118 real clocks read by the clock reader (reader/clock_reader.py, read.py --clock), scored by the
benchmark's own rule (clock_scores.scores): right overall, on the minute and on the second questions. Writes
summary.json and answers.jsonl (each question's time), which eval_units.py --clocks adds to the 711 dial questions.
On MLX the README's numbers; on PyTorch close to them, not identical.

usage: eval_clock_reader.py [--weights weights] [--limit 0] --out results/measurebench-clocks
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "reader"))  # the reader's modules

import argparse
import json
from pathlib import Path

import backend
from clock_reader import ClockReader
from clock_scores import clock_questions, scores

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "weights"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--votes", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    w = Path(args.weights)
    dial = w / "clock_dial.safetensors"  # v1.5: clocks keep the v1.4 dial head; a run folder has only dial.safetensors
    reader = ClockReader(dial=dial if dial.exists() else w / "dial.safetensors", head=w / "clock_polar.safetensors")
    qs = clock_questions()[: args.limit or None]
    answers, per, kept = {}, [], {}
    for k, q in enumerate(qs, 1):
        r = reader.read(ROOT / "data/MeasureBench/images" / f"{q['question_id']}.png", keep=True, votes=args.votes)
        answers[q["question_id"]] = r["time"] or ""
        kept[q["question_id"]] = r.pop("kept")
        per.append({"id": q["question_id"], **r})
        if k % 20 == 0 or k == len(qs):
            print(f"{k}/{len(qs)}", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {"backend": backend.NAME, **scores(answers, qs)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    (out / "answers.jsonl").write_text("".join(json.dumps(p) + "\n" for p in per))
    (out / "head_outputs.json").write_text(json.dumps(kept) + "\n")  # the head's outputs and OCR texts, rays included
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
