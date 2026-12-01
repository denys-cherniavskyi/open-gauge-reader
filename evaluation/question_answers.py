"""eval_measurebench.py answers with the question asked about each photo (v1.6): the rules of reader/question_hints.py
(a tachometer's multiplier, x10^-1, unit notes, fuel gauges by their marks) on the saved answers, then the evaluation's
rounding (a tenth of the step between the numbers read) and MeasureBench's rule for the value again. The run itself
stays the picture-only one; this writes a second folder next to it, for compare_vlms.py (the two models compared get
the question too).

usage: question_answers.py --run results/measurebench-real [--split real_world] --out results/measurebench-real-q
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "reader"))  # the reader's modules

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq
from eval_measurebench import hit, step_of
from question_hints import with_question

ROOT = Path(__file__).resolve().parent.parent


def scored(r: dict) -> dict:
    step = step_of(r["numbers_read"])
    value = r["value"]
    rounded = None if value is None or not step else round(round(value / (step / 10)) * (step / 10), 6)
    return {**r, "rounded": rounded, "hit_raw": hit(value, r["intervals"]),
            "hit_rounded": hit(rounded if rounded is not None else value, r["intervals"])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="eval_measurebench.py output folder, run without --question-hints")
    ap.add_argument("--split", default="real_world", choices=("real_world", "synthetic_test"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    run, out = Path(args.run), Path(args.out)
    if json.loads((run / "settings.json").read_text()).get("question_hints"):
        raise SystemExit("this run used the question already (--question-hints)")
    qs = {q["question_id"]: q["question"] or "" for q in
          pq.read_table(ROOT / f"data/MeasureBench/{args.split}.parquet", columns=["question_id", "question"]).to_pylist()}
    rows = [json.loads(line) for line in (run / "answers.jsonl").read_text().splitlines() if line.strip()]
    new = []
    for r in rows:
        w = with_question(r, qs.get(r["id"], ""))
        new.append(scored(w) if w["question_rule"] else {**r, "question_rule": []})
    out.mkdir(parents=True, exist_ok=True)
    (out / "answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in new))
    (out / "settings.json").write_text(json.dumps({"from": str(run), "question_hints": True}, indent=2) + "\n")
    s = {"photos": len(new), "right_value_picture_only": sum(r["hit_rounded"] for r in rows),
         "right_value": sum(r["hit_rounded"] for r in new), "changed by the question": sum(bool(r["question_rule"]) for r in new)}
    (out / "summary.json").write_text(json.dumps(s, indent=1) + "\n")
    print(json.dumps(s))


if __name__ == "__main__":
    main()
