"""Value and unit on MeasureBench's real photos, scored by the benchmark's rule (the value inside the
interval and the unit among the accepted ones): over the 546 single-needle dials and over all 711 dial
questions (its Dial column; clocks count as wrong unless --clocks gives the clock reader's answers). From the saved
answers of eval_measurebench.py (546) and read_kind.py (compasses and meters); the unit by
units.UnitPicker, with the instrument the question names, as the models compared also see it, and (v1.6) the value
with the question's rules (reader/question_hints.py: a tachometer's multiplier from its highest scale number, x10^-1,
unit notes, fuel gauges by their marks); until v1.5 a tachometer read in thousands when its numbers stopped at 12 and a
fuel gauge by fuel_read.py;
- the picture's kinds (kinds.json) are used on the 546 single-needle photos only, as in the measured run.
Writes summary.json and per_question.jsonl (each question's value, unit, where the unit came from, right).

usage: eval_units.py --real results/measurebench-real --others results/measurebench [--clocks results/measurebench-clocks]
                     [--weights weights/units] --out results/units
       (--others is the prefix of the read_kind.py folders: results/measurebench-compass, ...)
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "reader"))  # the reader's modules

import argparse
import json
from pathlib import Path

import backend
import pyarrow.parquet as pq
from PIL import Image
from question_hints import with_question
from unit_rule import mb_right
from units import UnitPicker, question_kind

ROOT = Path(__file__).resolve().parent.parent
OTHER_KINDS = ("compass", "gas_meter", "electricity_meter", "flow_meter", "water_meter")


def rounded_to_step(v: float, nums: list[float]) -> float:
    vals = sorted(set(nums))
    gaps = sorted(b - a for a, b in zip(vals, vals[1:]) if b > a)
    if not gaps:
        return v
    mid = len(gaps) // 2
    step = gaps[mid] if len(gaps) % 2 else (gaps[mid - 1] + gaps[mid]) / 2
    return round(round(v / (step / 10)) * (step / 10), 6)


def clock_rows(folder) -> list[dict]:
    """The clock questions with the clock reader's time, right by the benchmark's rule for times (no unit)."""
    if not folder:
        return []
    from clock_scores import clock_questions
    from compare_vlms import score
    qs = {q["question_id"]: q for q in clock_questions()}
    rows = []
    for line in (Path(folder) / "answers.jsonl").read_text().splitlines():
        r = json.loads(line)
        rows.append({"id": r["id"], "set": "clock", "question_kind": "clock", "value": r.get("time"), "unit": None,
                     "unit_from": "clock reader", "right": bool(score(r.get("time") or "", qs[r["id"]])["all"])})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", required=True, help="eval_measurebench.py output folder (the 546 single-needle photos)")
    ap.add_argument("--others", help="prefix of the read_kind.py output folders")
    ap.add_argument("--clocks", help="eval_clock_reader.py output folder: the clock questions answered with a time (v1.4)")
    ap.add_argument("--weights", default=str(ROOT / "weights" / "units"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    table = pq.read_table(ROOT / "data/MeasureBench/real_world.parquet",
                          columns=["question_id", "evaluator_kwargs", "design", "question"]).to_pylist()
    meta = {r["question_id"]: (json.loads(r["evaluator_kwargs"]), r["design"]) for r in table}
    qkind = {r["question_id"]: question_kind(r["question"]) for r in table}
    question = {r["question_id"]: r["question"] or "" for r in table}
    dial = sum(1 for r in table if r["design"] == "dial")
    images = ROOT / "data/MeasureBench/images"
    _, _, vision = backend.load_model()
    picker = UnitPicker(args.weights, vision)
    per = []

    rows = [json.loads(line) for line in (Path(args.real) / "answers.jsonl").read_text().splitlines() if line.strip()]
    for i, r in enumerate(rows, 1):
        qk = qkind.get(r["id"])
        value = r["rounded"] if r.get("rounded") is not None else r["value"]
        w = with_question(r, question[r["id"]])
        if w["question_rule"]:
            value = rounded_to_step(w["value"], w["numbers_read"])
            if {"M1", "M2", "M3"} & set(w["question_rule"]) and r["value"]:  # the unit picker sees the multiplier used
                r = {**r, "numbers_read": w["numbers_read"],
                     "raw": {**(r.get("raw") or {}), "multiplier": ((r.get("raw") or {}).get("multiplier") or 1.0) * w["value"] / r["value"]}}
        photo = Image.open(images / f"{r['id']}.png").convert("RGB")
        u, how = picker.unit(r, photo, qk=qk)
        if u == "%" and qk == "hygrometer":
            u = "% RH"  # MeasureBench matches the unit as a substring: "% RH" also holds "%"
        right = value is not None and mb_right(value, u, meta[r["id"]][0])
        per.append({"id": r["id"], "set": "546", "question_kind": qk, "value": value, "unit": u, "unit_from": how, "right": bool(right)})
        if i % 50 == 0:
            print(f"546: {i}/{len(rows)}", flush=True)

    for kind in OTHER_KINDS if args.others else ():
        p = Path(f"{args.others}-{kind}") / "answers.jsonl"
        if not p.exists():
            print(f"{p} missing: its questions count as wrong", flush=True)
            continue
        for line in p.read_text().splitlines():
            r = json.loads(line)
            kw, design = meta[r["id"]]
            if design != "dial" or r["value"] is None or any(isinstance(a, str) for a, _ in r["intervals"]):
                continue
            cands = [r["value"], r["value"] % 360] if kind == "compass" else [r["value"]]
            photo = Image.open(images / f"{r['id']}.png").convert("RGB")
            u, how = picker.unit(r, photo, qk=qkind.get(r["id"]), kind=kind, use_kinds=False)
            right = any(mb_right(x, u, kw) for x in cands)
            per.append({"id": r["id"], "set": kind, "question_kind": qkind.get(r["id"]), "value": r["value"], "unit": u,
                        "unit_from": how, "right": bool(right)})

    per += clock_rows(args.clocks)
    right546 = sum(p["right"] for p in per if p["set"] == "546")
    right711 = sum(p["right"] for p in per)
    summary = {"546 single-needle, value and unit": right546, "546 questions": len(rows),
               "711 dial, value and unit": right711, "711 questions": dial, "answered of the 711": len(per),
               "unit from": {k: sum(1 for p in per if p["unit_from"] == k) for k in sorted({p["unit_from"] for p in per})},
               "backend": backend.NAME}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    (out / "per_question.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in per))
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
