"""This reader next to Gemini 2.5 Pro and GPT-5 on the same MeasureBench questions, category by category.

MeasureBench publishes each model's answer to every question (flageval-baai/MeasureBench,
result_example/*.json; downloaded to data/MeasureBench/results/). They are scored here with the
benchmark's own rule, re-written from evaluation/measure_bench_evaluator.py: the text after
"Answer", the last number in it inside the interval (value right), and one of the accepted units as a
substring (unit right); "right" = both. A check that the copy is faithful: the overall and dial numbers
of the paper's Table 2 must come out.

Categories, each on exactly the same questions for all three systems:
- real photos, 546 single-needle dials, value right   (ours: <real run>/answers.jsonl, hit_rounded)
- real photos, all 711 dial questions, value and unit (ours: the unit_eval count, 232)
- synthetic split, 330 single-needle dials, value right (ours: <synthetic run>/answers.jsonl)
- the same three by instrument kind, and who is right where the other is not.

usage: compare_vlms.py [--real results/measurebench-real] [--synth results/measurebench-synthetic]
                       [--ours-711 232] [--out results/compare]
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "reader"))  # the reader's modules

import argparse
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
MODELS = {"Gemini 2.5 Pro": "gemini-2.5-pro", "GPT-5": "gpt-5"}
NUM = re.compile(r"(?P<fraction>[+\-]?\d+\s*/\s*[+\-]?\d+)|(?P<decimal>[+\-]?(?:\d*\.\d+|\d+\.\d*))|(?P<integer>[+\-]?\d+)")


def normalize(text: str) -> str:
    for a, b in {"′": "'", "\u00a0": " ", "‐": "-", "−": "-", "–": "-", "⋅": "·"}.items():
        text = text.replace(a, b)
    return text


def extract(answer: str) -> str:
    for ind in ("Answer:", "Answer", "答案：", "答案:", "答案"):
        if ind in answer:
            return answer.split(ind)[-1].strip()
    m = re.search(r"\\boxed\{([^}]+)\}", answer)
    return m.group(1).strip() if m else answer


def numbers(text: str) -> list[float]:
    out = []
    for m in NUM.finditer(text):
        s = m.group(0).strip()
        try:
            if m.lastgroup == "fraction":
                a, b = re.split(r"\s*/\s*", s, maxsplit=1)
                if int(b) != 0:
                    out.append(int(a) / int(b))
            else:
                out.append(float(s))
        except ValueError:
            continue
    return out


def seconds(parts) -> int:
    return sum(k * int(p) for k, p in zip((3600, 60, 1), parts) if p != "")


def match(pred: str, interval, units) -> dict:
    res = {"all": 0, "value": 0, "unit": 0, "err": None, "read": None}
    low = unicodedata.normalize("NFKC", pred.lower()).replace("µ", "μ")
    res["unit"] = None if not units else int(any(unicodedata.normalize("NFKC", u.lower()).replace("µ", "μ") in low for u in units))
    if isinstance(interval[0], str):  # a time
        lo, hi = seconds(interval[0].split(":")), seconds(interval[1].split(":"))
        found = re.findall(r"\b(\d{1,2}):(\d{2})(?::(\d{2}))?\b", pred)
        if not found:
            return res
        val = seconds(found[0])
    else:
        lo, hi = interval
        nums = numbers(pred)
        if not nums or math.isinf(nums[-1]) or math.isnan(nums[-1]):
            return res
        val = float(nums[-1])
    res["read"] = val
    if val < lo or val > hi:
        res["err"] = min(abs((val - lo) / (lo + 1e-6)), abs((val - hi) / (hi + 1e-6)))
        return res
    res["value"], res["err"] = 1, 0
    if res["unit"] in (None, 1):
        res["all"] = 1
    return res


def score(pred: str, row) -> dict:
    kw = json.loads(row["evaluator_kwargs"])
    pred = normalize(extract(pred))
    if row["evaluator"] == "interval_matching":
        return match(pred, kw["interval"], kw.get("units") or [])
    units = kw.get("units") or [[]] * len(kw["intervals"])
    best = None
    for iv, un in zip(kw["intervals"], units):
        r = match(pred, iv, un)
        if r["all"]:
            return r
        if best is None or r["value"] + (1 if r["unit"] is None else r["unit"]) > best["value"] + (1 if best["unit"] is None else best["unit"]) \
                or (r["err"] is not None and best["err"] is not None and r["err"] < best["err"]):
            best = r
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default="results/measurebench-real", help="eval_measurebench.py output on the real photos")
    ap.add_argument("--synth", default="results/measurebench-synthetic", help="eval_measurebench.py output on the synthetic split")
    ap.add_argument("--ours-711", type=int, default=232, help="this reader on all 711 dial questions with the unit (eval_units.py; 232 for the release)")
    ap.add_argument("--out", default="results/compare")
    args = ap.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    gt = {}
    for split in ("real_world", "synthetic_test"):
        for r in pq.read_table(
            ROOT / "data" / "MeasureBench" / f"{split}.parquet", columns=["question_id", "image_type", "design", "evaluator", "evaluator_kwargs"]
        ).to_pylist():
            gt[(split, r["question_id"])] = r
    res = {name: {} for name in MODELS}
    check = {}
    for name, stem in MODELS.items():
        for split, suffix in (("real_world", "real"), ("synthetic_test", "syth")):
            preds = json.loads((ROOT / "data" / "MeasureBench" / "results" / f"{stem}_{suffix}.json").read_text())
            for p in preds:
                res[name][(split, p["question_id"])] = score(p["answer"], gt[(split, p["question_id"])])
            rows = [k for k in gt if k[0] == split]
            dial = [k for k in rows if gt[k]["design"] == "dial"]
            check[f"{name} {suffix}"] = {
                "overall": round(100 * sum(res[name][k]["all"] for k in rows) / len(rows), 1),
                "dial": round(100 * sum(res[name][k]["all"] for k in dial) / len(dial), 1),
            }
    ours_real = {r["id"]: r for r in map(json.loads, open(ROOT / args.real / "answers.jsonl"))}
    ours_syn = {r["id"]: r for r in map(json.loads, open(ROOT / args.synth / "answers.jsonl"))}
    dial711 = [k for k in gt if k[0] == "real_world" and gt[k]["design"] == "dial"]
    cats = {
        "real 546 single-needle, value": [("real_world", q) for q in ours_real],
        "synthetic 330 single-needle, value": [("synthetic_test", q) for q in ours_syn],
    }
    table = {}
    for cat, keys in cats.items():
        ours = ours_real if cat.startswith("real") else ours_syn
        row = {"questions": len(keys), "this reader": sum(bool(ours[q]["hit_rounded"]) for _, q in keys)}
        for name in MODELS:
            row[name] = sum(res[name][k]["value"] for k in keys)
        table[cat] = row
    table["real 711 dial, value and unit"] = {
        "questions": len(dial711),
        "this reader": args.ours_711,
        **{name: sum(res[name][k]["all"] for k in dial711) for name in MODELS},
    }
    by_kind = defaultdict(lambda: defaultdict(int))
    for split, q in cats["real 546 single-needle, value"]:
        kind = gt[(split, q)]["image_type"]
        by_kind[kind]["n"] += 1
        by_kind[kind]["this reader"] += bool(ours_real[q]["hit_rounded"])
        for name in MODELS:
            by_kind[kind][name] += res[name][(split, q)]["value"]
    pair = Counter()
    per_q = []
    for split, q in cats["real 546 single-needle, value"]:
        a, g = bool(ours_real[q]["hit_rounded"]), bool(res["Gemini 2.5 Pro"][(split, q)]["value"])
        pair[("both right" if a and g else "only this reader" if a else "only Gemini 2.5 Pro" if g else "neither")] += 1
        iv = ours_real[q]["intervals"][0]
        per_q.append(
            {
                "id": q,
                "kind": gt[(split, q)]["image_type"],
                "true": iv,
                "intervals": ours_real[q]["intervals"],
                "ours": ours_real[q]["rounded"],
                "ours_ok": a,
                **{name: {"read": res[name][(split, q)]["read"], "ok": bool(res[name][(split, q)]["value"])} for name in MODELS},
            }
        )
    summary = {
        "check_against_paper_table2": check,
        "categories": table,
        "by_kind_546_value": {k: dict(v) for k, v in sorted(by_kind.items(), key=lambda x: -x[1]["n"])},
        "pairs_546_value_vs_gemini": dict(pair),
    }
    (out / "compare.json").write_text(json.dumps(summary, indent=1) + "\n")
    (out / "per_question_546.jsonl").write_text("".join(json.dumps(x) + "\n" for x in per_q))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
