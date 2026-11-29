"""Clocks scored by rules fixed before any v1.4 run.

MeasureBench, its 118 real clock questions, by the benchmark's own rule (compare_vlms.score: the first hh:mm[:ss] in
the answer, in seconds, inside an accepted interval): right overall, on the 67 questions whose interval is a minute or
wider and on the 51 that need the second (an interval narrower than a minute); a 95% Wilson interval (the 118 are not
independent: one wall clock model appears many times, finding v1.4-3, so the interval is optimistic); the share of
answers reading 10:10 (the advertising time; MeasureBench's Table 10 reports it for the models).
Sources: the answers MeasureBench published for Gemini 2.5 Pro and GPT-5, and any reader's answers as jsonl
({"id", "answer"}).

COCO by the protocol of Yang, Xie, Zisserman 2022 (arXiv:2111.09162): the hour exact and the minute within one on a
12-hour dial, against their labels (data/clocks-real/coco_final.csv): coco_score() for a reader's predictions.

usage: clock_scores.py [--reader name=answers.jsonl ...] [--out runs/<name>]
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "reader"))  # the reader's modules

import argparse
import csv
import json
import math
import re
from pathlib import Path

import pyarrow.parquet as pq
from compare_vlms import MODELS, score

ROOT = Path(__file__).resolve().parent.parent
MB = ROOT / "data" / "MeasureBench"


def secs(t: str) -> int:
    p = [int(float(x)) for x in t.split(":")]
    return p[0] * 3600 + p[1] * 60 + (p[2] if len(p) > 2 else 0)


def clock_questions() -> list[dict]:
    rows = pq.read_table(MB / "real_world.parquet", columns=["question_id", "image_type", "design", "evaluator", "evaluator_kwargs"]).to_pylist()
    out = []
    for r in rows:
        if not r["question_id"].startswith("clock"):
            continue
        kw = json.loads(r["evaluator_kwargs"])
        ivs = kw.get("intervals") or [kw.get("interval")]
        width = min(secs(hi) - secs(lo) for lo, hi in ivs)
        out.append({**r, "needs_second": width < 60})
    return out


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def ten_ten(answer: str) -> bool:
    m = re.search(r"(\d{1,2})\s*:\s*(\d{2})", answer or "")
    return bool(m) and int(m.group(1)) % 12 == 10 and int(m.group(2)) == 10


def scores(answers: dict[str, str], qs: list[dict]) -> dict:
    ok = {q["question_id"]: bool(score(answers.get(q["question_id"], ""), q)["all"]) for q in qs}
    minute = [q for q in qs if not q["needs_second"]]
    second = [q for q in qs if q["needs_second"]]
    k = sum(ok.values())
    return {"right": k, "of": len(qs), "share": round(k / len(qs), 4), "wilson_95": wilson(k, len(qs)),
            "minute questions right": f"{sum(ok[q['question_id']] for q in minute)} of {len(minute)}",
            "second questions right": f"{sum(ok[q['question_id']] for q in second)} of {len(second)}",
            "answers reading 10:10": round(sum(ten_ten(answers.get(q["question_id"], "")) for q in qs) / len(qs), 4)}


def coco_score(predictions: dict[str, tuple[int, int]], labels: Path = ROOT / "data" / "clocks-real" / "coco_final.csv") -> dict:
    """Yang et al.'s protocol: hour exact, minute within one, 12-hour dial; predictions by file name -> (hour, minute)."""
    rows = list(csv.DictReader(labels.open()))
    right = n = 0
    for r in rows:
        if r["file_name"] not in predictions:
            continue
        n += 1
        h, m = predictions[r["file_name"]]
        d = abs(((h * 60 + m) - (int(r["hour"]) * 60 + int(r["minute"])) + 360) % 720 - 360)
        right += d <= 1
    return {"right": right, "of": n, "share": round(right / max(n, 1), 4), "wilson_95": wilson(right, n)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader", action="append", default=[], help="name=path of a jsonl with id and answer")
    ap.add_argument("--out", default=str(ROOT / "runs" / "2026-11-28_clock-scores"))
    args = ap.parse_args()
    qs = clock_questions()
    result = {"questions": len(qs), "need the second (interval under a minute)": sum(q["needs_second"] for q in qs)}
    for name, stem in MODELS.items():
        answers = {p["question_id"]: p["answer"] for p in json.loads((MB / "results" / f"{stem}_real.json").read_text())}
        result[name] = scores(answers, qs)
    for spec in args.reader:
        name, path = spec.split("=", 1)
        answers = {r["id"]: r["answer"] for r in map(json.loads, open(path))}
        result[name] = scores(answers, qs)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
