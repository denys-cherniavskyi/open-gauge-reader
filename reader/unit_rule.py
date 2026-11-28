"""The unit of the reading, from the picture: the text the recogniser found on
the dial (V, A, mA, bar, psi, MPa, kPa, kgf/cm2, °C, °F, km/h, mph, rpm, %,
mmHg, kg ...), the one printed nearest the pivot; with no unit text, a
tachometer (head) means rpm and a full-circle 0-360 scale means degrees.

MeasureBench counts an answer right only when the value and the unit are
both right (its "Ovr"; the paper's Dial column is that over dial images);
this scores our saved answers the same way: value inside the interval and
our unit among the accepted ones (questions with no unit need none).

usage: unit_rule.py --mb runs/<run> [--others runs/<prefix>]  (others: read_kind runs of compass etc.)
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

from metric import hit, rounded  # noqa: F401 (not rescore: that pulls in MLX, and scoring saved answers needs none)

ROOT = Path(__file__).resolve().parent.parent

def _alone(u: str) -> str:
    return rf"^[(\[~=\-]*(?:dc|ac)?{u}(?:dc|ac)?[)\]~=\-]*$"


# canonical unit -> patterns on recognised text (after lower-casing, spaces removed, Cyrillic look-alikes mapped)
UNITS = [
    # kgf/cm² and kg/cm², lbs/in² and lb/in² are kept as printed: the answer is matched
    # against the question's spelling as a substring, and questions follow the dial
    ("kgf/cm²", r"kgf/cm|кгс|kгc"), ("kg/cm²", r"kg/cm"), ("lbs/in²", r"l?bs/in"), ("lb/in²", r"lb/in"),
    ("MPa", r"mpa|мпа"), ("kPa", r"kpa|кпа"), ("mbar", r"mbar|мбар"), ("bar", r"(?<![a-z])bar(?![a-z])|бар"),
    ("psi", r"psi"), ("mmHg", r"mmhg|ммрт"), ("inHg", r"inhg"),
    ("km/h", r"km/h|kmh|км/ч"), ("mph", r"mph"), ("rpm", r"rpm|r/min|1/min|u/min|об/мин|x1000r"),
    ("°C", r"°c|℃|ос\b|^c$"), ("°F", r"°f|℉"), ("%", r"%|rh"),
    # one- and two-letter units only as a word of their own ("A", "~V", "mA DC"), not inside
    # other text ("A/C", "A)OFF", brand names: 25.11, MeasureBench misses)
    ("kV", _alone("kv") + r"|кв\b"), ("mV", _alone("mv") + r"|мв\b"), ("V", _alone("v") + r"|volt|в$"),
    ("μA", r"μa|µa|мка"), ("mA", _alone("ma") + r"|ма$"), ("A", _alone("a") + r"|(?<![a-z])amp"),
    ("kg", r"(?<![a-z])kg(?![a-z/])|кг"), ("lb", r"(?<![a-z])lbs?(?![a-z])"),
]
# units of one quantity from the smallest to the largest: on a dial with two scales
# the scale with the bigger numbers is in the smaller unit
SIZE_ORDER = [["mbar", "mmHg", "kPa", "inHg", "psi", "lbs/in²", "lb/in²", "kgf/cm²", "kg/cm²", "bar", "MPa"], ["km/h", "mph"], ["°F", "°C"],
              ["μA", "mA", "A"], ["mV", "V", "kV"], ["lb", "kg"]]
CYR = str.maketrans({"А": "a", "а": "a", "В": "v", "Е": "e", "е": "e", "К": "k", "к": "k", "М": "m", "м": "m", "Н": "h",
                     "О": "o", "о": "o", "Р": "p", "р": "p", "С": "c", "с": "c", "Т": "t", "Х": "x", "х": "x"})
ACCEPT = {  # canonical unit -> words MeasureBench may list for it
    "V": {"v", "volt", "volts"},
    "kV": {"kv", "kilovolt"},
    "mV": {"mv", "millivolt"},
    "A": {"a", "ampere", "amp", "amps"},
    "mA": {"ma", "milliampere"},
    "μA": {"μa", "µa", "microampere", "ua"},
    "rpm": {"rpm", "r/min", "revolutions per minute"},
    "km/h": {"km/h", "kilometers per hour", "kilometres per hour", "kph"},
    "mph": {"mph", "miles per hour"},
    "psi": {"psi", "pounds per square inch", "pound per square inch"},
    "bar": {"bar"},
    "mbar": {"mbar", "millibar"},
    "MPa": {"mpa"},
    "kPa": {"kpa"},
    "kgf/cm²": {"kgf/cm^2", "kgf/cm²", "kg/cm²", "kg/cm2"},
    "kg/cm²": {"kgf/cm^2", "kgf/cm²", "kg/cm²", "kg/cm^2", "kg/cm2"},
    "lbs/in²": {"psi", "lbs/in²", "lbs/in^2", "lb/in²", "lb/in^2"},
    "lb/in²": {"psi", "lbs/in²", "lbs/in^2", "lb/in²", "lb/in^2"},
    "mmHg": {"mmhg"},
    "inHg": {"inhg"},
    "°C": {"°c", "celsius", "degree celsius", "degree celcius"},
    "°F": {"°f", "fahrenheit"},
    "%": {"%", "percent", "%rh"},
    "% RH": {"%", "percent", "%rh", "% rh", "% relative humidity"},
    "kg": {"kg", "kilograms", "kilogram", "kilo"},
    "lb": {"lb", "lbs", "pound", "pounds"},
    "degree": {"degree", "°", "degrees"},
}


def unit_of(texts, center, crop_size=512, tach=False, circular=False, read=None):
    """The unit printed nearest the pivot. With `read` (the scale numbers the value was
    read from) and two units of one quantity on the dial (psi and bar, km/h and mph),
    the unit of the scale actually read: bigger numbers than the other printed numbers
    -> the smaller unit, smaller numbers -> the bigger unit."""
    found = []
    for t in texts:
        s = t["text"].translate(CYR).lower().replace(" ", "")
        raw = t["text"].lower().replace(" ", "")  # Cyrillic spellings (мпа, км/ч, об/мин) are matched on the text as printed
        if any(ch.isdigit() for ch in s) and not re.search(r"x1000|1/min|kgf/cm|kg/cm|bs/in|lb/in", s):
            continue
        for canon, pat in UNITS:
            if re.search(pat, s) or re.search(pat, raw):
                x, y, w, h = t["box"]
                found.append((math.dist((x + w / 2, y + h / 2), center), canon))
                break
    if found and read:
        kinds = {c for _, c in found}
        for order in SIZE_ORDER:
            same = [u for u in order if u in kinds]
            if len(same) < 2:
                continue
            others = [
                float(tok)
                for t in texts
                for tok in t["text"].replace(",", ".").split()
                if re.fullmatch(r"\d{1,4}(?:\.\d+)?", tok) and float(tok) not in set(read)
            ]
            if others and max(read) > 1.5 * max(others):
                return same[0]
            if others and max(others) > 1.5 * max(read):
                return same[-1]
    if found:
        return min(found)[1]
    if tach:
        return "rpm"
    if circular:
        return "degree"
    return None


def unit_ok(unit, units_field):
    if not units_field or all(not u for u in units_field):
        return True
    flat = units_field[0] if isinstance(units_field[0], list) else units_field
    accepted = {str(u).lower() for u in flat}
    if unit is None:
        return False
    return bool(ACCEPT.get(unit, {unit.lower()}) & accepted) or unit.lower() in accepted


def mb_right(value, unit, kw) -> bool:
    """MeasureBench's own rule (flageval-baai/MeasureBench, evaluation/measure_bench_evaluator.py):
    the answer is right when for some scale k the number is inside intervals[k] and one
    of units[k] is a substring of the answer, lower-cased and NFKC-normalised (an empty
    units[k] needs no unit). Our answer string is "<value> <unit>"."""
    import unicodedata

    if value is None:
        return False
    intervals = kw.get("intervals") or [kw.get("interval")]
    units = kw.get("units") or []
    if units and not isinstance(units[0], list):
        units = [units] * len(intervals)  # interval_matching: one flat unit list
    if not units:
        units = [[]] * len(intervals)
    ans = unicodedata.normalize("NFKC", f"{value} {unit or ''}".lower()).replace("µ", "μ")
    for (lo, hi), us in zip(intervals, units):
        if isinstance(lo, str) or not lo <= value <= hi:
            continue
        if not us or any(unicodedata.normalize("NFKC", str(u).lower()).replace("µ", "μ") in ans for u in us):
            return True
    return False


def main() -> None:
    import pyarrow.parquet as pq

    ap = argparse.ArgumentParser()
    ap.add_argument("--mb", required=True)
    ap.add_argument("--others", help="prefix of read_kind runs, e.g. runs/2026-11-24_F5")
    args = ap.parse_args()
    meta = {
        r["question_id"]: (json.loads(r["evaluator_kwargs"]), r["design"])
        for r in pq.read_table(ROOT / "data/MeasureBench/real_world.parquet", columns=["question_id", "evaluator_kwargs", "design"]).to_pylist()
    }
    rows = [json.loads(l) for l in (Path(args.mb) / "answers.jsonl").read_text().splitlines() if l.strip()]
    v_ok = vu_ok = u_only = 0
    for r in rows:
        kw = meta[r["id"]][0]
        nums = r.get("numbers_read") or []
        tach = (r.get("raw") or {}).get("multiplier") == 1000.0
        circular = bool(nums) and max(nums) >= 300 and min(nums) <= 45
        u = unit_of((r.get("raw") or {}).get("ocr") or [], r["steps"]["center"], tach=tach, circular=circular)
        good_u = unit_ok(u, kw.get("units"))
        v_ok += r["hit_rounded"]
        vu_ok += r["hit_rounded"] and good_u
        u_only += good_u
    extra = 0
    if args.others:
        for kind in ("compass", "gas_meter", "electricity_meter", "flow_meter", "water_meter"):
            p = Path(f"{args.others}-{kind}") / "answers.jsonl"
            if not p.exists():
                continue
            for l in p.read_text().splitlines():
                r = json.loads(l)
                kw, design = meta[r["id"]]
                if design != "dial" or r["value"] is None or any(isinstance(a, str) for a, _ in r["intervals"]):
                    continue
                cands = [r["value"], r["value"] % 360] if kind == "compass" else [r["value"]]
                if not any(lo <= x <= hi for lo, hi in r["intervals"] for x in cands):
                    continue
                u = "degree" if kind == "compass" else unit_of((r.get("raw") or {}).get("ocr") or [], r["steps"]["center"])
                extra += unit_ok(u, kw.get("units"))
    n = len(rows)
    print(f"546: value right {v_ok} ({v_ok / n:.1%}); unit right {u_only} ({u_only / n:.1%}); value and unit {vu_ok} ({vu_ok / n:.1%})")
    if args.others:
        print(f"711 dials, value and unit: {vu_ok + extra} ({(vu_ok + extra) / 711:.1%}) - comparable with the paper's Dial column")


if __name__ == "__main__":
    main()
