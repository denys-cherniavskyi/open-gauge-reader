"""Scale numbers with the number-map head (train_numbers.py), as one step of
the reader: the same rule that won on 546 real photos (use_numbers.py,
"recover + x1000": 18.1% right against 15.9% for scale rules v2 alone).

  1. The head marks where printed scale numbers are on the 512-px cut-out.
  2. Recognised numbers are kept if they sit within 24 px of a mark (ring up
     to 2 radii, no one-arc rule: the marks already say what is the scale).
  3. Marked places with no recognised number: a small window around the
     place is enlarged and read again with text recognition (up to 12).
  4. A printed multiplier (x10, x100, x1000) scales the reading.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

from PIL import Image
from scale_reader import _NUMBER, numbers_v2, run_ocr
from train_numbers import peaks

MULT = re.compile(r"(?:[x×X](10{1,3})(?!\d))|(?:(10{1,3})[x×])")
NEAR = 24.0  # px of the 512-px cut-out (1.5 grid cells)


def multiplier(texts) -> float:
    for t in texts:
        m = MULT.search(t["text"].replace(" ", ""))
        if m:
            return float(m.group(1) or m.group(2))
    return 1.0


def scale_numbers(crop: Image.Image, texts, center, radius, prob, tmp: Path, max_windows: int = 12):
    """Numbers of the scale as (value, x, y, confidence) from the recognised
    texts and the head's map `prob` (32x32, after sigmoid), plus the marks
    and how many windows were read again."""
    marks = peaks(prob)
    near = lambda x, y: any(math.dist((x, y), (a, b)) <= NEAR for a, b, _ in marks)  # noqa: E731
    kept = [n for n in numbers_v2(texts, center, radius, outer=2.0, one_arc=False) if near(n[1], n[2])]
    empty = [(a, b) for a, b, _ in marks if not any(math.dist((a, b), (n[1], n[2])) <= NEAR for n in kept)]
    jobs = []
    for k, (a, b) in enumerate(empty[:max_windows]):
        win = crop.crop((int(a - 40), int(b - 28), int(a + 40), int(b + 28))).resize((240, 168), Image.LANCZOS)
        path = tmp / f"mark{k}.jpg"
        win.save(path, quality=95)
        jobs.append(((a, b), path))
    extra = []
    if jobs:
        got = run_ocr([p for _, p in jobs])
        for (a, b), p in jobs:
            vals = [float(tok.replace(",", ".")) for t in got[str(p)] for tok in t["text"].split()
                    if _NUMBER.match(tok) and len(tok.lstrip("-+")) <= 4]
            if len(vals) == 1:
                extra.append((vals[0], a, b, 0.0))
    numbers = kept + [e for e in extra if e[0] not in {n[0] for n in kept}]
    return numbers, marks, len(jobs)
