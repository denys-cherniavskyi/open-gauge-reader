"""Step 1 of the decomposed reader: read the scale's range from three printed numbers.

The keypoint head (keypoints.py, 7 points) says where the lowest, the second
and the highest printed numbers are. A small square around each one is cut
from the cropped dial, enlarged, and SmolVLM-256M is asked for the number in
it. Small crops are read far better than the whole dial.

The model drops minus signs ("-1" comes back as "1"). The printed numbers are
evenly spaced, so the second one fixes the sign of the first: on a -1..6 scale
the second number is 0.75 (printed 0.8); with +1 it would be 2.25. The sign
whose predicted second number is closer, in absolute value, to what was read
wins.

usage: read_scale.py --points runs/<keypoints run> --out runs/<name> [--data data/sft-crop/test.jsonl]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import tempfile
import time
from pathlib import Path

from PIL import Image

if importlib.util.find_spec("mlx"):  # the language model needs MLX; without it (the Linux CI) the number rules still import
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template

QUESTION = "What number is written in this image? Answer with the number only."
_NUMBER = re.compile(r"[-+−]?\d+(?:[.,]\d+)?")
BOX = 64  # side of the square cut around a printed number, in px of the 512 crop


def first_number(text: str) -> float | None:
    found = _NUMBER.findall(text.replace("−", "-"))
    return float(found[0].replace(",", ".")) if found else None


def choose_low(low_abs: float, second: float | None, high: float) -> float:
    """Pick +low_abs or -low_abs using the second printed number."""
    if second is None:
        return low_abs if low_abs < high else -low_abs
    best, best_gap = None, float("inf")
    for low in {low_abs, -low_abs}:
        if low >= high:
            continue
        predicted = low + (high - low) / 4  # five numbers, evenly spaced
        gap = abs(abs(predicted) - abs(second))
        if gap < best_gap:
            best, best_gap = low, gap
    return best if best is not None else -low_abs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/SmolVLM-256M-Instruct-bf16")
    ap.add_argument("--points", required=True)
    ap.add_argument("--data", default="data/sft-crop/test.jsonl")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    data = Path(args.data)
    rows = [json.loads(l) for l in data.read_text().splitlines() if l.strip()]
    points = {json.loads(l)["id"]: json.loads(l)["points_px"] for l in (Path(args.points) / "answers.jsonl").read_text().splitlines()}
    model, processor = load(args.model)
    prompt = apply_chat_template(processor, model.config, QUESTION, num_images=1)
    tmp = Path(tempfile.mkdtemp()) / "label.png"

    def read_at(image: Image.Image, xy) -> tuple[str, float | None]:
        x, y = xy
        box = (int(x - BOX / 2), int(y - BOX / 2), int(x + BOX / 2), int(y + BOX / 2))
        image.crop(box).resize((256, 256), Image.LANCZOS).save(tmp)
        text = generate(model, processor, prompt, image=[str(tmp)], max_tokens=8, temperature=0.0, verbose=False).text.strip()
        return text, first_number(text)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    both = low_ok = high_ok = 0
    start = time.time()
    with (out / "answers.jsonl").open("w") as f:
        for n, row in enumerate(rows, 1):
            p = points[row["id"]]
            image = Image.open(data.parent / row["image"]).convert("RGB")
            t_low, v_low = read_at(image, p[4])
            t_second, v_second = read_at(image, p[5])
            # The head finds the high-end number poorly (median miss ~21 px of 512, against
            # ~2.5 px for the low end), so take its mirror image across the dial's
            # vertical, as for the tick ends.
            high_xy = (2 * p[2][0] - p[4][0], p[4][1])
            t_high, v_high = read_at(image, high_xy)
            low = high = None
            if v_low is not None and v_high is not None:
                high = v_high
                low = choose_low(abs(v_low), v_second, high)
            lo = low is not None and abs(low - row["low"]) < 0.05
            hi = high is not None and abs(high - row["high"]) < 0.05
            low_ok += lo
            high_ok += hi
            both += lo and hi
            f.write(json.dumps({"id": row["id"], "true": [row["low"], row["high"]], "read": [t_low, t_second, t_high],
                                "range": [low, high] if low is not None else None, "low_ok": lo, "high_ok": hi}) + "\n")
            f.flush()
            if n % 25 == 0 or n == len(rows):
                print(
                    f"{n}/{len(rows)}  both ends right: {both / n:.1%}  low: {low_ok / n:.1%}  high: {high_ok / n:.1%}  "
                    f"last read {t_low!r} {t_second!r} {t_high!r} -> {low}, {high} (true {row['low']:g}, {row['high']:g})  {time.time() - start:.0f} s",
                    flush=True,
                )
    summary = {
        "what": "step 1: three printed numbers read from small crops at predicted positions, sign from the second",
        "n": len(rows),
        "both_ends_right": round(both / len(rows), 4),
        "low_right": round(low_ok / len(rows), 4),
        "high_right": round(high_ok / len(rows), 4),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
