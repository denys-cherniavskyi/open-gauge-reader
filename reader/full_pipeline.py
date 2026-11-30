"""The whole reader, camera frame in, number out, with nothing from the answer key.

  step 0  find the dial in the frame            (find_dial.py head)
  crop    cut a square around it, as prepare.py does
  steps 2-3  find centre, needle tip, low tick end  (4-point head)
             and where the printed numbers are      (7-point head)
  step 1  --scale ocr (default): every printed number from the built-in text
          recognition, sorted, read against the needle (scale_reader.py);
          if fewer than two numbers are found, falls back to the vlm path
          --scale vlm: three printed numbers from small crops with SmolVLM-256M,
          sign of the lowest from the second (read_scale.py), then
  step 4  geometry: where the needle is between the tick ends
          (upper end mirrored from the lower one)

One SmolVLM-256M is loaded once: its vision encoder feeds the three small
heads, and the whole model reads the printed numbers. Every step is timed,
so the per-frame cost on this Mac is visible step by step.

usage: full_pipeline.py --dial runs/<find_dial run> --points4 runs/<4-point run>
                        --points7 runs/<7-point run> --out runs/<name> [--limit N]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np
from geometry import read_value
from metric import relative_error, summarize
from PIL import Image
from geometry import crop_box
from head_math import scale_checks, self_checks  # noqa: F401 (moved; kept importable from here)
from read_scale import BOX, QUESTION, choose_low, first_number
from scale_reader import numbers_v2, numbers_with_confidence, read_v2, run_ocr
from scale_reader import read as read_by_numbers

if importlib.util.find_spec("mlx"):  # the heads and the language model need MLX; without it (the Linux CI) the module still imports
    import mlx.core as mx
    from keypoints import Head, mirror
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    from find_dial_center import CenterSize, to_corners


def encode(vision, image: Image.Image) -> mx.array:
    x = np.asarray(image.convert("RGB").resize((512, 512)), dtype=np.float32)
    pooled, _, _ = vision(mx.array((x / 255.0 - 0.5) / 0.5)[None].astype(mx.bfloat16))
    return pooled.astype(mx.float16)  # [1, 1024, 768]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/SmolVLM-256M-Instruct-bf16")
    ap.add_argument("--dial", required=True)
    ap.add_argument("--points4", required=True)
    ap.add_argument("--points7", required=True)
    ap.add_argument("--data", default="data/sft/test.jsonl")
    ap.add_argument("--source", default="data/Meter_Reading/data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--scale", choices=("ocr", "vlm"), default="ocr")
    ap.add_argument("--scale-rules", choices=("v1", "v2"), default="v2")
    ap.add_argument("--dial-kind", choices=("corners", "center"), default="center",
                    help="step 0 head: two box corners (find_dial.py) or centre + size (find_dial_center.py)")
    args = ap.parse_args()

    rows = [json.loads(l) for l in Path(args.data).read_text().splitlines() if l.strip()]
    if args.limit:
        rows = rows[: args.limit]
    source, out = Path(args.source), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    model, processor = load(args.model)
    vision = model.vision_model
    dial_head = CenterSize() if args.dial_kind == "center" else Head(points=2)
    head4, head7 = Head(points=4), Head(points=7)
    # A head is given as its file, or as a run folder holding head.safetensors.
    for head, where in ((dial_head, args.dial), (head4, args.points4), (head7, args.points7)):
        where = Path(where)
        head.load_weights(str(where if where.is_file() else where / "head.safetensors"))
    prompt = apply_chat_template(processor, model.config, QUESTION, num_images=1)
    tmp = Path(tempfile.mkdtemp()) / "label.png"

    def read_number(image: Image.Image, xy) -> tuple[str, float | None]:
        x, y = xy
        image.crop((int(x - BOX / 2), int(y - BOX / 2), int(x + BOX / 2), int(y + BOX / 2))).resize((256, 256), Image.LANCZOS).save(tmp)
        text = generate(model, processor, prompt, image=[str(tmp)], max_tokens=8, temperature=0.0, verbose=False).text.strip()
        return text, first_number(text)

    results, times = [], {k: [] for k in ("find_dial", "points", "read_scale", "geometry", "total")}
    with (out / "answers.jsonl").open("w") as f:
        for n, row in enumerate(rows, 1):
            t0 = time.time()
            frame = Image.open(source / f"{row['id']}.png").convert("RGB")
            dial_out = np.array(dial_head(encode(vision, frame)))[0]
            (x0, y0), (x1, y1) = to_corners(dial_out) if args.dial_kind == "center" else dial_out
            w, h = frame.size
            box = crop_box([x0 * w, y0 * h, (x1 - x0) * w, (y1 - y0) * h], w, h)
            crop = frame.crop(box).resize((512, 512), Image.LANCZOS)
            t1 = time.time()
            feats = encode(vision, crop)
            p4 = np.array(head4(feats))[0] * 512
            p7 = np.array(head7(feats))[0] * 512
            t2 = time.time()
            center, tip, min_end = tuple(p4[2]), tuple(p4[3]), tuple(p4[1])
            value, path, reads = None, None, []
            radius = float(np.hypot(min_end[0] - center[0], min_end[1] - center[1]))
            signals = self_checks(p4, p7, radius)
            if args.scale == "ocr":
                crop_path = tmp.with_name("crop.jpg")
                crop.save(crop_path, quality=92)
                texts = run_ocr([crop_path])[str(crop_path)]
                found_c = numbers_v2(texts, center, radius) if args.scale_rules == "v2" else numbers_with_confidence(texts, center, radius)
                found = [(v, x, y) for v, x, y, _ in found_c]
                reads = [v for v, _, _ in found]
                value = (read_v2 if args.scale_rules == "v2" else read_by_numbers)(center, tip, found)
                signals.update(scale_checks(found_c, center, tip))
                path = "ocr"
            t3 = time.time()
            if value is None:
                label_min, label_second = tuple(p7[4]), tuple(p7[5])
                label_max = (2 * p7[2][0] - p7[4][0], p7[4][1])
                vlm = [read_number(crop, xy) for xy in (label_min, label_second, label_max)]
                reads = reads or [r[0] for r in vlm]
                if vlm[0][1] is not None and vlm[2][1] is not None:
                    high = vlm[2][1]
                    low = choose_low(abs(vlm[0][1]), vlm[1][1], high)
                    value = read_value(center, tip, min_end, mirror(center, min_end), low, high)
                path = "vlm" if args.scale == "vlm" else "ocr->vlm fallback"
                t3 = time.time()
            t4 = time.time()
            for key, a, b in (("find_dial", t0, t1), ("points", t1, t2), ("read_scale", t2, t3), ("geometry", t3, t4), ("total", t0, t4)):
                times[key].append(b - a)
            error = relative_error(value, row["value"], row["low"], row["high"]) if value is not None else None
            item = {"id": row["id"], "true": row["value"], "pred": None if value is None else round(value, 4), "error": error,
                    "scale_path": path, "numbers_read": reads, "box": list(box), "seconds": round(t4 - t0, 2),
                    "signals": {**signals, "fallback": path != "ocr"}}
            results.append(item)
            f.write(json.dumps(item) + "\n")
            f.flush()
            if n % 25 == 0 or n == len(rows):
                s = summarize(results)
                print(f"{n}/{len(rows)}  within 2%: {s['within_2pct']:.1%}  within 5%: {s['within_5pct']:.1%}  "
                      f"median error: {s['median_error']}  last {item['pred']} (true {row['value']:.2f})  {item['seconds']} s/frame", flush=True)

    summary = {
        "what": "full reader: find dial, find points, read scale, geometry; nothing from the answer key",
        "scale": args.scale,
        **summarize(results),
        "scale_paths": {p: sum(1 for r in results if r["scale_path"] == p) for p in sorted({r["scale_path"] for r in results})},
        "seconds_per_frame_median": {k: round(statistics.median(v), 3) for k, v in times.items()},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
