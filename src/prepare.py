"""Turn goodcoffee/Meter_Reading into train / valid / test JSONL files for the probe.

Every row gets the same question and a short numeric answer, and its image is
saved as a 512x512 RGB JPEG next to the JSONL files.

The published test split has a labelling error: 101 of its 302 rows name an
image that is really a train image. Their needle boxes match the "_ds6" image
with the same id, which no row references. This script points those rows at
that image and stops if any of them cannot be matched.

With --crop each image is first cut down to a square around the dial face
(the dataset's face_bbox plus a 12% margin), so the needle fills the frame.

usage: prepare.py [--source data/Meter_Reading] [--out data/sft] [--valid 100] [--crop]
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from PIL import Image

QUESTION = "What is the reading on this gauge? Answer with the number only."
_NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?")


def numbers(text: str) -> list[float]:
    return [float(x) for x in _NUMBER.findall(text)]


def fix_test_images(train: list[dict], test: list[dict], source: Path) -> int:
    train_files = {r["file_name"] for r in train}
    fixed = 0
    for row in test:
        if row["file_name"] not in train_files:
            continue
        twin = row["file_name"].replace("_rgba.png", "_rgba_ds6.png")
        meta = json.loads((source / twin).with_suffix(".json").read_text())
        if not any(obj.get("bbox") == row["needle_bbox"] for obj in meta):
            raise SystemExit(f"cannot match test row {row['image_id']} to {twin}")
        row["file_name"] = twin
        fixed += 1
    return fixed


def crop_box(
    face_bbox: list[float], width: int, height: int, margin: float = 0.12
) -> tuple[int, int, int, int]:
    """Square box around the dial face ([x, y, w, h]) with a margin, kept inside the image."""
    x, y, w, h = face_bbox
    side = min(max(w, h) * (1 + margin), width, height)
    left = min(max(x + w / 2 - side / 2, 0), width - side)
    top = min(max(y + h / 2 - side / 2, 0), height - side)
    return round(left), round(top), round(left + side), round(top + side)


def crop_to_dial(image: Image.Image, face_bbox: list[float], margin: float = 0.12) -> Image.Image:
    return image.crop(crop_box(face_bbox, image.width, image.height, margin))


def convert(rows: list[dict], split: str, source: Path, out: Path, crop: bool = False) -> None:
    lines = []
    for row in rows:
        value = numbers(row["measurement_answer"])[0]
        low, high = numbers(row["range_answer"])[:2]
        name = Path(row["file_name"]).stem + ".jpg"
        target = out / "images" / name
        if not target.exists():
            image = Image.open(source / row["file_name"]).convert("RGB")
            if crop:
                image = crop_to_dial(image, row["face_bbox"])
            image.resize((512, 512), Image.LANCZOS).save(target, quality=90)
        lines.append(
            json.dumps(
                {
                    "id": Path(row["file_name"]).stem,
                    "image": f"images/{name}",
                    "question": QUESTION,
                    "answer": f"{value:.2f}",
                    "value": value,
                    "low": low,
                    "high": high,
                }
            )
        )
    (out / f"{split}.jsonl").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="data/Meter_Reading")
    ap.add_argument("--out", default="data/sft")
    ap.add_argument("--valid", type=int, default=100)
    ap.add_argument("--crop", action="store_true", help="cut each image down to the dial face")
    args = ap.parse_args()
    source, out = Path(args.source), Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)

    train = json.loads((source / "train__vqa_dataset.json").read_text())
    test = json.loads((source / "test__vqa_dataset.json").read_text())
    fixed = fix_test_images(train, test, source)

    files = [r["file_name"] for r in train + test]
    assert len(files) == len(set(files)), "an image is used by more than one row"

    random.Random(0).shuffle(train)
    valid, train = train[: args.valid], train[args.valid :]
    for split, rows in (("train", train), ("valid", valid), ("test", test)):
        convert(rows, split, source, out, crop=args.crop)
    print(
        f"train {len(train)}, valid {len(valid)}, test {len(test)} "
        f"(test rows pointed at the right image: {fixed})"
    )


if __name__ == "__main__":
    main()
