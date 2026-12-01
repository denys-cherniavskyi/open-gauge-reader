"""Open Analog Gauge Keypoints (the Hugging Face dataset) to the labelling page's own format, the one
the training scripts read: data/labeling/{labels.json, found.jsonl, images/}.

- labels.json: the person's labels of round 1 (pivot, tip, both scale ends, dial box, flags), the
  ones the 4-point head learnt from (train_heads.py --sources ... hand). Photos of rounds 2-3 get
  only their flags, with a status the trainers skip, so `hand` stays round 1 as in the release.
- found.jsonl: every photo with its title, licence and source; `query` is the instrument kind
  (rounds 2-3), which kind_head.py reads with the title for its weak "tachometer" labels.
- images/: the photos, copied.
- near_measurebench.json: empty, because the dataset already leaves out photos that look like a
  MeasureBench picture.

usage: dataset_to_labeling.py [--dataset data/open-gauge-keypoints] [--out data/labeling]
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "reader"))  # the reader's modules

import argparse
import json
import shutil
from pathlib import Path


def label_of(row: dict) -> dict:
    points = {k: row[f] for k, f in (("center", "pivot_xy"), ("tip", "needle_tip_xy"),
                                     ("min_end", "scale_start_xy"), ("max_end", "scale_end_xy")) if row.get(f)}
    return {
        "status": "approved" if row["round"] == 1 else f"round{row['round']}",
        "points": points, "box": row.get("dial_box_xyxy"),
        "low": row.get("scale_low"), "high": row.get("scale_high"), "reading": row.get("reading"),
        # v1.2: several_instruments is null where round 1's one flag ("more than one needle, or not a needle gauge") is
        # set; the trainers skip those photos, as they do with the labels they came from
        "flags": {"not_single": row["several_instruments"] is not False, "two_scales": row["two_scales"],
                  "two_pointers": row["second_pointer"], "unclear": row["hard_to_see"]},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data/open-gauge-keypoints", help="a local copy of the dataset (labels.jsonl, images/)")
    ap.add_argument("--out", default="data/labeling")
    args = ap.parse_args()
    src, out = Path(args.dataset), Path(args.out)
    rows = [json.loads(l) for l in (src / "labels.jsonl").read_text().splitlines() if l.strip()]
    (out / "images").mkdir(parents=True, exist_ok=True)
    labels, found = {}, []
    for r in rows:
        if r["round"] == 1 and r["labeler"] != "human":
            raise SystemExit(f"{r['id']}: round 1 should be labelled by a person")
        labels[r["id"]] = label_of(r)
        found.append({"id": r["id"], "title": r.get("title") or "", "license": r.get("license"), "author": r.get("author"),
                      "page": r.get("source_page"), "source": r.get("source"), "query": r.get("kind") or ""})
        shutil.copy(src / r["file_name"], out / "images" / f"{r['id']}.jpg")
    (out / "labels.json").write_text(json.dumps(labels, indent=1) + "\n")
    (out / "found.jsonl").write_text("".join(json.dumps(f, ensure_ascii=False) + "\n" for f in found))
    (out / "near_measurebench.json").write_text("[]\n")
    hand = sum(1 for v in labels.values() if v["status"] == "approved")
    print(f"{len(rows)} photos -> {out} ({hand} with the person's round-1 labels)")


if __name__ == "__main__":
    main()
