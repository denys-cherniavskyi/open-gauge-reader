"""Gauge kind from the picture alone: in use there is no question that names the
instrument, so the answer must come from the image.

A tachometer printed 0-8 means thousands of rpm; when the "x1000" text is not
read, the kind of gauge tells it. Head: logistic regression on the frozen
SigLIP features of the dial cut-out (mean and max over the 32x32 grid),
learnt only on the open photos (Commons, Openverse) with weak labels from
their titles and search words ("tachometer", "rev counter", "rpm" ...).
MeasureBench is used only to check: how well the head finds its
tachometers, and what the x1000 rule then does to the answers.

The threshold is chosen on the open photos (cross-validated precision), not
on MeasureBench.

usage: kind_head.py --open-run <reader run over the open photos> --out <folder> [--mb-run <MeasureBench run, to check only>]
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "reader"))  # the reader's modules

import argparse
import importlib.util
import json
import re
from pathlib import Path

import numpy as np
from full_pipeline import encode
from PIL import Image
from metric import hit, rounded

if importlib.util.find_spec("mlx"):  # the encoder's features need MLX; without it (the Linux CI) the fit and the scores still import
    import mlx.core as mx
    from mlx_vlm import load

ROOT = Path(__file__).resolve().parent.parent
TACH = re.compile(r"tacho|rev counter|drehzahl|\brpm\b|r/min|tachometer")


def feature(vision, img):
    f = encode(vision, img)[0].astype(mx.float32)  # [1024, 768]
    return np.concatenate([np.array(f.mean(0)), np.array(f.max(0))])


def crop(path, box):
    img = Image.open(path).convert("RGB")
    x0, y0, x1, y1 = box
    return img.crop((x0, y0, x1, y1)).resize((512, 512), Image.LANCZOS)


def fit(x, y, l2=1e-2, steps=400, lr=0.5):
    mu, sd = x.mean(0), x.std(0) + 1e-6
    z = (x - mu) / sd
    w = np.zeros(z.shape[1])
    b = 0.0
    pos = max(1, y.sum())
    cw = np.where(y == 1, len(y) / (2 * pos), len(y) / (2 * max(1, len(y) - pos)))
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(z @ w + b)))
        g = (p - y) * cw
        w -= lr * (z.T @ g / len(y) + l2 * w)
        b -= lr * g.mean()
    f = lambda xx: 1 / (1 + np.exp(-(((xx - mu) / sd) @ w + b)))  # noqa: E731
    f.params = {"mu": mu.tolist(), "sd": sd.tolist(), "w": w.tolist(), "b": float(b)}
    return f


def auc(s, y):
    o = np.argsort(s)
    r = np.empty(len(s))
    r[o] = np.arange(1, len(s) + 1)
    p = y.sum()
    return float((r[y == 1].sum() - p * (p + 1) / 2) / max(1, p * (len(y) - p)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--open-run", required=True, help="a reader run over the open photos (answers.jsonl)")
    ap.add_argument("--mb-run", help="a MeasureBench run (eval_measurebench.py), only to check the head; the weights do not depend on it")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    found = {json.loads(l)["id"]: json.loads(l) for l in (ROOT / "data/labeling/found.jsonl").read_text().splitlines() if l.strip()}
    labels = json.loads((ROOT / "data/labeling/labels.json").read_text())
    near = {h["id"] for h in json.loads((ROOT / "data/labeling/near_measurebench.json").read_text())}
    open_rows = [json.loads(l) for l in (Path(args.open_run) / "answers.jsonl").read_text().splitlines() if l.strip()]
    open_rows = [r for r in open_rows if r["id"] in found and r["id"] not in near
                 and not ((labels.get(r["id"]) or {}).get("flags") or {}).get("not_single")]
    mb_rows = [json.loads(l) for l in (Path(args.mb_run) / "answers.jsonl").read_text().splitlines() if l.strip()] if args.mb_run else []
    model, _ = load("mlx-community/SmolVLM-256M-Instruct-bf16")
    vision = model.vision_model
    xo = np.stack([feature(vision, crop(ROOT / r["frame"], r["steps"]["dial_box"])) for r in open_rows])
    yo = np.array([1.0 if TACH.search((found[r["id"]].get("title", "") + " " + (found[r["id"]].get("query") or "")).lower()) else 0.0
                   for r in open_rows])
    xm = np.stack([feature(vision, crop(ROOT / "data/MeasureBench/images" / f"{r['id']}.png", r["steps"]["dial_box"])) for r in mb_rows]) if mb_rows else None
    ym = np.array([1.0 if r["kind"] == "tachometer" else 0.0 for r in mb_rows])
    print(f"open photos {len(yo)} ({int(yo.sum())} tachometers by title); MeasureBench {len(ym)} ({int(ym.sum())} tachometers)", flush=True)
    # cross-validated scores on the open photos -> threshold for precision >= 0.8
    folds = np.arange(len(yo)) % 5
    cv = np.zeros(len(yo))
    for k in range(5):
        cv[folds == k] = fit(xo[folds != k], yo[folds != k])(xo[folds == k])
    thr = 0.5
    for t in np.linspace(0.3, 0.99, 70):
        sel = cv >= t
        if sel.sum() >= 5 and yo[sel].mean() >= 0.8:
            thr = float(t)
            break
    predict = fit(xo, yo)
    (out / "tachometer.json").write_text(json.dumps({**predict.params, "threshold": 0.5,
        "features": "mean and max of the SigLIP grid of the 512 dial cut-out"}) + "\n")
    res = {"open_cv_auc": round(auc(cv, yo), 3), "threshold_from_open": round(thr, 3)}
    if not mb_rows:
        (out / "summary.json").write_text(json.dumps(res, indent=2) + "\n")
        print(json.dumps(res, indent=2))
        return
    pm = predict(xm)
    sel = pm >= thr
    res.update({
           "mb_auc": round(auc(pm, ym), 3), "mb_flagged": int(sel.sum()),
           "mb_flagged_tachometers": int((sel & (ym == 1)).sum()), "mb_tachometers": int(ym.sum())})
    # the x1000 rule with the head instead of the question
    before = after = fixed = broke = 0
    for r, p in zip(mb_rows, pm):
        v, nums = r["value"], list(r["numbers_read"])
        m = (r.get("raw") or {}).get("multiplier") or 1.0
        old = hit(rounded(v, nums) if v is not None else None, r["intervals"])
        if v is not None and p >= thr and m == 1.0 and nums and max(nums) <= 12:
            v, nums = v * 1000, [a * 1000 for a in nums]
        new = hit(rounded(v, nums) if v is not None else None, r["intervals"])
        before += old
        after += new
        fixed += new and not old
        broke += old and not new
    res.update({"mb_right_before": round(before / len(mb_rows), 4), "mb_right_after": round(after / len(mb_rows), 4), "fixed": fixed, "broke": broke})
    (out / "summary.json").write_text(json.dumps(res, indent=2) + "\n")
    np.save(out / "mb_tach_prob.npy", pm)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
