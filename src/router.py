"""The router: should the reader trust its own answer?

Learns, from the self-check signals the full reader stores with every answer
(full_pipeline.py "signals"), the chance that the reading is within 2% of the
scale. Then the reader can answer on its own only when that chance is high and
hand the rest to a fallback (a heavier path, or "can't read, please check").

Model: logistic regression on standardized signals (numpy, no extra packages).
Honest evaluation: 5-fold cross-validation over frames none of the heads were
trained on (the validation and test splits), so every score comes from a
router that did not see that frame.

Output: how well the score separates right from wrong (AUC), and the curve
"share of frames answered alone -> accuracy on them", next to the same curve
for each single signal.

usage: router.py --runs runs/<pipeline on valid> runs/<pipeline on test> --out runs/<name>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

FEATURES = [
    "agree_center", "agree_tip", "agree_min_end", "pivot_off_middle", "radius_off",
    "numbers_found", "numbers_kept", "ocr_confidence", "outside_span_deg", "spacing_spread", "fallback",
]
COVERAGES = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)


def load_rows(runs: list[str]) -> list[dict]:
    rows = []
    for run in runs:
        rows += [json.loads(l) for l in (Path(run) / "answers.jsonl").read_text().splitlines() if l.strip()]
    return rows


def matrix(rows: list[dict], radius: float | None = None) -> np.ndarray:
    if radius is None:
        radius = float(np.median([r["signals"]["radius_share"] for r in rows]))
    out = []
    for r in rows:
        s = dict(r["signals"])
        s["radius_off"] = abs(s["radius_share"] - radius) / radius
        s["fallback"] = float(s.get("fallback", False))
        for k in ("numbers_found", "numbers_kept", "ocr_confidence", "outside_span_deg", "spacing_spread"):
            s.setdefault(k, 0.0)
        out.append([float(s[k]) for k in FEATURES])
    return np.array(out)


def fit(x: np.ndarray, y: np.ndarray, l2: float = 1e-2, steps: int = 3000, lr: float = 0.1):
    mu, sd = x.mean(0), x.std(0) + 1e-9
    z = (x - mu) / sd
    w, b = np.zeros(z.shape[1]), 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(z @ w + b)))
        g = p - y
        w -= lr * (z.T @ g / len(y) + l2 * w)
        b -= lr * g.mean()
    predict = lambda xx: 1 / (1 + np.exp(-(((xx - mu) / sd) @ w + b)))  # noqa: E731
    predict.params = {"features": FEATURES, "mean": mu.tolist(), "std": sd.tolist(), "weights": w.tolist(), "bias": float(b)}
    return predict, dict(zip(FEATURES, w.round(3).tolist()))


def auc(score: np.ndarray, y: np.ndarray) -> float:
    pos, neg = score[y == 1], score[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    wins = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(wins / (len(pos) * len(neg)))


def curve(score: np.ndarray, ok2: np.ndarray, ok5: np.ndarray) -> list[dict]:
    order = np.argsort(-score)
    out = []
    for c in COVERAGES:
        k = max(1, int(round(c * len(score))))
        pick = order[:k]
        out.append({"answered_alone": c, "within_2pct": round(float(ok2[pick].mean()), 3), "within_5pct": round(float(ok5[pick].mean()), 3)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    rows = load_rows(args.runs)
    x = matrix(rows)
    err = np.array([r["error"] if r["error"] is not None else 9.0 for r in rows])
    ok2, ok5 = (err <= 0.02).astype(float), (err <= 0.05).astype(float)

    folds = np.random.default_rng(0).permutation(len(rows)) % args.folds
    score = np.zeros(len(rows))
    for k in range(args.folds):
        train, test = folds != k, folds == k
        predict, _ = fit(x[train], ok2[train])
        score[test] = predict(x[test])
    final, weights = fit(x, ok2)
    # Score thresholds that give each share of frames answered alone, from the
    # cross-validated scores, for the reader to choose a policy.
    order = np.sort(score)[::-1]
    thresholds = {str(c): round(float(order[max(1, int(round(c * len(score)))) - 1]), 4) for c in COVERAGES}

    single = {}
    for i, name in enumerate(FEATURES):
        s = x[:, i]
        # Use each signal in its better direction, chosen on the data itself (optimistic).
        a = auc(s, ok2)
        single[name] = round(max(a, 1 - a), 3)

    summary = {
        "what": "router: logistic regression on the reader's self-check signals, 5-fold cross-validated",
        "frames": len(rows),
        "within_2pct_without_router": round(float(ok2.mean()), 3),
        "router_auc": round(auc(score, ok2), 3),
        "single_signal_auc_best_direction": dict(sorted(single.items(), key=lambda kv: -kv[1])),
        "curve": curve(score, ok2, ok5),
        "weights_on_all_frames": weights,
        "score_threshold_for_share_answered_alone": thresholds,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    radius_median = float(np.median([r["signals"]["radius_share"] for r in rows]))
    (out / "router.json").write_text(json.dumps({**final.params, "radius_share_median": radius_median, "thresholds": thresholds}, indent=2) + "\n")
    with (out / "scores.jsonl").open("w") as f:
        for r, s in zip(rows, score):
            f.write(json.dumps({"id": r["id"], "score": round(float(s), 4), "error": r["error"]}) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
