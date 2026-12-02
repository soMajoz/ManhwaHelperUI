# -*- coding: utf-8 -*-
"""Dedicated 12 pt edge policy with independent Times/Verdana gates."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from experiments.binary_fine_grid_edge_holdout import load_font, predict, score


def main() -> int:
    root = Path("tmp/cooltype_glyph_grid")
    train = load_font(root, "ArialMT", "arial", 12) + load_font(root, "Georgia", "georgia", 12)
    validation = load_font(root, "TimesNewRomanPSMT", "times", 12)
    heldout = load_font(root, "Verdana", "verdana", 12)
    x = np.concatenate([row[0] for row in train])
    y = np.concatenate([row[1] for row in train])
    model = HistGradientBoostingClassifier(
        max_iter=240, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=30,
        l2_regularization=1.5, class_weight="balanced", random_state=2040,
    ).fit(x, y)
    ranked = []
    for threshold in np.linspace(0.5, 0.99, 20):
        metrics = score(predict(model, validation, float(threshold)), 0)
        ranked.append((-metrics["probe_mismatches"], metrics["binary_iou"], float(threshold), metrics))
    best = max(ranked)
    threshold = best[2]
    validation_prediction = predict(model, validation, threshold)
    heldout_prediction = predict(model, heldout, threshold)
    report = {
        "discovery_fonts": ["ArialMT", "Georgia"],
        "validation_font": "TimesNewRomanPSMT",
        "heldout_font": "Verdana",
        "font_size_pt": 12,
        "threshold": threshold,
        "validation_baseline": score(validation_prediction, 1),
        "validation_model": score(validation_prediction, 0),
        "heldout_baseline": score(heldout_prediction, 1),
        "heldout_model": score(heldout_prediction, 0),
    }
    (root / "small_size_edge_holdout.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
