# -*- coding: utf-8 -*-
"""Serif edge expert with Cambria/Garamond kept as immutable holdouts."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from experiments.binary_fine_grid_edge_holdout import load_font, load_sparse_font, predict, score


def main() -> int:
    root = Path("tmp/cooltype_glyph_grid")
    user_fonts = Path.home() / "AppData" / "Local" / "Microsoft" / "Windows" / "Fonts"
    cambria_regular = str(user_fonts / "cambria.ttc")
    discovery = load_font(root, "Georgia", "georgia")
    discovery += load_sparse_font(root, "Georgia", "georgia")
    validation = load_font(root, "TimesNewRomanPSMT", "times")
    validation_sparse = load_sparse_font(root, "TimesNewRomanPSMT", "times")
    holdouts = {
        "cambria_sparse": load_sparse_font(root, "Cambria", "cambria", "photoshop_cambria.png", cambria_regular),
        "garamond_sparse": load_sparse_font(root, "Garamond", "garamond", "photoshop_garamond.png"),
    }
    x = np.concatenate([row[0] for row in discovery])
    y = np.concatenate([row[1] for row in discovery])
    model = HistGradientBoostingClassifier(
        max_iter=240, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=30,
        l2_regularization=1.5, class_weight="balanced", random_state=2090,
    ).fit(x, y)
    ranked = []
    for threshold in np.linspace(0.5, 0.99, 40):
        full = score(predict(model, validation, float(threshold)), 0)
        sparse = score(predict(model, validation_sparse, float(threshold)), 0)
        ranked.append((-(full["probe_mismatches"] + sparse["probe_mismatches"]),
                       (full["binary_iou"] + sparse["binary_iou"]) / 2, float(threshold)))
    threshold = max(ranked)[2]
    report = {
        "expert": "serif",
        "discovery_fonts": ["Georgia"],
        "validation_fonts": ["TimesNewRomanPSMT"],
        "holdout_fonts": ["Cambria", "Garamond"],
        "holdout_font_paths": {"Cambria": cambria_regular},
        "gate_decision": "candidate_only_not_routed",
        "gate_reason": "improves validation/holdouts but Garamond and Cambria remain far below 100% collision parity",
        "threshold": threshold,
        "validation": {},
        "holdouts": {},
    }
    for name, rows in {"times_full": validation, "times_sparse": validation_sparse}.items():
        prediction = predict(model, rows, threshold)
        report["validation"][name] = {"baseline": score(prediction, 1), "model": score(prediction, 0)}
    for name, rows in holdouts.items():
        prediction = predict(model, rows, threshold)
        report["holdouts"][name] = {"baseline": score(prediction, 1), "model": score(prediction, 0)}
    output = root / "serif_expert_holdout.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
