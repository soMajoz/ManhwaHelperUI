# -*- coding: utf-8 -*-
"""Select a general or size-augmented edge model using Times-only validation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from experiments.binary_fine_grid_edge_holdout import DISCOVERY, load_font, predict, score


def fit(rows, seed: int):
    x = np.concatenate([row[0] for row in rows])
    y = np.concatenate([row[1] for row in rows])
    return HistGradientBoostingClassifier(
        max_iter=240, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=40,
        l2_regularization=1.5, class_weight="balanced", random_state=seed,
    ).fit(x, y)


def select_threshold(model, validations) -> tuple[float, dict]:
    ranked = []
    for threshold in np.linspace(0.5, 0.99, 20):
        metrics = [score(predict(model, rows, float(threshold)), 0) for rows in validations]
        mismatches = sum(item["probe_mismatches"] for item in metrics)
        mean_iou = float(np.mean([item["binary_iou"] for item in metrics]))
        ranked.append((-mismatches, mean_iou, float(threshold), metrics))
    best = max(ranked)
    return best[2], {"total_mismatches": -best[0], "mean_iou": best[1], "per_size": best[3]}


def main() -> int:
    root = Path("tmp/cooltype_glyph_grid")
    base_train = sum((load_font(root, font, slug) for font, slug in DISCOVERY), [])
    arial_12 = load_font(root, "ArialMT", "arial", 12)
    validations = [load_font(root, "TimesNewRomanPSMT", "times"), load_font(root, "TimesNewRomanPSMT", "times", 12)]
    candidates = {}
    for name, rows, seed in (("general_30pt", base_train, 2036), ("augmented_arial12", base_train + arial_12, 2037)):
        model = fit(rows, seed)
        threshold, validation = select_threshold(model, validations)
        candidates[name] = {"model": model, "threshold": threshold, "validation": validation}
    selected_name = min(candidates, key=lambda name: (
        candidates[name]["validation"]["total_mismatches"],
        -candidates[name]["validation"]["mean_iou"],
    ))
    selected = candidates[selected_name]
    heldouts = {
        "12pt": load_font(root, "Verdana", "verdana", 12),
        "18pt": load_font(root, "Verdana", "verdana", 18),
        "30pt": load_font(root, "Verdana", "verdana"),
    }
    report = {
        "validation_font": "TimesNewRomanPSMT",
        "heldout_font": "Verdana",
        "selected_model": selected_name,
        "selected_threshold": selected["threshold"],
        "candidate_validation": {name: {"threshold": item["threshold"], **item["validation"]} for name, item in candidates.items()},
        "heldout": {
            size: {
                "baseline": score(predict(selected["model"], rows, selected["threshold"]), 1),
                "model": score(predict(selected["model"], rows, selected["threshold"]), 0),
            }
            for size, rows in heldouts.items()
        },
    }
    (root / "size_profile_selection_holdout.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
