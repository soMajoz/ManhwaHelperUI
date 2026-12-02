# -*- coding: utf-8 -*-
"""Train edge policy with loss concentrated on collision-relevant pixels."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from experiments.binary_fine_grid_edge_holdout import DISCOVERY, load_font, load_sparse_font, predict, score


def row_weights(row) -> np.ndarray:
    _, labels, coords, target, baseline = row
    weights = np.ones(len(labels), dtype=np.float64)
    ys, xs = coords[:, 0], coords[:, 1]
    baseline_values = baseline[ys, xs]
    weights[labels != baseline_values] += 8.0
    eroded = cv2.erode(target.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    boundary = target & ~eroded
    weights[boundary[ys, xs]] += 4.0
    target_ys, target_xs = np.nonzero(target)
    extreme = np.zeros_like(target)
    if len(target_xs):
        for angle in np.linspace(0.0, math.pi, 16, endpoint=False):
            projection = target_xs * math.cos(angle) + target_ys * math.sin(angle)
            extreme[target_ys[np.isclose(projection, projection.min())], target_xs[np.isclose(projection, projection.min())]] = True
            extreme[target_ys[np.isclose(projection, projection.max())], target_xs[np.isclose(projection, projection.max())]] = True
    weights[extreme[ys, xs]] += 12.0
    weights[(baseline & ~target)[ys, xs]] += 12.0
    return weights


def fit(rows, weighted: bool, seed: int):
    x = np.concatenate([row[0] for row in rows])
    y = np.concatenate([row[1] for row in rows])
    weights = np.concatenate([row_weights(row) for row in rows]) if weighted else None
    model = HistGradientBoostingClassifier(
        max_iter=240, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=40,
        l2_regularization=1.5, class_weight="balanced", random_state=seed,
    )
    return model.fit(x, y, sample_weight=weights)


def select_threshold(model, validations):
    ranked = []
    for threshold in np.linspace(0.5, 0.99, 20):
        metrics = {name: score(predict(model, rows, float(threshold)), 0) for name, rows in validations.items()}
        mismatch = sum(item["probe_mismatches"] for item in metrics.values())
        ranked.append((-mismatch, float(np.mean([item["binary_iou"] for item in metrics.values()])), float(threshold), metrics))
    best = max(ranked)
    return best[2], best[3]


def main() -> int:
    root = Path("tmp/cooltype_glyph_grid")
    train = sum((load_font(root, font, slug) for font, slug in DISCOVERY), [])
    train += load_sparse_font(root, "ArialMT", "arial") + load_sparse_font(root, "Georgia", "georgia")
    validations = {
        "times_full": load_font(root, "TimesNewRomanPSMT", "times"),
        "times_sparse": load_sparse_font(root, "TimesNewRomanPSMT", "times"),
        "calibri_sparse": load_sparse_font(root, "Calibri", "calibri"),
    }
    candidates = {}
    for name, weighted, seed in (("unweighted", False, 2041), ("collision_weighted", True, 2042)):
        model = fit(train, weighted, seed)
        threshold, metrics = select_threshold(model, validations)
        candidates[name] = {"model": model, "threshold": threshold, "validation": metrics}
    selected_name = min(candidates, key=lambda name: sum(item["probe_mismatches"] for item in candidates[name]["validation"].values()))
    selected = candidates[selected_name]
    heldouts = {
        "verdana_12": load_font(root, "Verdana", "verdana", 12),
        "verdana_18": load_font(root, "Verdana", "verdana", 18),
        "verdana_30": load_font(root, "Verdana", "verdana"),
        "verdana_sparse": load_sparse_font(root, "Verdana", "verdana"),
    }
    report = {
        "selected_model": selected_name,
        "selected_threshold": selected["threshold"],
        "candidate_validation": {name: {"threshold": item["threshold"], "metrics": item["validation"]} for name, item in candidates.items()},
        "heldout": {
            name: {
                "baseline": score(predict(selected["model"], rows, selected["threshold"]), 1),
                "model": score(predict(selected["model"], rows, selected["threshold"]), 0),
            }
            for name, rows in heldouts.items()
        },
    }
    (root / "collision_weighted_edge_holdout.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
