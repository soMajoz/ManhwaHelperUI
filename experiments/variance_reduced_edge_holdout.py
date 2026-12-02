# -*- coding: utf-8 -*-
"""Reduce edge-policy variance by averaging three independently fitted models."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from experiments.binary_fine_grid_edge_holdout import DISCOVERY, load_font, load_sparse_font, score


def fit(rows, seed: int):
    x = np.concatenate([row[0] for row in rows])
    y = np.concatenate([row[1] for row in rows])
    return HistGradientBoostingClassifier(
        max_iter=240, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=40,
        l2_regularization=1.5, class_weight="balanced", random_state=seed,
    ).fit(x, y)


def cache(models, rows):
    output = []
    for features, _, coords, target, baseline in rows:
        probability = np.mean([model.predict_proba(features)[:, 1] for model in models], axis=0)
        output.append((target, baseline, coords, probability))
    return output


def predict(rows, threshold: float):
    output = []
    for target, baseline, coords, probability in rows:
        candidate = np.zeros_like(target)
        selected = coords[probability >= threshold]
        candidate[selected[:, 0], selected[:, 1]] = True
        output.append((target, candidate, baseline))
    return output


def main() -> int:
    root = Path("tmp/cooltype_glyph_grid")
    train = sum((load_font(root, font, slug) for font, slug in DISCOVERY), [])
    train += load_sparse_font(root, "ArialMT", "arial") + load_sparse_font(root, "Georgia", "georgia")
    models = [fit(train, seed) for seed in (2035, 2041, 2043)]
    validation_rows = {
        "times_full": load_font(root, "TimesNewRomanPSMT", "times"),
        "times_sparse": load_sparse_font(root, "TimesNewRomanPSMT", "times"),
        "calibri_sparse": load_sparse_font(root, "Calibri", "calibri"),
    }
    candidates = {f"seed_{seed}": [model] for seed, model in zip((2035, 2041, 2043), models)}
    candidates["ensemble"] = models
    candidate_results = {}
    for candidate_name, candidate_models in candidates.items():
        validations = {name: cache(candidate_models, rows) for name, rows in validation_rows.items()}
        ranked = []
        for threshold in np.linspace(0.7, 0.99, 30):
            metrics = {name: score(predict(rows, float(threshold)), 0) for name, rows in validations.items()}
            mismatches = sum(item["probe_mismatches"] for item in metrics.values())
            ranked.append((-mismatches, float(np.mean([item["binary_iou"] for item in metrics.values()])), float(threshold), metrics))
        best = max(ranked)
        candidate_results[candidate_name] = {"models": candidate_models, "threshold": best[2], "validation": best[3], "mismatches": -best[0]}
    selected_name = min(candidate_results, key=lambda name: candidate_results[name]["mismatches"])
    selected = candidate_results[selected_name]
    threshold, validation = selected["threshold"], selected["validation"]
    heldouts = {
        "verdana_12": cache(selected["models"], load_font(root, "Verdana", "verdana", 12)),
        "verdana_18": cache(selected["models"], load_font(root, "Verdana", "verdana", 18)),
        "verdana_30": cache(selected["models"], load_font(root, "Verdana", "verdana")),
        "verdana_sparse": cache(selected["models"], load_sparse_font(root, "Verdana", "verdana")),
    }
    report = {
        "seeds": [2035, 2041, 2043],
        "selected_candidate": selected_name,
        "threshold": threshold,
        "candidate_validation_mismatches": {name: item["mismatches"] for name, item in candidate_results.items()},
        "validation": validation,
        "heldout": {
            name: {"baseline": score(predict(rows, threshold), 1), "model": score(predict(rows, threshold), 0)}
            for name, rows in heldouts.items()
        },
    }
    (root / "variance_reduced_edge_holdout.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
