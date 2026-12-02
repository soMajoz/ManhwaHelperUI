# -*- coding: utf-8 -*-
"""Validation-selected ensemble of base and Impact-augmented edge policies."""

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


def predict_pair(base_model, impact_model, rows, threshold: float, strategy: str):
    output = []
    for features, _, coords, target, baseline in rows:
        base = base_model.predict_proba(features)[:, 1]
        impact = impact_model.predict_proba(features)[:, 1]
        probability = {
            "base": base,
            "impact": impact,
            "min": np.minimum(base, impact),
            "mean": (base + impact) / 2.0,
            "max": np.maximum(base, impact),
        }[strategy]
        candidate = np.zeros_like(target)
        selected = coords[probability >= threshold]
        candidate[selected[:, 0], selected[:, 1]] = True
        output.append((target, candidate, baseline))
    return output


def cache_probabilities(base_model, impact_model, rows):
    return [
        (target, baseline, coords, base_model.predict_proba(features)[:, 1], impact_model.predict_proba(features)[:, 1])
        for features, _, coords, target, baseline in rows
    ]


def predict_cached(rows, threshold: float, strategy: str):
    output = []
    for target, baseline, coords, base, impact in rows:
        probability = {"base": base, "impact": impact, "min": np.minimum(base, impact), "mean": (base + impact) / 2, "max": np.maximum(base, impact)}[strategy]
        candidate = np.zeros_like(target)
        selected = coords[probability >= threshold]
        candidate[selected[:, 0], selected[:, 1]] = True
        output.append((target, candidate, baseline))
    return output


def main() -> int:
    root = Path("tmp/cooltype_glyph_grid")
    full_train = sum((load_font(root, font, slug) for font, slug in DISCOVERY), [])
    sparse_base = load_sparse_font(root, "ArialMT", "arial") + load_sparse_font(root, "Georgia", "georgia")
    sparse_impact = load_sparse_font(root, "Impact", "impact")
    base_model = fit(full_train + sparse_base, 2038)
    impact_model = fit(full_train + sparse_base + sparse_impact, 2039)
    validations = {
        "times_30_full": load_font(root, "TimesNewRomanPSMT", "times"),
        "times_30_sparse": load_sparse_font(root, "TimesNewRomanPSMT", "times"),
        "times_12_full": load_font(root, "TimesNewRomanPSMT", "times", 12),
    }
    validation_cache = {name: cache_probabilities(base_model, impact_model, rows) for name, rows in validations.items()}
    ranked = []
    for strategy in ("base", "impact", "min", "mean", "max"):
        for threshold in np.linspace(0.7, 0.99, 20):
            metrics = {name: score(predict_cached(rows, float(threshold), strategy), 0) for name, rows in validation_cache.items()}
            mismatches = sum(item["probe_mismatches"] for item in metrics.values())
            mean_iou = float(np.mean([item["binary_iou"] for item in metrics.values()]))
            ranked.append((-mismatches, mean_iou, strategy, float(threshold), metrics))
    best = max(ranked)
    strategy, threshold, validation_metrics = best[2], best[3], best[4]
    heldouts = {
        "verdana_12_full": load_font(root, "Verdana", "verdana", 12),
        "verdana_18_full": load_font(root, "Verdana", "verdana", 18),
        "verdana_30_full": load_font(root, "Verdana", "verdana"),
        "verdana_30_sparse": load_sparse_font(root, "Verdana", "verdana"),
    }
    heldout_cache = {name: cache_probabilities(base_model, impact_model, rows) for name, rows in heldouts.items()}
    report = {
        "validation_fonts": ["TimesNewRomanPSMT"],
        "heldout_font": "Verdana",
        "selected_strategy": strategy,
        "selected_threshold": threshold,
        "validation": validation_metrics,
        "heldout": {
            name: {
                "baseline": score(predict_cached(rows, threshold, strategy), 1),
                "model": score(predict_cached(rows, threshold, strategy), 0),
            }
            for name, rows in heldout_cache.items()
        },
    }
    (root / "sparse_ensemble_holdout.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
