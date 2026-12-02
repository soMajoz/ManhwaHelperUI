# -*- coding: utf-8 -*-
"""High-confidence residual corrections over the safe binary fine-grid baseline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from experiments.binary_fine_grid_edge_holdout import DISCOVERY, load_font, load_sparse_font, score


def action_rows(rows):
    converted = []
    for features, _, coords, target, baseline in rows:
        base_values = baseline[coords[:, 0], coords[:, 1]]
        target_values = target[coords[:, 0], coords[:, 1]]
        actions = target_values.astype(np.int8) - base_values.astype(np.int8)
        converted.append((features, actions, coords, target, baseline))
    return converted


def fit(rows):
    converted = action_rows(rows)
    x = np.concatenate([row[0] for row in converted])
    y = np.concatenate([row[1] for row in converted])
    model = HistGradientBoostingClassifier(
        max_iter=260, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=30,
        l2_regularization=2.0, class_weight="balanced", random_state=2061,
    ).fit(x, y)
    return model


def cache(model, rows):
    return [
        (target, baseline, coords, model.classes_, model.predict_proba(features))
        for features, _, coords, target, baseline in rows
    ]


def predict(rows, confidence: float):
    output = []
    for target, baseline, coords, classes, probabilities in rows:
        candidate = baseline.copy()
        best_indices = np.argmax(probabilities, axis=1)
        best_probability = probabilities[np.arange(len(probabilities)), best_indices]
        actions = classes[best_indices]
        selected = best_probability >= confidence
        selected_coords = coords[selected]
        selected_actions = actions[selected]
        add = selected_coords[selected_actions > 0]
        remove = selected_coords[selected_actions < 0]
        candidate[add[:, 0], add[:, 1]] = True
        candidate[remove[:, 0], remove[:, 1]] = False
        output.append((target, candidate, baseline))
    return output


def main() -> int:
    root = Path("tmp/cooltype_glyph_grid")
    train = sum((load_font(root, font, slug) for font, slug in DISCOVERY), [])
    train += load_sparse_font(root, "ArialMT", "arial") + load_sparse_font(root, "Georgia", "georgia")
    model = fit(train)
    validations = {
        "times_full": cache(model, load_font(root, "TimesNewRomanPSMT", "times")),
        "times_sparse": cache(model, load_sparse_font(root, "TimesNewRomanPSMT", "times")),
        "calibri_sparse": cache(model, load_sparse_font(root, "Calibri", "calibri")),
    }
    ranked = []
    for confidence in np.linspace(0.5, 0.999, 30):
        metrics = {name: score(predict(rows, float(confidence)), 0) for name, rows in validations.items()}
        mismatches = sum(item["probe_mismatches"] for item in metrics.values())
        ranked.append((-mismatches, float(np.mean([item["binary_iou"] for item in metrics.values()])), float(confidence), metrics))
    best = max(ranked)
    confidence, validation = best[2], best[3]
    heldouts = {
        "verdana_12": cache(model, load_font(root, "Verdana", "verdana", 12)),
        "verdana_18": cache(model, load_font(root, "Verdana", "verdana", 18)),
        "verdana_30": cache(model, load_font(root, "Verdana", "verdana")),
        "verdana_sparse": cache(model, load_sparse_font(root, "Verdana", "verdana")),
    }
    report = {
        "confidence": confidence,
        "validation": validation,
        "heldout": {
            name: {"baseline": score(predict(rows, confidence), 1), "model": score(predict(rows, confidence), 0)}
            for name, rows in heldouts.items()
        },
    }
    (root / "residual_edge_correction_holdout.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
