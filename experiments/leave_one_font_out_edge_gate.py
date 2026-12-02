# -*- coding: utf-8 -*-
"""Choose edge-policy threshold solely from leave-one-font-out discovery folds."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from experiments.binary_fine_grid_edge_holdout import DISCOVERY, load_font, load_sparse_font, predict, score


SPARSE_FONTS = {"ArialMT": "arial", "Georgia": "georgia"}
GENERAL_DISCOVERY = tuple(item for item in DISCOVERY if item[0] != "ComicSansMS")


def fit(rows, seed: int):
    x = np.concatenate([row[0] for row in rows])
    y = np.concatenate([row[1] for row in rows])
    return HistGradientBoostingClassifier(
        max_iter=240, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=40,
        l2_regularization=1.5, class_weight="balanced", random_state=seed,
    ).fit(x, y)


def cache_probabilities(model, rows):
    return [
        (target, baseline, coords, model.predict_proba(features)[:, 1])
        for features, _, coords, target, baseline in rows
    ]


def predict_cached(rows, threshold: float):
    output = []
    for target, baseline, coords, probability in rows:
        candidate = np.zeros_like(target)
        selected = coords[probability >= threshold]
        candidate[selected[:, 0], selected[:, 1]] = True
        output.append((target, candidate, baseline))
    return output


def main() -> int:
    root = Path("tmp/cooltype_glyph_grid")
    full_sets = {font: load_font(root, font, slug) for font, slug in GENERAL_DISCOVERY}
    sparse_sets = {font: load_sparse_font(root, font, slug) for font, slug in SPARSE_FONTS.items()}
    out_of_fold = {}
    for fold_index, (heldout_font, _) in enumerate(GENERAL_DISCOVERY):
        train = sum((rows for font, rows in full_sets.items() if font != heldout_font), [])
        train += sum((rows for font, rows in sparse_sets.items() if font != heldout_font), [])
        model = fit(train, 2050 + fold_index)
        out_of_fold[f"{heldout_font}_full"] = cache_probabilities(model, full_sets[heldout_font])
        if heldout_font in sparse_sets:
            out_of_fold[f"{heldout_font}_sparse"] = cache_probabilities(model, sparse_sets[heldout_font])
    ranked = []
    for threshold in np.linspace(0.5, 0.99, 40):
        metrics = {name: score(predict_cached(rows, float(threshold)), 0) for name, rows in out_of_fold.items()}
        mismatches = sum(item["probe_mismatches"] for item in metrics.values())
        ranked.append((-mismatches, float(np.mean([item["binary_iou"] for item in metrics.values()])), float(threshold), metrics))
    best = max(ranked)
    threshold, discovery_metrics = best[2], best[3]
    final_train = sum(full_sets.values(), []) + sum(sparse_sets.values(), [])
    final_model = fit(final_train, 2060)
    external = {
        "times_full": load_font(root, "TimesNewRomanPSMT", "times"),
        "times_sparse": load_sparse_font(root, "TimesNewRomanPSMT", "times"),
        "calibri_sparse": load_sparse_font(root, "Calibri", "calibri"),
        "verdana_12": load_font(root, "Verdana", "verdana", 12),
        "verdana_18": load_font(root, "Verdana", "verdana", 18),
        "verdana_30": load_font(root, "Verdana", "verdana"),
        "verdana_sparse": load_sparse_font(root, "Verdana", "verdana"),
    }
    report = {
        "discovery_fonts": [font for font, _ in GENERAL_DISCOVERY],
        "excluded_expert_classes": ["decorative_irregular"],
        "threshold_source": "leave_one_font_out_discovery_only",
        "threshold": threshold,
        "out_of_fold": discovery_metrics,
        "external": {},
    }
    for name, rows in external.items():
        prediction = predict(final_model, rows, threshold)
        report["external"][name] = {"baseline": score(prediction, 1), "model": score(prediction, 0)}
    (root / "leave_one_font_out_edge_gate.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
