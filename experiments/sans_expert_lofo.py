# -*- coding: utf-8 -*-
"""Leave-one-font-out sans/display edge expert with external font gates."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from experiments.binary_fine_grid_edge_holdout import load_font, load_sparse_font, predict, score


SANS_DISCOVERY = (("ArialMT", "arial"), ("Impact", "impact"), ("TrebuchetMS", "trebuchet"))


def fit(rows, seed: int):
    x = np.concatenate([row[0] for row in rows])
    y = np.concatenate([row[1] for row in rows])
    return HistGradientBoostingClassifier(
        max_iter=240, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=35,
        l2_regularization=1.5, class_weight="balanced", random_state=seed,
    ).fit(x, y)


def cache(model, rows):
    return [(target, baseline, coords, model.predict_proba(features)[:, 1]) for features, _, coords, target, baseline in rows]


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
    full = {font: load_font(root, font, slug) for font, slug in SANS_DISCOVERY}
    arial_sparse = load_sparse_font(root, "ArialMT", "arial")
    oof = {}
    for index, (heldout_font, _) in enumerate(SANS_DISCOVERY):
        train = sum((rows for font, rows in full.items() if font != heldout_font), [])
        if heldout_font != "ArialMT":
            train += arial_sparse
        model = fit(train, 2070 + index)
        oof[heldout_font] = cache(model, full[heldout_font])
        if heldout_font == "ArialMT":
            oof["ArialMT_sparse"] = cache(model, arial_sparse)
    ranked = []
    for threshold in np.linspace(0.5, 0.99, 40):
        metrics = {name: score(predict_cached(rows, float(threshold)), 0) for name, rows in oof.items()}
        mismatches = sum(item["probe_mismatches"] for item in metrics.values())
        ranked.append((-mismatches, float(np.mean([item["binary_iou"] for item in metrics.values()])), float(threshold), metrics))
    best = max(ranked)
    threshold = best[2]
    final_model = fit(sum(full.values(), []) + arial_sparse, 2080)
    external = {
        "calibri_sparse": load_sparse_font(root, "Calibri", "calibri"),
        "verdana_12": load_font(root, "Verdana", "verdana", 12),
        "verdana_18": load_font(root, "Verdana", "verdana", 18),
        "verdana_30": load_font(root, "Verdana", "verdana"),
        "verdana_sparse": load_sparse_font(root, "Verdana", "verdana"),
    }
    report = {
        "expert": "sans_display",
        "discovery_fonts": [font for font, _ in SANS_DISCOVERY],
        "threshold": threshold,
        "out_of_fold": best[3],
        "external": {},
    }
    for name, rows in external.items():
        prediction = predict(final_model, rows, threshold)
        report["external"][name] = {"baseline": score(prediction, 1), "model": score(prediction, 0)}
    (root / "sans_expert_lofo.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
