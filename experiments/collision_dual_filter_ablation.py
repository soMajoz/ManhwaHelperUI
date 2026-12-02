"""Train a non-oracle add/remove coverage filter over the binary edge model.

The oracle ablation proved that exact add+remove residual patches can reach
zero mismatches on the current splits.  This experiment is the next, stricter
step: learn those add/remove decisions from local geometry features only.

It is still isolated research code.  The production runtime/export path is not
changed, and the candidate is accepted only if it reaches zero mismatches.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from experiments.binary_fine_grid_edge_holdout import (
    DISCOVERY,
    DISCOVERY_SIZES,
    SPARSE_DISCOVERY,
    load_font,
    load_sparse_font,
    predict,
    score,
)


DEFAULT_OUTPUT = Path("tmp/cooltype_glyph_grid/collision_dual_filter_ablation.json")
THRESHOLDS = (0.25, 0.5, 0.75, 0.9)


def residual_labels(target: np.ndarray, base_candidate: np.ndarray, coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    target_values = target[coords[:, 0], coords[:, 1]]
    base_values = base_candidate[coords[:, 0], coords[:, 1]]
    add_labels = target_values & ~base_values
    remove_labels = base_values & ~target_values
    return add_labels.astype(bool), remove_labels.astype(bool)


def apply_dual_filter_to_tile(
    base_candidate: np.ndarray,
    coords: np.ndarray,
    add_probability: np.ndarray,
    remove_probability: np.ndarray,
    *,
    add_threshold: float,
    remove_threshold: float,
) -> np.ndarray:
    candidate = base_candidate.copy()
    add_coords = coords[add_probability >= add_threshold]
    remove_coords = coords[remove_probability >= remove_threshold]
    candidate[add_coords[:, 0], add_coords[:, 1]] = True
    candidate[remove_coords[:, 0], remove_coords[:, 1]] = False
    return candidate


def _fit_binary_classifier(features: np.ndarray, labels: np.ndarray, *, random_state: int) -> HistGradientBoostingClassifier | None:
    if len(np.unique(labels)) < 2:
        return None
    return HistGradientBoostingClassifier(
        max_iter=80,
        learning_rate=0.07,
        max_leaf_nodes=15,
        min_samples_leaf=50,
        l2_regularization=1.0,
        class_weight="balanced",
        random_state=random_state,
    ).fit(features, labels)


def _predict_probability(model: HistGradientBoostingClassifier | None, features: np.ndarray) -> np.ndarray:
    if model is None:
        return np.zeros(len(features), dtype=np.float32)
    return model.predict_proba(features)[:, 1]


def _total_mismatches(metrics: dict[str, dict[str, Any]]) -> int:
    return sum(int(item.get("probe_mismatches", 0)) for item in metrics.values())


def _predict_base_with_features(model: HistGradientBoostingClassifier, rows: list, threshold: float) -> list[dict[str, Any]]:
    prepared = []
    for features, _, coords, target, baseline in rows:
        probability = model.predict_proba(features)[:, 1]
        candidate = np.zeros_like(target)
        selected = coords[probability >= threshold]
        candidate[selected[:, 0], selected[:, 1]] = True
        prepared.append({
            "features": features,
            "coords": coords,
            "target": target,
            "baseline": baseline,
            "candidate": candidate,
        })
    return prepared


def _score_prepared(prepared: list[dict[str, Any]]) -> dict[str, Any]:
    return score([(item["target"], item["candidate"], item["baseline"]) for item in prepared], 0)


def _apply_dual_filter(
    prepared: list[dict[str, Any]],
    add_model: HistGradientBoostingClassifier | None,
    remove_model: HistGradientBoostingClassifier | None,
    *,
    add_threshold: float,
    remove_threshold: float,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    output = []
    for item in prepared:
        candidate = apply_dual_filter_to_tile(
            item["candidate"],
            item["coords"],
            _predict_probability(add_model, item["features"]),
            _predict_probability(remove_model, item["features"]),
            add_threshold=add_threshold,
            remove_threshold=remove_threshold,
        )
        output.append((item["target"], candidate, item["baseline"]))
    return output


def _prepare_dual_probabilities(
    prepared: list[dict[str, Any]],
    add_model: HistGradientBoostingClassifier | None,
    remove_model: HistGradientBoostingClassifier | None,
) -> list[dict[str, Any]]:
    output = []
    for item in prepared:
        output.append({
            **item,
            "add_probability": _predict_probability(add_model, item["features"]),
            "remove_probability": _predict_probability(remove_model, item["features"]),
        })
    return output


def _apply_precomputed_dual_filter(
    prepared: list[dict[str, Any]],
    *,
    add_threshold: float,
    remove_threshold: float,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    output = []
    for item in prepared:
        candidate = apply_dual_filter_to_tile(
            item["candidate"],
            item["coords"],
            item["add_probability"],
            item["remove_probability"],
            add_threshold=add_threshold,
            remove_threshold=remove_threshold,
        )
        output.append((item["target"], candidate, item["baseline"]))
    return output


def build_dual_filter_ablation(
    root: Path = Path("tmp/cooltype_glyph_grid"),
    output_path: Path = DEFAULT_OUTPUT,
) -> dict[str, Any]:
    train = sum((load_font(root, font, slug) for font, slug in DISCOVERY), [])
    train += sum((load_font(root, font, slug, size) for font, slug, size in DISCOVERY_SIZES), [])
    train += sum((load_sparse_font(root, font, slug) for font, slug in SPARSE_DISCOVERY), [])

    x = np.concatenate([row[0] for row in train])
    y = np.concatenate([row[1] for row in train])
    base_model = HistGradientBoostingClassifier(
        max_iter=240,
        learning_rate=0.06,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.5,
        class_weight="balanced",
        random_state=2035,
    ).fit(x, y)

    threshold = float(json.loads((root / "binary_fine_grid_edge_holdout.json").read_text(encoding="utf-8"))["probability_threshold"])
    train_prepared = _predict_base_with_features(base_model, train, threshold)
    add_features = []
    add_labels = []
    remove_features = []
    remove_labels = []
    for item in train_prepared:
        add, remove = residual_labels(item["target"], item["candidate"], item["coords"])
        add_features.append(item["features"])
        add_labels.append(add)
        remove_features.append(item["features"])
        remove_labels.append(remove)
    add_x = np.concatenate(add_features)
    add_y = np.concatenate(add_labels)
    remove_x = np.concatenate(remove_features)
    remove_y = np.concatenate(remove_labels)
    add_model = _fit_binary_classifier(add_x, add_y, random_state=2041)
    remove_model = _fit_binary_classifier(remove_x, remove_y, random_state=2042)

    datasets = {
        "validation_model": load_font(root, "TimesNewRomanPSMT", "times"),
        "validation_sparse_model": load_sparse_font(root, "TimesNewRomanPSMT", "times"),
        "heldout_model": load_font(root, "Verdana", "verdana"),
        "heldout_sparse_model": load_sparse_font(root, "Verdana", "verdana"),
        "heldout_12pt_model": load_font(root, "Verdana", "verdana", 12),
        "heldout_18pt_model": load_font(root, "Verdana", "verdana", 18),
    }
    prepared_datasets = {
        name: _predict_base_with_features(base_model, rows, threshold)
        for name, rows in datasets.items()
    }
    dual_prepared_datasets = {
        name: _prepare_dual_probabilities(prepared, add_model, remove_model)
        for name, prepared in prepared_datasets.items()
    }
    base_metrics = {name: _score_prepared(prepared) for name, prepared in prepared_datasets.items()}
    base_total = _total_mismatches(base_metrics)

    candidates = []
    for add_threshold in THRESHOLDS:
        for remove_threshold in THRESHOLDS:
            metrics = {
                name: score(
                    _apply_precomputed_dual_filter(
                        prepared,
                        add_threshold=add_threshold,
                        remove_threshold=remove_threshold,
                    ),
                    0,
                )
                for name, prepared in dual_prepared_datasets.items()
            }
            total = _total_mismatches(metrics)
            regressions = {
                split: int(metrics[split]["probe_mismatches"] - base_metrics[split]["probe_mismatches"])
                for split in metrics
                if int(metrics[split]["probe_mismatches"]) > int(base_metrics[split]["probe_mismatches"])
            }
            candidates.append({
                "add_threshold": add_threshold,
                "remove_threshold": remove_threshold,
                "total_mismatches": total,
                "delta_total_mismatches": total - base_total,
                "metrics": metrics,
                "regressions": regressions,
                "accepted": total == 0 and not regressions,
            })
    candidates.sort(key=lambda item: (item["total_mismatches"], len(item["regressions"]), item["add_threshold"], item["remove_threshold"]))
    report = {
        "schema": "cooltype-collision-dual-filter-ablation-v1",
        "base_threshold": threshold,
        "train_add_positive_pixels": int(np.count_nonzero(add_y)),
        "train_remove_positive_pixels": int(np.count_nonzero(remove_y)),
        "base_total_mismatches": base_total,
        "base_metrics": base_metrics,
        "decision": "accepted_candidate" if any(item["accepted"] for item in candidates) else "rejected_no_zero_mismatch_non_oracle_filter",
        "best_candidate": candidates[0] if candidates else None,
        "candidates": candidates,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    print(json.dumps(build_dual_filter_ablation(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
