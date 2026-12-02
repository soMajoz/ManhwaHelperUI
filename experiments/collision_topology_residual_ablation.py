"""Topology-augmented residual correction, selected without Verdana holdouts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments.binary_fine_grid_edge_holdout import DISCOVERY, DISCOVERY_SIZES, SPARSE_DISCOVERY, load_font, load_sparse_font, score
from experiments.collision_global_topology_ablation import topology_features
from experiments.collision_phase_local_residual_ablation import (
    _actions, _base_model, _fit_calibrated, _mismatches,
    _prepare, _probability, apply_phase_local_filter,
)


DEFAULT_OUTPUT = Path("tmp/cooltype_glyph_grid/collision_topology_residual_ablation.json")
ROUTE_BAND_WIDTHS = (3.0,)
CORRECTION_THRESHOLDS = (0.9,)


def _with_topology(prepared: list[dict]) -> list[dict]:
    """Append only runtime-visible whole-mask features to each residual row."""
    for item in prepared:
        item["features"] = np.column_stack((
            item["features"], topology_features(item["baseline"], item["coords"]),
        ))
    return prepared


def build_ablation(root: Path = Path("tmp/cooltype_glyph_grid"), output_path: Path = DEFAULT_OUTPUT) -> dict:
    train = sum((load_font(root, font, slug) for font, slug in DISCOVERY), [])
    train += sum((load_font(root, font, slug, size) for font, slug, size in DISCOVERY_SIZES), [])
    train += sum((load_sparse_font(root, font, slug) for font, slug in SPARSE_DISCOVERY), [])
    threshold = float(json.loads((root / "binary_fine_grid_edge_holdout.json").read_text(encoding="utf-8"))["probability_threshold"])
    base_model = _base_model(train)
    train_prepared = _with_topology(_prepare(base_model, train, threshold))
    raw = {
        "validation_model": load_font(root, "TimesNewRomanPSMT", "times"),
        "validation_sparse_model": load_sparse_font(root, "TimesNewRomanPSMT", "times"),
        "heldout_model": load_font(root, "Verdana", "verdana"),
        "heldout_sparse_model": load_sparse_font(root, "Verdana", "verdana"),
        "heldout_12pt_model": load_font(root, "Verdana", "verdana", 12),
        "heldout_18pt_model": load_font(root, "Verdana", "verdana", 18),
    }
    datasets = {name: _with_topology(_prepare(base_model, rows, threshold)) for name, rows in raw.items()}
    validation_names = ("validation_model", "validation_sparse_model")
    heldout_names = tuple(name for name in datasets if name not in validation_names)
    base_metrics = {
        name: score([(item["target"], item["candidate"], item["baseline"]) for item in rows], 0)
        for name, rows in datasets.items()
    }
    candidates = []
    for width in ROUTE_BAND_WIDTHS:
        add_features, add_labels = _actions(train_prepared, mode="add", width=width)
        remove_features, remove_labels = _actions(train_prepared, mode="remove", width=width)
        add_model = _fit_calibrated(add_features, add_labels, random_state=2201 + int(width * 100))
        remove_model = _fit_calibrated(remove_features, remove_labels, random_state=2301 + int(width * 100))
        probabilities = {
            name: [(_probability(add_model, item["features"]), _probability(remove_model, item["features"])) for item in rows]
            for name, rows in datasets.items()
        }
        for add_threshold in CORRECTION_THRESHOLDS:
            for remove_threshold in CORRECTION_THRESHOLDS:
                metrics, changes = {}, 0
                for name, rows in datasets.items():
                    predictions = [
                        apply_phase_local_filter(item, add, remove, width=width, add_threshold=add_threshold, remove_threshold=remove_threshold)
                        for item, (add, remove) in zip(rows, probabilities[name])
                    ]
                    metrics[name] = score(predictions, 0)
                    changes += sum(int(np.count_nonzero(prediction[1] ^ item["candidate"])) for prediction, item in zip(predictions, rows))
                validation = _mismatches({name: metrics[name] for name in validation_names})
                heldout = _mismatches({name: metrics[name] for name in heldout_names})
                candidates.append({"width": width, "add_threshold": add_threshold, "remove_threshold": remove_threshold, "validation_mismatches": validation, "heldout_mismatches": heldout, "total_mismatches": validation + heldout, "correction_pixels": changes, "metrics": metrics})
    selected = min(candidates, key=lambda item: (item["validation_mismatches"], item["correction_pixels"], item["width"], item["add_threshold"], item["remove_threshold"]))
    report = {
        "schema": "cooltype-collision-topology-residual-ablation-v1",
        "selection_protocol": "validation_only; Verdana holdouts not used for route selection",
        "runtime_features": "existing residual features plus full FreeType baseline-mask topology",
        "base_total_mismatches": _mismatches(base_metrics),
        "selected_candidate": selected,
        "decision": "accepted_zero_mismatch_candidate" if selected["total_mismatches"] == 0 else "rejected_nonzero_topology_residual_candidate",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(build_ablation(), indent=2))
