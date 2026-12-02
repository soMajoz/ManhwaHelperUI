"""Test whether local TrueType program/gasp features explain collision residuals."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from experiments.binary_fine_grid_edge_holdout import DISCOVERY, DISCOVERY_SIZES, SPARSE_DISCOVERY, load_font, load_sparse_font, predict, score
from experiments.cooltype_font_table_inventory import inventory_font
from utils.font_registry import get_font_path


DEFAULT_OUTPUT = Path("tmp/cooltype_glyph_grid/collision_font_table_ablation.json")
THRESHOLDS = tuple(float(value) for value in np.linspace(0.5, 0.99, 10))


def table_features(font_name: str, size_pt: float = 30.0) -> np.ndarray:
    data = inventory_font(get_font_path(font_name))
    tables = data["tables"]; units = float(data["font_identity"]["units_per_em"])
    behavior = 0
    for maximum, value in data["gasp_ranges"]:
        if size_pt <= maximum:
            behavior = value; break
    return np.array((
        1.0 if data["outline_kind"] == "truetype_glyf" else 0.0,
        1.0 if data["has_truetype_hint_programs"] else 0.0,
        float(data["max_instruction_size"]) / units,
        float(behavior),
        float(tables["cvt "]["length"]) / units,
        float(tables["fpgm"]["length"]) / units,
        float(tables["prep"]["length"]) / units,
        float(tables["gasp"]["length"]) / 32.0,
    ), dtype=np.float32)


def enrich(rows, font_name: str, size_pt: float = 30.0):
    extra = table_features(font_name, size_pt)
    return [(np.column_stack((features, np.tile(extra, (len(features), 1)))), labels, coords, target, baseline) for features, labels, coords, target, baseline in rows]


def _mismatch(metrics: dict) -> int:
    return sum(int(value["probe_mismatches"]) for value in metrics.values())


def build_ablation(root: Path = Path("tmp/cooltype_glyph_grid"), output_path: Path = DEFAULT_OUTPUT) -> dict:
    train = sum((enrich(load_font(root, font, slug), font) for font, slug in DISCOVERY), [])
    train += sum((enrich(load_font(root, font, slug, size), font, size) for font, slug, size in DISCOVERY_SIZES), [])
    train += sum((enrich(load_sparse_font(root, font, slug), font) for font, slug in SPARSE_DISCOVERY), [])
    datasets = {
        "validation_model": enrich(load_font(root, "TimesNewRomanPSMT", "times"), "TimesNewRomanPSMT"),
        "validation_sparse_model": enrich(load_sparse_font(root, "TimesNewRomanPSMT", "times"), "TimesNewRomanPSMT"),
        "heldout_model": enrich(load_font(root, "Verdana", "verdana"), "Verdana"),
        "heldout_sparse_model": enrich(load_sparse_font(root, "Verdana", "verdana"), "Verdana"),
        "heldout_12pt_model": enrich(load_font(root, "Verdana", "verdana", 12), "Verdana", 12),
        "heldout_18pt_model": enrich(load_font(root, "Verdana", "verdana", 18), "Verdana", 18),
    }
    model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=2.0, class_weight="balanced", random_state=2051).fit(np.concatenate([row[0] for row in train]), np.concatenate([row[1] for row in train]))
    candidates = []
    for threshold in THRESHOLDS:
        metrics = {name: score(predict(model, rows, threshold), 0) for name, rows in datasets.items()}
        validation = _mismatch({name: metrics[name] for name in ("validation_model", "validation_sparse_model")})
        heldout = _mismatch({name: value for name, value in metrics.items() if name not in ("validation_model", "validation_sparse_model")})
        candidates.append({"threshold": threshold, "validation_mismatches": validation, "heldout_mismatches": heldout, "total_mismatches": validation + heldout, "metrics": metrics})
    selected = min(candidates, key=lambda item: (item["validation_mismatches"], item["threshold"]))
    result = {"schema": "cooltype-collision-font-table-ablation-v1", "selection_protocol": "validation_only; Verdana holdouts excluded from selection", "runtime_features": "FreeType coverage plus checksum-bound local cvt/fpgm/prep/gasp metadata", "selected_candidate": selected, "decision": "accepted_zero_mismatch_candidate" if selected["total_mismatches"] == 0 else "rejected_nonzero_font_table_candidate"}
    output_path.parent.mkdir(parents=True, exist_ok=True); output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(build_ablation(), indent=2))
