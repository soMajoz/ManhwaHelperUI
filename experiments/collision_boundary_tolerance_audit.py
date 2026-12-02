# -*- coding: utf-8 -*-
"""Measure whether residual collision errors stay in a one-pixel boundary band.

This is a *practical* audit beside ``final_parity_gate``.  It deliberately does
not weaken the strict gate: a pixel mismatch still fails exact parity.  Here we
ask the narrower question agreed for the prototype: does the same predictor
ever miss ink more than one Chebyshev pixel inside the Photoshop collision
mask, or create ink farther than one pixel outside it?

The report contains selection splits for traceability and independent splits
for the actual decision.  No Photoshop process is used: all references are
already sealed local PNG fixtures.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier

from experiments.binary_fine_grid_edge_holdout import (
    DISCOVERY,
    SPARSE_DISCOVERY,
    load_font,
    load_sparse_font,
    predict,
    score,
)
from experiments.cooltype_compat_lab import GLYPH_GRID_TEXT, PHASE_COUNT
from experiments.geometry_coverage_v2 import _pixel_features
from experiments.scan_converter_ablation import render_grid
from experiments.support_function_holdout import estimate_standard_stems
from utils.font_registry import get_font_path


ROOT = Path("tmp/cooltype_glyph_grid")
REPORT_PATH = ROOT / "collision_boundary_tolerance_audit.json"


def _dilate_one(mask: np.ndarray) -> np.ndarray:
    """Eight-connected one-pixel dilation without a new runtime dependency."""
    padded = np.pad(mask, 1, constant_values=False)
    output = np.zeros_like(mask)
    height, width = mask.shape
    for dy in range(3):
        for dx in range(3):
            output |= padded[dy:dy + height, dx:dx + width]
    return output


def _erode_one(mask: np.ndarray) -> np.ndarray:
    """Eight-connected one-pixel erosion; false padding preserves edge safety."""
    padded = np.pad(mask, 1, constant_values=False)
    output = np.ones_like(mask)
    height, width = mask.shape
    for dy in range(3):
        for dx in range(3):
            output &= padded[dy:dy + height, dx:dx + width]
    return output


def boundary_metrics(prediction_rows: Iterable[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> dict:
    """Classify each mismatch as tolerated boundary noise or an interior error."""
    missing = extra = critical_missing = critical_extra = tiles_with_critical = 0
    tile_count = 0
    for target, candidate, _baseline in prediction_rows:
        tile_count += 1
        missing_mask = target & ~candidate
        extra_mask = candidate & ~target
        deep_missing = missing_mask & _erode_one(target)
        far_extra = extra_mask & ~_dilate_one(target)
        missing += int(np.count_nonzero(missing_mask))
        extra += int(np.count_nonzero(extra_mask))
        critical_missing += int(np.count_nonzero(deep_missing))
        critical_extra += int(np.count_nonzero(far_extra))
        tiles_with_critical += int(np.any(deep_missing | far_extra))
    mismatch_pixels = missing + extra
    critical_pixels = critical_missing + critical_extra
    return {
        "tiles": tile_count,
        "mismatch_pixels": mismatch_pixels,
        "missing_pixels": missing,
        "extra_pixels": extra,
        "critical_missing_pixels": critical_missing,
        "critical_extra_pixels": critical_extra,
        "critical_pixels": critical_pixels,
        "boundary_only_pixels": mismatch_pixels - critical_pixels,
        "tiles_with_critical_pixels": tiles_with_critical,
        "boundary_only": critical_pixels == 0,
        "boundary_definition": "missing pixel must not be inside target eroded by 1px; extra pixel must lie in target dilated by 1px (8-connected)",
    }


def _case(name: str, prediction_rows, *, family: str, independent: bool) -> dict:
    metrics = score(prediction_rows, 0)
    return {
        "name": name,
        "family": family,
        "independent": independent,
        "collision": metrics,
        "boundary": boundary_metrics(prediction_rows),
    }


def _fit(rows, *, min_samples_leaf: int, seed: int) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=240, learning_rate=0.06, max_leaf_nodes=15,
        min_samples_leaf=min_samples_leaf, l2_regularization=1.5,
        class_weight="balanced", random_state=seed,
    ).fit(np.concatenate([row[0] for row in rows]), np.concatenate([row[1] for row in rows]))


def _cache_probabilities(model: HistGradientBoostingClassifier, rows: list) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Compute expensive classifier probabilities once while selecting a threshold."""
    # Calling sklearn once per 80x70 tile dominates this audit.  The model has
    # no cross-row state, so one concatenated call is identical and much faster.
    lengths = [len(features) for features, _labels, _coords, _target, _baseline in rows]
    probabilities = model.predict_proba(np.concatenate([item[0] for item in rows]))[:, 1]
    cached = []
    offset = 0
    for (_features, _labels, coords, target, baseline), length in zip(rows, lengths):
        cached.append((target, baseline, coords, probabilities[offset:offset + length]))
        offset += length
    return cached


def _predict_cached(cached: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]], threshold: float):
    output = []
    for target, baseline, coords, probabilities in cached:
        candidate = np.zeros_like(target)
        selected = coords[probabilities >= threshold]
        candidate[selected[:, 0], selected[:, 1]] = True
        output.append((target, candidate, baseline))
    return output


def _predict_fast(model: HistGradientBoostingClassifier, rows: list, threshold: float):
    return _predict_cached(_cache_probabilities(model, rows), threshold)


def _load_full_reference(reference_path: Path, font_name: str, size_pt: float = 30.0):
    """Load a sealed full-grid reference located outside the normal fixture root."""
    reference = np.asarray(Image.open(reference_path).convert("RGBA"))[:, :, 3]
    expected_shape = (PHASE_COUNT * 70, len(GLYPH_GRID_TEXT) * 80)
    if reference.shape != expected_shape:
        raise RuntimeError(f"unexpected Tahoma reference shape: {reference.shape}, expected {expected_shape}")
    font_path = get_font_path(font_name)
    local = render_grid(font_path, 16, binarize_fine_grid=True, font_size_pt=size_pt)
    vertical_stem, horizontal_stem = estimate_standard_stems(font_path, size_pt)
    rows = []
    for phase in range(PHASE_COUNT):
        for glyph_index in range(len(GLYPH_GRID_TEXT)):
            y1, y2 = phase * 70, (phase + 1) * 70
            x1, x2 = glyph_index * 80, (glyph_index + 1) * 80
            source = local[y1:y2, x1:x2]
            target = reference[y1:y2, x1:x2] > 0
            features, coords = _pixel_features(source, phase)
            global_features = np.tile(
                [vertical_stem, horizontal_stem, size_pt, 1.0 / size_pt,
                 vertical_stem / size_pt, horizontal_stem / size_pt],
                (len(features), 1),
            )
            rows.append((np.column_stack((features, global_features)), target[coords[:, 0], coords[:, 1]], coords, target, source >= 1))
    return rows


def _main_model_cases(root: Path) -> list[dict]:
    train = sum((load_font(root, font, slug) for font, slug in DISCOVERY), [])
    train += sum((load_sparse_font(root, font, slug) for font, slug in SPARSE_DISCOVERY), [])
    model = _fit(train, min_samples_leaf=40, seed=2035)
    threshold = float(json.loads((root / "binary_fine_grid_edge_holdout.json").read_text(encoding="utf-8"))["probability_threshold"])
    specs = (
        ("times_full_selection", load_font(root, "TimesNewRomanPSMT", "times"), "serif", False),
        ("times_sparse_selection", load_sparse_font(root, "TimesNewRomanPSMT", "times"), "serif", False),
        ("verdana_30_holdout", load_font(root, "Verdana", "verdana"), "small_sans", True),
        ("verdana_sparse_holdout", load_sparse_font(root, "Verdana", "verdana"), "small_sans", True),
        ("verdana_12_holdout", load_font(root, "Verdana", "verdana", 12), "small_sans", True),
        ("verdana_18_holdout", load_font(root, "Verdana", "verdana", 18), "small_sans", True),
        ("tahoma_30_independent", _load_full_reference(Path("tmp/collision_outline_holdout/photoshop_tahoma_30pt_strong.png"), "Tahoma"), "small_sans", True),
    )
    return [_case(name, _predict_fast(model, rows, threshold), family=family, independent=independent) for name, rows, family, independent in specs]


def _sans_cases(root: Path) -> list[dict]:
    discovery = (("ArialMT", "arial"), ("Impact", "impact"), ("TrebuchetMS", "trebuchet"))
    full = {font: load_font(root, font, slug) for font, slug in discovery}
    arial_sparse = load_sparse_font(root, "ArialMT", "arial")
    raw_oof: dict[str, list] = {}
    for index, (heldout_font, _slug) in enumerate(discovery):
        train = sum((rows for font, rows in full.items() if font != heldout_font), [])
        if heldout_font != "ArialMT":
            train += arial_sparse
        raw_oof[heldout_font] = train
    # The threshold is selected exactly as in sans_expert_lofo, using OOF outputs only.
    probabilities: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}
    for index, (heldout_font, _slug) in enumerate(discovery):
        model = _fit(raw_oof[heldout_font], min_samples_leaf=35, seed=2070 + index)
        probabilities[heldout_font] = _cache_probabilities(model, full[heldout_font])
        if heldout_font == "ArialMT":
            probabilities["ArialMT_sparse"] = _cache_probabilities(model, arial_sparse)
    ranked = []
    for threshold in np.linspace(0.5, 0.99, 40):
        predictions = [_predict_cached(rows, float(threshold)) for rows in probabilities.values()]
        ranked.append((-sum(score(rows, 0)["probe_mismatches"] for rows in predictions), float(threshold)))
    threshold = max(ranked)[1]
    cases = [_case(f"{name.lower()}_oof", _predict_cached(rows, threshold), family="sans_display", independent=True)
             for name, rows in probabilities.items()]
    final_model = _fit(sum(full.values(), []) + arial_sparse, min_samples_leaf=35, seed=2080)
    cases.append(_case("calibri_sparse_external", _predict_fast(final_model, load_sparse_font(root, "Calibri", "calibri"), threshold), family="small_sans", independent=True))
    return cases


def _small_sans_cases(root: Path) -> list[dict]:
    train = load_font(root, "ArialMT", "arial", 12) + load_font(root, "TrebuchetMS", "trebuchet", 12)
    model = _fit(train, min_samples_leaf=30, seed=2081)
    validation = load_font(root, "Calibri", "calibri", 12)
    cached_validation = _cache_probabilities(model, validation)
    threshold = max(
        ((-score(_predict_cached(cached_validation, float(value)), 0)["probe_mismatches"], float(value)) for value in np.linspace(0.5, 0.99, 30)),
    )[1]
    return [
        _case("calibri_12_selection", _predict_cached(cached_validation, threshold), family="small_sans", independent=False),
        _case("verdana_12_small_sans_holdout", _predict_fast(model, load_font(root, "Verdana", "verdana", 12), threshold), family="small_sans", independent=True),
    ]


def _serif_cases(root: Path) -> list[dict]:
    user_fonts = Path.home() / "AppData" / "Local" / "Microsoft" / "Windows" / "Fonts"
    train = load_font(root, "Georgia", "georgia") + load_sparse_font(root, "Georgia", "georgia")
    model = _fit(train, min_samples_leaf=30, seed=2090)
    times_full = load_font(root, "TimesNewRomanPSMT", "times")
    times_sparse = load_sparse_font(root, "TimesNewRomanPSMT", "times")
    cached_times_full = _cache_probabilities(model, times_full)
    cached_times_sparse = _cache_probabilities(model, times_sparse)
    threshold = max(
        ((-(score(_predict_cached(cached_times_full, float(value)), 0)["probe_mismatches"] + score(_predict_cached(cached_times_sparse, float(value)), 0)["probe_mismatches"]), float(value)) for value in np.linspace(0.5, 0.99, 40)),
    )[1]
    cambria = load_sparse_font(root, "Cambria", "cambria", "photoshop_cambria.png", str(user_fonts / "cambria.ttc"))
    garamond = load_sparse_font(root, "Garamond", "garamond", "photoshop_garamond.png")
    return [
        _case("times_full_serif_selection", _predict_cached(cached_times_full, threshold), family="serif", independent=False),
        _case("times_sparse_serif_selection", _predict_cached(cached_times_sparse, threshold), family="serif", independent=False),
        _case("cambria_sparse_holdout", _predict_fast(model, cambria, threshold), family="serif", independent=True),
        _case("garamond_sparse_holdout", _predict_fast(model, garamond, threshold), family="serif", independent=True),
    ]


def main() -> int:
    cases = _main_model_cases(ROOT) + _sans_cases(ROOT) + _small_sans_cases(ROOT) + _serif_cases(ROOT)
    independent = [case for case in cases if case["independent"]]
    critical_cases = [case["name"] for case in independent if not case["boundary"]["boundary_only"]]
    report = {
        "schema": "cooltype-collision-boundary-tolerance-audit-v1",
        "scope": "offline experiment only; strict final_parity_gate is unchanged",
        "tolerance": "one Chebyshev pixel at the Photoshop mask boundary",
        "cases_total": len(cases),
        "independent_cases_total": len(independent),
        "independent_cases_boundary_only": len(independent) - len(critical_cases),
        "independent_cases_with_critical_errors": critical_cases,
        "decision": "accepted_boundary_only_on_all_independent_cases" if not critical_cases else "rejected_critical_errors_on_independent_holdouts",
        "fallback": {
            "status": "not_a_generic_predictor_case",
            "reason": "known fallback runs use the separately verified exact-route catalog; unknown fallback fonts remain fail-closed",
        },
        "cases": cases,
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
