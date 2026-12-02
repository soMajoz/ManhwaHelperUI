"""Freeze one direct scan-conversion policy before independent font holdouts.

Unlike the earlier phase table experiment, this module does not choose a
different coverage threshold for each reference font or phase.  It selects one
``(supersample, alpha threshold)`` pair on discovery families, then evaluates
unchanged policy on validation and truly held-out fonts.  It therefore answers
whether direct outline coverage itself is already a viable universal route.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.cooltype_compat_lab import PHASE_COUNT, tiled_collision_probe_agreement
from experiments.scan_converter_ablation import render_grid
from utils.font_registry import get_font_path


DEFAULT_OUTPUT = Path("tmp/cooltype_glyph_grid/scan_converter_global_holdout.json")
SUPERSAMPLES = (2, 4, 8, 16)
THRESHOLDS = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 80, 96, 128)
DISCOVERY = (("ArialMT", "arial"), ("Georgia", "georgia"), ("Impact", "impact"))
VALIDATION = (("ComicSansMS", "comic"), ("TrebuchetMS", "trebuchet"), ("TimesNewRomanPSMT", "times"))
HELDOUT = (("Verdana", "verdana"),)


def collision_metrics(reference: np.ndarray, grid: np.ndarray, threshold: int) -> dict[str, float | int]:
    """Measure the fixed binary policy across every phase without an oracle."""
    matches = tests = intersections = unions = 0
    for phase in range(PHASE_COUNT):
        y = slice(phase * 70, (phase + 1) * 70)
        target = reference[y] > 0
        candidate = grid[y] >= threshold
        matched, total = tiled_collision_probe_agreement(target, candidate, 80)
        matches += matched
        tests += total
        intersections += int(np.count_nonzero(target & candidate))
        unions += int(np.count_nonzero(target | candidate))
    return {
        "collision_agreement": matches / tests if tests else 1.0,
        "probe_mismatches": tests - matches,
        "binary_iou": intersections / unions if unions else 1.0,
    }


def aggregate_metrics(metrics: list[dict[str, float | int]]) -> dict[str, float | int]:
    """Aggregate by exact mismatch count, never by rounded agreement."""
    total_mismatches = sum(int(metric["probe_mismatches"]) for metric in metrics)
    return {
        "total_mismatches": total_mismatches,
        "mean_collision_agreement": float(np.mean([float(metric["collision_agreement"]) for metric in metrics])),
        "mean_binary_iou": float(np.mean([float(metric["binary_iou"]) for metric in metrics])),
    }


def _load_samples(root: Path, families: tuple[tuple[str, str], ...]) -> dict[str, tuple[np.ndarray, dict[int, np.ndarray]]]:
    samples = {}
    for name, slug in families:
        reference = np.asarray(Image.open(root / f"photoshop_{slug}_strong.png").convert("RGBA"))[:, :, 3]
        grids = {supersample: render_grid(get_font_path(name), supersample) for supersample in SUPERSAMPLES}
        samples[slug] = (reference, grids)
    return samples


def _evaluate_policy(samples: dict[str, tuple[np.ndarray, dict[int, np.ndarray]]], supersample: int, threshold: int) -> dict:
    per_font = {
        slug: collision_metrics(reference, grids[supersample], threshold)
        for slug, (reference, grids) in samples.items()
    }
    return {"aggregate": aggregate_metrics(list(per_font.values())), "per_font": per_font}


def build_global_holdout(
    root: Path = Path("tmp/cooltype_glyph_grid"),
    output_path: Path = DEFAULT_OUTPUT,
) -> dict:
    discovery = _load_samples(root, DISCOVERY)
    validation = _load_samples(root, VALIDATION)
    heldout = _load_samples(root, HELDOUT)
    candidates = []
    for supersample in SUPERSAMPLES:
        for threshold in THRESHOLDS:
            discovery_result = _evaluate_policy(discovery, supersample, threshold)
            candidates.append({
                "supersample": supersample,
                "threshold": threshold,
                "discovery": discovery_result,
            })
    candidates.sort(key=lambda item: (
        item["discovery"]["aggregate"]["total_mismatches"],
        -item["discovery"]["aggregate"]["mean_binary_iou"],
        item["supersample"],
        item["threshold"],
    ))
    selected = candidates[0]
    supersample, threshold = selected["supersample"], selected["threshold"]
    validation_result = _evaluate_policy(validation, supersample, threshold)
    heldout_result = _evaluate_policy(heldout, supersample, threshold)
    report = {
        "schema": "cooltype-scan-converter-global-holdout-v1",
        "selection_protocol": "discovery_only; validation_and_heldout_not_used_for_policy_selection",
        "discovery_families": [name for name, _ in DISCOVERY],
        "validation_families": [name for name, _ in VALIDATION],
        "heldout_families": [name for name, _ in HELDOUT],
        "selected_policy": {"supersample": supersample, "threshold": threshold},
        "discovery": selected["discovery"],
        "validation": validation_result,
        "heldout": heldout_result,
        "decision": (
            "accepted_zero_mismatch_all_independent_sets"
            if not selected["discovery"]["aggregate"]["total_mismatches"]
            and not validation_result["aggregate"]["total_mismatches"]
            and not heldout_result["aggregate"]["total_mismatches"]
            else "rejected_nonzero_direct_scan_policy"
        ),
        "candidates": candidates,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    print(json.dumps(build_global_holdout(), indent=2))


if __name__ == "__main__":
    main()
