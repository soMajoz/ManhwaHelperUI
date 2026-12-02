"""Summarize phase-local residual patterns for CoolType collision parity.

This module consumes the existing binary holdout report and turns mismatch
tiles into phase/glyph residual classes.  It deliberately avoids applying any
fix.  The goal is to tell the next experiment whether a mismatch looks like an
outer bbox edge gap, an interior coverage-filter error, or a mixed residual
that should not be tuned with thresholds/dilation.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


DEFAULT_REPORT = Path("tmp/cooltype_glyph_grid/binary_fine_grid_edge_holdout.json")
DEFAULT_OUTPUT = Path("tmp/cooltype_glyph_grid/collision_phase_residual_plan.json")


def bbox_offsets(inner_bbox: list[int] | None, target_bbox: list[int] | None) -> dict[str, int] | None:
    """Return bbox offsets relative to target bbox.

    ``left``/``top`` are positive when the residual starts inside the target;
    ``right``/``bottom`` are positive when the residual ends before the target
    edge.  A zero on an edge means the residual touches that target edge.
    """

    if inner_bbox is None or target_bbox is None:
        return None
    left, top, right, bottom = inner_bbox
    target_left, target_top, target_right, target_bottom = target_bbox
    return {
        "left": int(left - target_left),
        "top": int(top - target_top),
        "right": int(target_right - right),
        "bottom": int(target_bottom - bottom),
    }


def residual_class(tile: dict[str, Any]) -> str:
    extra_pixels = int(tile.get("extra_pixels", 0) or 0)
    missing_pixels = int(tile.get("missing_pixels", 0) or 0)
    missing_offsets = bbox_offsets(tile.get("missing_bbox"), tile.get("target_bbox"))
    extra_offsets = bbox_offsets(tile.get("extra_bbox"), tile.get("target_bbox"))
    if extra_pixels > 0 and missing_pixels > 0:
        return "mixed_interior_filter" if missing_offsets and min(missing_offsets.values()) > 0 else "mixed_edge_filter"
    if missing_pixels > 0:
        if missing_offsets and min(missing_offsets.values()) > 0:
            return "missing_interior_coverage"
        return "missing_edge_coverage"
    if extra_pixels > 0:
        if extra_offsets and min(extra_offsets.values()) > 0:
            return "extra_interior_coverage"
        return "extra_edge_coverage"
    return "decision_only"


def build_phase_residual_plan(
    report_path: Path = DEFAULT_REPORT,
    output_path: Path = DEFAULT_OUTPUT,
) -> dict[str, Any]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    diagnostics = report.get("mismatch_diagnostics", {})
    if not isinstance(diagnostics, dict):
        diagnostics = {}

    class_counts: Counter[str] = Counter()
    glyph_class_counts: dict[str, Counter[str]] = defaultdict(Counter)
    phase_class_counts: dict[str, Counter[str]] = defaultdict(Counter)
    split_class_counts: dict[str, Counter[str]] = defaultdict(Counter)
    glyph_phase_counts: dict[str, Counter[str]] = defaultdict(Counter)
    examples: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for split, split_diagnostics in diagnostics.items():
        if not isinstance(split_diagnostics, dict):
            continue
        tiles = split_diagnostics.get("tiles", [])
        if not isinstance(tiles, list):
            continue
        for tile in tiles:
            if not isinstance(tile, dict):
                continue
            mismatches = int(tile.get("probe_mismatches", 0) or 0)
            if mismatches <= 0:
                continue
            glyph = str(tile.get("glyph", ""))
            phase = str(tile.get("phase", ""))
            klass = residual_class(tile)
            class_counts[klass] += mismatches
            glyph_class_counts[glyph][klass] += mismatches
            phase_class_counts[phase][klass] += mismatches
            split_class_counts[split][klass] += mismatches
            glyph_phase_counts[glyph][phase] += mismatches
            if len(examples[klass]) < 5:
                examples[klass].append({
                    "split": split,
                    "glyph": glyph,
                    "phase": tile.get("phase"),
                    "probe_mismatches": mismatches,
                    "extra_pixels": int(tile.get("extra_pixels", 0) or 0),
                    "missing_pixels": int(tile.get("missing_pixels", 0) or 0),
                    "missing_offsets": bbox_offsets(tile.get("missing_bbox"), tile.get("target_bbox")),
                    "extra_offsets": bbox_offsets(tile.get("extra_bbox"), tile.get("target_bbox")),
                })

    glyph_plan = []
    for glyph, counter in glyph_class_counts.items():
        total = sum(counter.values())
        dominant_class, dominant_count = max(counter.items(), key=lambda item: (item[1], item[0]))
        if dominant_class.endswith("_interior_coverage") or dominant_class == "mixed_interior_filter":
            action = "fit_phase_local_coverage_filter"
        elif dominant_class.endswith("_edge_coverage"):
            action = "probe_edge_rounding_before_any_expansion"
        elif dominant_class == "mixed_edge_filter":
            action = "separate_extra_vs_missing_phase_filter"
        else:
            action = "inspect_collision_policy"
        glyph_plan.append({
            "glyph": glyph,
            "total_mismatches": int(total),
            "dominant_class": dominant_class,
            "dominant_mismatches": int(dominant_count),
            "dominance": dominant_count / total,
            "classes": dict(sorted(counter.items())),
            "phases": dict(sorted(glyph_phase_counts[glyph].items(), key=lambda item: (-item[1], int(item[0]) if item[0].isdigit() else 999))),
            "recommended_next_probe": action,
        })
    glyph_plan.sort(key=lambda item: (-item["total_mismatches"], item["glyph"]))

    result = {
        "schema": "cooltype-collision-phase-residual-plan-v1",
        "source": str(report_path).replace("\\", "/"),
        "class_counts": dict(sorted(class_counts.items())),
        "glyph_plan": glyph_plan,
        "phase_class_counts": {
            phase: dict(sorted(counter.items()))
            for phase, counter in sorted(phase_class_counts.items(), key=lambda item: int(item[0]) if item[0].isdigit() else 999)
        },
        "split_class_counts": {
            split: dict(sorted(counter.items()))
            for split, counter in sorted(split_class_counts.items())
        },
        "examples": dict(examples),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main() -> None:
    print(json.dumps(build_phase_residual_plan(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
