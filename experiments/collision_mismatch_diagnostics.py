"""Aggregate CoolType collision mismatch diagnostics.

This module is intentionally experimental/offline.  It never talks to
Photoshop and never changes the production export path; it only summarizes
existing holdout reports so the next raster/collision corrections can target
the worst glyph/phase/split residuals first.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


DEFAULT_REPORT = Path("tmp/cooltype_glyph_grid/binary_fine_grid_edge_holdout.json")
DEFAULT_OUTPUT = Path("tmp/cooltype_glyph_grid/collision_mismatch_diagnostics.json")


def _model_splits(report: dict[str, Any]) -> list[str]:
    return sorted(
        key
        for key, value in report.items()
        if key.endswith("_model") and isinstance(value, dict) and "probe_mismatches" in value
    )


def _split_mismatches(report: dict[str, Any], split: str) -> int:
    value = report.get(split, {})
    if not isinstance(value, dict):
        return 0
    return int(value.get("probe_mismatches", 0) or 0)


def aggregate_mismatch_diagnostics(report: dict[str, Any]) -> dict[str, Any]:
    """Return deterministic split/glyph/phase mismatch diagnostics."""

    model_splits = _model_splits(report)
    mismatch_diagnostics = report.get("mismatch_diagnostics", {})
    if not isinstance(mismatch_diagnostics, dict):
        mismatch_diagnostics = {}

    glyph_counts: Counter[str] = Counter()
    phase_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    direction_counts: Counter[str] = Counter()
    glyph_direction_counts: dict[str, Counter[str]] = defaultdict(Counter)
    split_direction_counts: dict[str, Counter[str]] = defaultdict(Counter)
    glyph_splits: dict[str, set[str]] = defaultdict(set)
    missing_diagnostics: list[str] = []

    for split in model_splits:
        split_counts[split] = _split_mismatches(report, split)
        diagnostics = mismatch_diagnostics.get(split)
        if not isinstance(diagnostics, dict):
            if split_counts[split]:
                missing_diagnostics.append(split)
            continue
        tiles = diagnostics.get("tiles", [])
        if not isinstance(tiles, list):
            if split_counts[split]:
                missing_diagnostics.append(split)
            continue
        for tile in tiles:
            if not isinstance(tile, dict):
                continue
            mismatches = int(tile.get("probe_mismatches", 0) or 0)
            if mismatches <= 0:
                continue
            glyph = str(tile.get("glyph", ""))
            phase = str(tile.get("phase", ""))
            extra_pixels = int(tile.get("extra_pixels", 0) or 0)
            missing_pixels = int(tile.get("missing_pixels", 0) or 0)
            if extra_pixels > 0 and missing_pixels > 0:
                direction = "mixed_edge"
            elif extra_pixels > 0:
                direction = "model_too_large"
            elif missing_pixels > 0:
                direction = "model_too_small"
            else:
                direction = "decision_only"
            glyph_counts[glyph] += mismatches
            phase_counts[phase] += mismatches
            direction_counts[direction] += mismatches
            glyph_direction_counts[glyph][direction] += mismatches
            split_direction_counts[split][direction] += mismatches
            glyph_splits[glyph].add(split)

    total_model_mismatches = sum(split_counts.values())
    total_diagnosed_mismatches = sum(glyph_counts.values())
    worst_split = max(split_counts.items(), key=lambda item: (item[1], item[0]), default=(None, 0))

    def ranked(counter: Counter[str], *, with_splits: bool = False) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for key, count in sorted(counter.items(), key=lambda item: (-item[1], item[0])):
            row: dict[str, Any] = {"key": key, "probe_mismatches": int(count)}
            if with_splits:
                row["splits"] = sorted(glyph_splits.get(key, set()))
                row["directions"] = dict(
                    sorted(glyph_direction_counts.get(key, Counter()).items())
                )
            rows.append(row)
        return rows

    dominant_glyph_routes: list[dict[str, Any]] = []
    for glyph, counter in glyph_direction_counts.items():
        total = sum(counter.values())
        if total <= 0:
            continue
        direction, count = max(counter.items(), key=lambda item: (item[1], item[0]))
        dominant_glyph_routes.append({
            "glyph": glyph,
            "dominant_direction": direction,
            "dominant_mismatches": int(count),
            "total_mismatches": int(total),
            "dominance": count / total,
            "splits": sorted(glyph_splits.get(glyph, set())),
        })
    dominant_glyph_routes.sort(
        key=lambda row: (-row["total_mismatches"], -row["dominance"], row["glyph"])
    )

    return {
        "schema": "cooltype-collision-mismatch-diagnostics-v1",
        "source": str(DEFAULT_REPORT).replace("\\", "/"),
        "model_splits": model_splits,
        "total_model_mismatches": int(total_model_mismatches),
        "total_diagnosed_mismatches": int(total_diagnosed_mismatches),
        "underdocumented_mismatches": int(total_model_mismatches - total_diagnosed_mismatches),
        "worst_split": {"name": worst_split[0], "probe_mismatches": int(worst_split[1])},
        "split_mismatches": dict(sorted(split_counts.items())),
        "direction_mismatches": dict(sorted(direction_counts.items())),
        "split_direction_mismatches": {
            split: dict(sorted(counter.items()))
            for split, counter in sorted(split_direction_counts.items())
        },
        "worst_glyphs": ranked(glyph_counts, with_splits=True),
        "worst_phases": ranked(phase_counts),
        "dominant_glyph_routes": dominant_glyph_routes,
        "missing_diagnostics_for_splits": missing_diagnostics,
    }


def build_diagnostics(report_path: Path = DEFAULT_REPORT, output_path: Path = DEFAULT_OUTPUT) -> dict[str, Any]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    diagnostics = aggregate_mismatch_diagnostics(report)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(diagnostics, indent=2, ensure_ascii=False), encoding="utf-8")
    return diagnostics


def main() -> None:
    print(json.dumps(build_diagnostics(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
