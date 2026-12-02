"""Plan controlled coverage expansion from mismatch bounding boxes.

This is an offline diagnostic layer.  It consumes mismatch details already
collected from Photoshop-derived holdout reports and identifies glyphs whose
errors are pure ``model_too_small``.  Those glyphs are the only ones allowed to
become coverage-expansion candidates; mixed-edge glyphs remain blocked until
the phase/coverage filter is understood.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


DEFAULT_REPORT = Path("tmp/cooltype_glyph_grid/binary_fine_grid_edge_holdout.json")
DEFAULT_OUTPUT = Path("tmp/cooltype_glyph_grid/collision_coverage_gap_plan.json")


def _direction_for_tile(tile: dict[str, Any]) -> str:
    extra_pixels = int(tile.get("extra_pixels", 0) or 0)
    missing_pixels = int(tile.get("missing_pixels", 0) or 0)
    if extra_pixels > 0 and missing_pixels > 0:
        return "mixed_edge"
    if extra_pixels > 0:
        return "model_too_large"
    if missing_pixels > 0:
        return "model_too_small"
    return "decision_only"


def _edge_contact(bbox: list[int] | None, target_bbox: list[int] | None) -> list[str]:
    if bbox is None or target_bbox is None:
        return []
    left, top, right, bottom = bbox
    target_left, target_top, target_right, target_bottom = target_bbox
    contacts = []
    if left <= target_left:
        contacts.append("left")
    if top <= target_top:
        contacts.append("top")
    if right >= target_right:
        contacts.append("right")
    if bottom >= target_bottom:
        contacts.append("bottom")
    return contacts


def build_coverage_gap_plan(
    report_path: Path = DEFAULT_REPORT,
    output_path: Path = DEFAULT_OUTPUT,
) -> dict[str, Any]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    diagnostics = report.get("mismatch_diagnostics", {})
    if not isinstance(diagnostics, dict):
        diagnostics = {}

    glyph_direction_counts: dict[str, Counter[str]] = defaultdict(Counter)
    glyph_phase_counts: dict[str, Counter[str]] = defaultdict(Counter)
    glyph_edge_counts: dict[str, Counter[str]] = defaultdict(Counter)
    glyph_split_counts: dict[str, Counter[str]] = defaultdict(Counter)
    glyph_missing_pixels: Counter[str] = Counter()
    glyph_mismatches: Counter[str] = Counter()
    blocked_glyphs: set[str] = set()

    for split, split_diagnostics in diagnostics.items():
        if not isinstance(split_diagnostics, dict):
            continue
        tiles = split_diagnostics.get("tiles", [])
        if not isinstance(tiles, list):
            continue
        for tile in tiles:
            if not isinstance(tile, dict):
                continue
            glyph = str(tile.get("glyph", ""))
            mismatches = int(tile.get("probe_mismatches", 0) or 0)
            missing_pixels = int(tile.get("missing_pixels", 0) or 0)
            if mismatches <= 0:
                continue
            direction = _direction_for_tile(tile)
            glyph_direction_counts[glyph][direction] += mismatches
            glyph_phase_counts[glyph][str(tile.get("phase", ""))] += mismatches
            glyph_split_counts[glyph][split] += mismatches
            glyph_missing_pixels[glyph] += missing_pixels
            glyph_mismatches[glyph] += mismatches
            for edge in _edge_contact(tile.get("missing_bbox"), tile.get("target_bbox")):
                glyph_edge_counts[glyph][edge] += mismatches
            if direction != "model_too_small":
                blocked_glyphs.add(glyph)

    candidates = []
    blocked = []
    for glyph, mismatches in sorted(glyph_mismatches.items(), key=lambda item: (-item[1], item[0])):
        row = {
            "glyph": glyph,
            "probe_mismatches": int(mismatches),
            "missing_pixels": int(glyph_missing_pixels[glyph]),
            "directions": dict(sorted(glyph_direction_counts[glyph].items())),
            "splits": dict(sorted(glyph_split_counts[glyph].items())),
            "phases": dict(sorted(glyph_phase_counts[glyph].items(), key=lambda item: (-item[1], int(item[0]) if item[0].isdigit() else 999))),
            "edge_contacts": dict(sorted(glyph_edge_counts[glyph].items(), key=lambda item: (-item[1], item[0]))),
        }
        if glyph in blocked_glyphs:
            row["blocked_reason"] = "contains_non_model_too_small_errors"
            blocked.append(row)
        else:
            row["proposed_action"] = "coverage_expansion_candidate"
            row["gate"] = "must_reduce_this_glyph_without_increasing_any_other_split"
            candidates.append(row)

    result = {
        "schema": "cooltype-collision-coverage-gap-plan-v1",
        "source": str(report_path).replace("\\", "/"),
        "candidates": candidates,
        "blocked": blocked,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main() -> None:
    print(json.dumps(build_coverage_gap_plan(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
