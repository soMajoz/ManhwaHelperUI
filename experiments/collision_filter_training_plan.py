"""Build a training plan for the next non-oracle CoolType coverage filter.

The previous oracle ablation tells us whether exact add/remove operations can
explain the remaining collision mismatches.  This module turns that result and
the phase residual report into a compact, fail-closed plan for the next model:
which residual classes require add/remove prediction, and which glyph/phase
families should be prioritized.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


DEFAULT_PHASE_REPORT = Path("tmp/cooltype_glyph_grid/collision_phase_residual_plan.json")
DEFAULT_ORACLE_REPORT = Path("tmp/cooltype_glyph_grid/collision_oracle_patch_ablation.json")
DEFAULT_OUTPUT = Path("tmp/cooltype_glyph_grid/collision_filter_training_plan.json")


def _best_candidate(report: dict[str, Any]) -> dict[str, Any] | None:
    candidates = report.get("candidates", [])
    if not isinstance(candidates, list):
        return None
    valid = [item for item in candidates if isinstance(item, dict)]
    if not valid:
        return None
    return min(valid, key=lambda item: (int(item.get("total_mismatches", 10**12)), str(item.get("name", ""))))


def build_filter_training_plan(
    phase_report_path: Path = DEFAULT_PHASE_REPORT,
    oracle_report_path: Path = DEFAULT_ORACLE_REPORT,
    output_path: Path = DEFAULT_OUTPUT,
) -> dict[str, Any]:
    phase = json.loads(phase_report_path.read_text(encoding="utf-8"))
    oracle = json.loads(oracle_report_path.read_text(encoding="utf-8"))
    best = _best_candidate(oracle)
    glyph_plan = phase.get("glyph_plan", [])
    if not isinstance(glyph_plan, list):
        glyph_plan = []

    prioritized_glyphs = []
    for item in glyph_plan:
        if not isinstance(item, dict):
            continue
        dominant = str(item.get("dominant_class", ""))
        if dominant.startswith("mixed"):
            task = "predict_add_and_remove_pixels"
        elif dominant.startswith("missing"):
            task = "predict_add_pixels_near_edge"
        elif dominant.startswith("extra"):
            task = "predict_remove_pixels"
        else:
            task = "inspect_collision_policy"
        prioritized_glyphs.append({
            "glyph": item.get("glyph"),
            "total_mismatches": item.get("total_mismatches"),
            "dominant_class": dominant,
            "training_task": task,
            "recommended_next_probe": item.get("recommended_next_probe"),
        })

    reaches_zero = bool(best and best.get("reaches_zero"))
    result = {
        "schema": "cooltype-collision-filter-training-plan-v1",
        "oracle_best_candidate": best,
        "oracle_conclusion": (
            "coverage_filter_add_remove_is_sufficient_for_current_splits"
            if reaches_zero
            else "coverage_filter_or_collision_policy_still_unexplained"
        ),
        "required_filter_outputs": ["add_missing_probability", "remove_extra_probability"] if reaches_zero else [],
        "prioritized_glyphs": prioritized_glyphs,
        "release_safe": False,
        "reason": "oracle uses Photoshop target masks and is diagnostic only; next step must learn a non-oracle add/remove filter",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main() -> None:
    print(json.dumps(build_filter_training_plan(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
