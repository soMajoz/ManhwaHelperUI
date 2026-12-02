import json

from experiments.collision_glyph_route_ablation import (
    _glyph_for_tile,
    _total_mismatches,
    build_glyph_route_plan_from_report,
)
from experiments.cooltype_compat_lab import GLYPH_GRID_TEXT, SPARSE_GLYPH_GRID_TEXT


def test_glyph_for_tile_uses_dense_and_sparse_atlas_order():
    assert _glyph_for_tile(0, sparse=False) == GLYPH_GRID_TEXT[0]
    assert _glyph_for_tile(len(GLYPH_GRID_TEXT), sparse=False) == GLYPH_GRID_TEXT[0]
    assert _glyph_for_tile(4, sparse=True) == SPARSE_GLYPH_GRID_TEXT[4]


def test_total_mismatches_sums_named_splits_only():
    metrics = {
        "validation": {"probe_mismatches": 3},
        "heldout": {"probe_mismatches": 7},
        "ignored": {"probe_mismatches": 100},
    }

    assert _total_mismatches(metrics, ("validation", "heldout")) == 10


def test_build_glyph_route_plan_from_report_marks_safe_and_mixed_routes(tmp_path):
    report = {
        "mismatch_diagnostics": {
            "validation_model": {
                "tiles": [
                    {"glyph": "A", "probe_mismatches": 2, "missing_pixels": 3},
                    {"glyph": "B", "probe_mismatches": 1, "extra_pixels": 1, "missing_pixels": 1},
                ]
            },
            "heldout_model": {
                "tiles": [
                    {"glyph": "A", "probe_mismatches": 4, "missing_pixels": 5},
                ]
            },
        }
    }
    source = tmp_path / "report.json"
    output = tmp_path / "route_plan.json"
    source.write_text(json.dumps(report), encoding="utf-8")

    plan = build_glyph_route_plan_from_report(source, output)

    assert output.exists()
    assert plan["route_plan"][0]["glyph"] == "A"
    assert plan["route_plan"][0]["safe_to_autotune_threshold"]
    assert plan["route_plan"][0]["proposed_action"] == "lower_threshold_or_expand_coverage_for_glyph"
    assert plan["route_plan"][1]["glyph"] == "B"
    assert not plan["route_plan"][1]["safe_to_autotune_threshold"]
