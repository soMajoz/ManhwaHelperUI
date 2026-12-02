import json

from experiments.collision_phase_residual_plan import bbox_offsets, build_phase_residual_plan, residual_class


def test_bbox_offsets_are_relative_to_target_edges():
    assert bbox_offsets([12, 15, 18, 30], [10, 10, 20, 40]) == {
        "left": 2,
        "top": 5,
        "right": 2,
        "bottom": 10,
    }


def test_residual_class_separates_edge_and_interior_cases():
    assert residual_class({
        "missing_pixels": 1,
        "missing_bbox": [10, 15, 11, 16],
        "target_bbox": [10, 10, 20, 20],
    }) == "missing_edge_coverage"
    assert residual_class({
        "missing_pixels": 1,
        "missing_bbox": [12, 15, 13, 16],
        "target_bbox": [10, 10, 20, 20],
    }) == "missing_interior_coverage"
    assert residual_class({
        "extra_pixels": 1,
        "missing_pixels": 1,
        "missing_bbox": [12, 12, 13, 13],
        "extra_bbox": [14, 14, 15, 15],
        "target_bbox": [10, 10, 20, 20],
    }) == "mixed_interior_filter"


def test_build_phase_residual_plan_groups_glyphs_and_classes(tmp_path):
    report = {
        "mismatch_diagnostics": {
            "validation_model": {
                "tiles": [
                    {
                        "glyph": "A",
                        "phase": 3,
                        "probe_mismatches": 2,
                        "missing_pixels": 2,
                        "missing_bbox": [10, 12, 11, 14],
                        "target_bbox": [10, 10, 20, 20],
                    },
                    {
                        "glyph": "B",
                        "phase": 4,
                        "probe_mismatches": 1,
                        "extra_pixels": 1,
                        "missing_pixels": 1,
                        "extra_bbox": [12, 12, 13, 13],
                        "missing_bbox": [14, 14, 15, 15],
                        "target_bbox": [10, 10, 20, 20],
                    },
                ]
            }
        }
    }
    source = tmp_path / "report.json"
    output = tmp_path / "phase_plan.json"
    source.write_text(json.dumps(report), encoding="utf-8")

    plan = build_phase_residual_plan(source, output)

    assert output.exists()
    assert plan["class_counts"] == {"missing_edge_coverage": 2, "mixed_interior_filter": 1}
    assert plan["glyph_plan"][0]["glyph"] == "A"
    assert plan["glyph_plan"][0]["recommended_next_probe"] == "probe_edge_rounding_before_any_expansion"
