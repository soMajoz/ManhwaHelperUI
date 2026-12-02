import json

from experiments.collision_coverage_gap_plan import _edge_contact, build_coverage_gap_plan


def test_edge_contact_detects_missing_bbox_touching_target_edges():
    assert _edge_contact([0, 5, 3, 10], [0, 0, 20, 10]) == ["left", "bottom"]


def test_build_coverage_gap_plan_blocks_mixed_and_accepts_pure_small(tmp_path):
    report = {
        "mismatch_diagnostics": {
            "validation_model": {
                "tiles": [
                    {
                        "glyph": "A",
                        "phase": 3,
                        "probe_mismatches": 2,
                        "missing_pixels": 5,
                        "missing_bbox": [0, 5, 3, 10],
                        "target_bbox": [0, 0, 20, 10],
                    },
                    {
                        "glyph": "B",
                        "phase": 4,
                        "probe_mismatches": 1,
                        "missing_pixels": 1,
                        "extra_pixels": 1,
                        "missing_bbox": [2, 2, 4, 4],
                        "target_bbox": [0, 0, 20, 10],
                    },
                ]
            }
        }
    }
    source = tmp_path / "report.json"
    output = tmp_path / "coverage_plan.json"
    source.write_text(json.dumps(report), encoding="utf-8")

    plan = build_coverage_gap_plan(source, output)

    assert output.exists()
    assert plan["candidates"][0]["glyph"] == "A"
    assert plan["candidates"][0]["edge_contacts"] == {"bottom": 2, "left": 2}
    assert plan["blocked"][0]["glyph"] == "B"
    assert plan["blocked"][0]["blocked_reason"] == "contains_non_model_too_small_errors"
