import json

from experiments.collision_filter_training_plan import build_filter_training_plan


def test_build_filter_training_plan_requires_add_and_remove_after_zero_oracle(tmp_path):
    phase = {
        "glyph_plan": [
            {"glyph": "?", "total_mismatches": 3, "dominant_class": "mixed_interior_filter", "recommended_next_probe": "fit_phase_local_coverage_filter"},
            {"glyph": "1", "total_mismatches": 1, "dominant_class": "missing_edge_coverage", "recommended_next_probe": "probe_edge_rounding_before_any_expansion"},
        ]
    }
    oracle = {
        "candidates": [
            {"name": "full", "total_mismatches": 0, "delta_total_mismatches": -4, "reaches_zero": True},
        ]
    }
    phase_path = tmp_path / "phase.json"
    oracle_path = tmp_path / "oracle.json"
    output_path = tmp_path / "plan.json"
    phase_path.write_text(json.dumps(phase), encoding="utf-8")
    oracle_path.write_text(json.dumps(oracle), encoding="utf-8")

    plan = build_filter_training_plan(phase_path, oracle_path, output_path)

    assert output_path.exists()
    assert plan["oracle_conclusion"] == "coverage_filter_add_remove_is_sufficient_for_current_splits"
    assert plan["required_filter_outputs"] == ["add_missing_probability", "remove_extra_probability"]
    assert plan["prioritized_glyphs"][0]["training_task"] == "predict_add_and_remove_pixels"
    assert plan["prioritized_glyphs"][1]["training_task"] == "predict_add_pixels_near_edge"
    assert not plan["release_safe"]
