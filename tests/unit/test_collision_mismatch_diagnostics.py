from experiments.collision_mismatch_diagnostics import aggregate_mismatch_diagnostics


def test_aggregate_mismatch_diagnostics_ranks_glyphs_phases_and_splits():
    report = {
        "alpha_model": {"probe_mismatches": 3},
        "beta_model": {"probe_mismatches": 5},
        "baseline": {"probe_mismatches": 99},
        "mismatch_diagnostics": {
            "alpha_model": {
                "tiles": [
                    {"glyph": "A", "phase": 1, "probe_mismatches": 2},
                    {"glyph": "B", "phase": 2, "probe_mismatches": 1, "missing_pixels": 3},
                ]
            },
            "beta_model": {
                "tiles": [
                    {"glyph": "A", "phase": 2, "probe_mismatches": 5, "extra_pixels": 2},
                ]
            },
        },
    }

    diagnostics = aggregate_mismatch_diagnostics(report)

    assert diagnostics["total_model_mismatches"] == 8
    assert diagnostics["total_diagnosed_mismatches"] == 8
    assert diagnostics["worst_split"] == {"name": "beta_model", "probe_mismatches": 5}
    assert diagnostics["worst_glyphs"][0] == {
        "key": "A",
        "probe_mismatches": 7,
        "directions": {"decision_only": 2, "model_too_large": 5},
        "splits": ["alpha_model", "beta_model"],
    }
    assert diagnostics["worst_phases"][0] == {"key": "2", "probe_mismatches": 6}
    assert diagnostics["direction_mismatches"] == {
        "decision_only": 2,
        "model_too_large": 5,
        "model_too_small": 1,
    }
    assert diagnostics["dominant_glyph_routes"][0]["glyph"] == "A"
    assert diagnostics["dominant_glyph_routes"][0]["dominant_direction"] == "model_too_large"


def test_aggregate_mismatch_diagnostics_flags_missing_split_tiles():
    report = {
        "alpha_model": {"probe_mismatches": 2},
        "beta_model": {"probe_mismatches": 0},
        "mismatch_diagnostics": {},
    }

    diagnostics = aggregate_mismatch_diagnostics(report)

    assert diagnostics["total_model_mismatches"] == 2
    assert diagnostics["total_diagnosed_mismatches"] == 0
    assert diagnostics["underdocumented_mismatches"] == 2
    assert diagnostics["missing_diagnostics_for_splits"] == ["alpha_model"]
