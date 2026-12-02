import pytest
import json

from experiments.collision_expert_gate import build_gate as build_collision_expert_gate
from experiments.binary_fine_grid_edge_holdout import mismatch_summary, mismatch_tiles
from experiments.cooltype_compat_lab import SPARSE_GLYPH_GRID_TEXT
from experiments.final_parity_gate import (
    build_gate,
    boundary_filter_ablation_status,
    collision_status,
    coverage_expansion_ablation_status,
    coverage_gap_status,
    dual_filter_ablation_status,
    filter_training_plan_status,
    has_exact_font_identity_manifest,
    has_exact_phase_profile_identity_manifest,
    fresh_frame_status,
    has_structurally_valid_font_identity_manifest,
    oracle_patch_ablation_status,
    phase_local_residual_ablation_status,
    scan_converter_global_holdout_status,
    phase_residual_status,
    require_release,
)
from experiments.local_cooltype_api import FontFaceIdentity
from utils.font_registry import get_font_path


def test_release_gate_is_fail_closed():
    gate = {"passed": False, "checks": {"collision_decisions_100pct": False}}
    with pytest.raises(RuntimeError, match="collision_decisions_100pct"):
        require_release(gate)


def test_font_identity_manifest_gate_is_fail_closed(tmp_path):
    assert not has_exact_font_identity_manifest(tmp_path)
    root = tmp_path / "cooltype_glyph_grid"
    root.mkdir()
    (root / "font_identity_manifest.json").write_text('{"schema":"cooltype-font-identity-manifest-v1","fonts": []}', encoding="utf-8")
    assert not has_exact_font_identity_manifest(tmp_path)


def test_font_identity_structural_gate_does_not_verify_checksum(tmp_path):
    root = tmp_path / "cooltype_glyph_grid"
    root.mkdir()
    (root / "font_identity_manifest.json").write_text(
        """{
          "schema": "cooltype-font-identity-manifest-v1",
          "fonts": [{
            "path": "C:/Windows/Fonts/arial.ttf",
            "face_index": 0,
            "postscript_name": "ArialMT",
            "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "units_per_em": 2048
          }]
        }""",
        encoding="utf-8",
    )
    assert has_structurally_valid_font_identity_manifest(tmp_path)
    assert not has_exact_font_identity_manifest(tmp_path)


def test_font_identity_release_gate_accepts_verified_faces(tmp_path):
    identity = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    root = tmp_path / "cooltype_glyph_grid"
    root.mkdir()
    (root / "font_identity_manifest.json").write_text(json.dumps({
        "schema": "cooltype-font-identity-manifest-v1",
        "fonts": [{
            "path": identity.path,
            "face_index": identity.face_index,
            "postscript_name": identity.postscript_name,
            "sha256": identity.sha256,
            "units_per_em": identity.units_per_em,
        }],
    }), encoding="utf-8")
    assert has_exact_font_identity_manifest(tmp_path)


def test_phase_profile_identity_manifest_gate_is_fail_closed(tmp_path):
    root = tmp_path / "cooltype_glyph_grid"
    root.mkdir()
    assert not has_exact_phase_profile_identity_manifest(tmp_path)
    (root / "phase_profile_identity_manifest.json").write_text(
        '{"schema":"cooltype-phase-profile-identity-manifest-v1","profiles":[]}',
        encoding="utf-8",
    )
    assert not has_exact_phase_profile_identity_manifest(tmp_path)


def test_phase_profile_identity_manifest_gate_accepts_exact_profile_key(tmp_path):
    identity = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    root = tmp_path / "cooltype_glyph_grid"
    root.mkdir()
    (root / "font_identity_manifest.json").write_text(json.dumps({
        "schema": "cooltype-font-identity-manifest-v1",
        "fonts": [{
            "path": identity.path,
            "face_index": identity.face_index,
            "postscript_name": identity.postscript_name,
            "sha256": identity.sha256,
            "units_per_em": identity.units_per_em,
        }],
    }), encoding="utf-8")
    (root / "phase_profile_identity_manifest.json").write_text(json.dumps({
        "schema": "cooltype-phase-profile-identity-manifest-v2",
        "profiles": [{
            "profile_file": "arial_strong_shape_profile.json",
            "font_name": identity.postscript_name,
            "photoshop_profile": "strong",
            "font_size_pt": 30.0,
            "dpi": 72.0,
            "phase_count": 64,
            "font_identity": {
                "path": identity.path,
                "face_index": identity.face_index,
                "postscript_name": identity.postscript_name,
                "sha256": identity.sha256,
                "units_per_em": identity.units_per_em,
            },
            "runtime_profile_key": [identity.sha256, str(identity.face_index), "strong"],
            "runtime_profile_key_v2": [
                identity.sha256, str(identity.face_index), "strong", "30.000000", "72.000000",
                "100.000000", "100.000000", "0", "0", "0.000000",
            ],
            "profile_config": {
                "horizontal_scale": 100.0,
                "vertical_scale": 100.0,
                "faux_bold": False,
                "faux_italic": False,
                "baseline_shift": 0.0,
            },
        }],
    }), encoding="utf-8")
    assert has_exact_phase_profile_identity_manifest(tmp_path)


def test_build_gate_reports_missing_fallback_faces(tmp_path):
    alt = tmp_path / "alt_frame_probe"
    glyph = tmp_path / "cooltype_glyph_grid"
    pixel = tmp_path / "pixel_edge_cooltype"
    alt.mkdir()
    glyph.mkdir()
    pixel.mkdir()
    (alt / "fresh_holdout_report.json").write_text(json.dumps({"max_error_px": 0.25}), encoding="utf-8")
    (alt / "wrap_report.json").write_text(json.dumps({"passed": True, "exact": 1, "cases": 1}), encoding="utf-8")
    for name in ("shadow_report.json", "glow_report.json", "mixed_styles_report.json"):
        (alt / name).write_text(json.dumps({"passed": True}), encoding="utf-8")
    (alt / "font_fallback_report.json").write_text(json.dumps({
        "passed": False,
        "missing_local_faces": ["KozGoPr6N-Regular"],
        "mappings": {"cjk": ["ArialMT", "KozGoPr6N-Regular", "ArialMT"]},
    }), encoding="utf-8")
    (pixel / "report.json").write_text(json.dumps({"heldout_result": {"collision_decision_agreement": 0.99}}), encoding="utf-8")
    gate = build_gate(tmp_path)
    assert gate["observed"]["font_fallback_missing_local_faces"] == ["KozGoPr6N-Regular"]
    assert gate["observed"]["font_fallback_mappings"]["cjk"][1] == "KozGoPr6N-Regular"


def test_fresh_frame_status_requires_post_freeze_profile_holdout(tmp_path):
    assert not fresh_frame_status(tmp_path)["passed"]


def test_collision_status_prefers_current_binary_holdout(tmp_path):
    root = tmp_path / "cooltype_glyph_grid"
    root.mkdir()
    (root / "binary_fine_grid_edge_holdout.json").write_text(json.dumps({
        "validation_model": {"collision_agreement": 0.999, "probe_mismatches": 3},
        "heldout_model": {"collision_agreement": 0.998, "probe_mismatches": 7},
    }), encoding="utf-8")
    status = collision_status(tmp_path)
    assert status["source"] == "tmp/cooltype_glyph_grid/binary_fine_grid_edge_holdout.json"
    assert status["decision_agreement"] == 0.998
    assert status["worst_split"] == "heldout_model"
    assert status["total_model_mismatches"] == 10


def test_coverage_gap_status_reports_candidates_and_blockers(tmp_path):
    root = tmp_path / "cooltype_glyph_grid"
    root.mkdir()
    (root / "collision_coverage_gap_plan.json").write_text(json.dumps({
        "candidates": [{
            "glyph": "A",
            "probe_mismatches": 2,
            "edge_contacts": {"left": 2},
            "ignored_verbose_field": True,
        }],
        "blocked": [{
            "glyph": "?",
            "probe_mismatches": 3,
            "blocked_reason": "contains_non_model_too_small_errors",
        }],
    }), encoding="utf-8")
    status = coverage_gap_status(tmp_path)
    assert status["candidate_glyphs"] == [{
        "glyph": "A",
        "probe_mismatches": 2,
        "edge_contacts": {"left": 2},
    }]
    assert status["blocked_glyphs"][0]["glyph"] == "?"


def test_coverage_expansion_ablation_status_reports_best_candidate(tmp_path):
    root = tmp_path / "cooltype_glyph_grid"
    root.mkdir()
    (root / "collision_coverage_expansion_ablation.json").write_text(json.dumps({
        "decision": "rejected_no_zero_mismatch_safe_expansion",
        "base_total_mismatches": 96,
        "candidates": [
            {
                "name": "bad",
                "total_mismatches": 120,
                "delta_total_mismatches": 24,
                "regressions": {"heldout": 1},
                "accepted": False,
            },
            {
                "name": "less_bad",
                "total_mismatches": 100,
                "delta_total_mismatches": 4,
                "regressions": {},
                "accepted": False,
            },
        ],
    }), encoding="utf-8")
    status = coverage_expansion_ablation_status(tmp_path)
    assert status["decision"] == "rejected_no_zero_mismatch_safe_expansion"
    assert status["base_total_mismatches"] == 96
    assert status["best_candidate"]["name"] == "less_bad"
    assert status["best_candidate"]["delta_total_mismatches"] == 4


def test_phase_residual_status_reports_compact_plan(tmp_path):
    root = tmp_path / "cooltype_glyph_grid"
    root.mkdir()
    (root / "collision_phase_residual_plan.json").write_text(json.dumps({
        "class_counts": {"mixed_interior_filter": 3},
        "glyph_plan": [{
            "glyph": "?",
            "total_mismatches": 3,
            "dominant_class": "mixed_interior_filter",
            "recommended_next_probe": "fit_phase_local_coverage_filter",
            "verbose": "ignored",
        }],
    }), encoding="utf-8")
    status = phase_residual_status(tmp_path)
    assert status["class_counts"] == {"mixed_interior_filter": 3}
    assert status["glyph_plan"] == [{
        "glyph": "?",
        "total_mismatches": 3,
        "dominant_class": "mixed_interior_filter",
        "recommended_next_probe": "fit_phase_local_coverage_filter",
    }]


def test_oracle_patch_ablation_status_reports_best_candidate(tmp_path):
    root = tmp_path / "cooltype_glyph_grid"
    root.mkdir()
    (root / "collision_oracle_patch_ablation.json").write_text(json.dumps({
        "decision": "oracle_filter_patch_reaches_zero",
        "base_total_mismatches": 96,
        "candidates": [
            {"name": "edge", "total_mismatches": 64, "delta_total_mismatches": -32, "reaches_zero": False},
            {"name": "full", "total_mismatches": 0, "delta_total_mismatches": -96, "reaches_zero": True},
        ],
    }), encoding="utf-8")
    status = oracle_patch_ablation_status(tmp_path)
    assert status["decision"] == "oracle_filter_patch_reaches_zero"
    assert status["base_total_mismatches"] == 96
    assert status["best_candidate"] == {
        "name": "full",
        "total_mismatches": 0,
        "delta_total_mismatches": -96,
        "reaches_zero": True,
    }


def test_filter_training_plan_status_reports_compact_outputs(tmp_path):
    root = tmp_path / "cooltype_glyph_grid"
    root.mkdir()
    (root / "collision_filter_training_plan.json").write_text(json.dumps({
        "oracle_conclusion": "coverage_filter_add_remove_is_sufficient_for_current_splits",
        "required_filter_outputs": ["add_missing_probability", "remove_extra_probability"],
        "release_safe": False,
        "prioritized_glyphs": [{
            "glyph": "?",
            "training_task": "predict_add_and_remove_pixels",
            "total_mismatches": 39,
            "verbose": "ignored",
        }],
    }), encoding="utf-8")
    status = filter_training_plan_status(tmp_path)
    assert status["oracle_conclusion"] == "coverage_filter_add_remove_is_sufficient_for_current_splits"
    assert status["required_filter_outputs"] == ["add_missing_probability", "remove_extra_probability"]
    assert not status["release_safe"]
    assert status["prioritized_glyphs"] == [{
        "glyph": "?",
        "training_task": "predict_add_and_remove_pixels",
        "total_mismatches": 39,
    }]


def test_dual_filter_ablation_status_reports_failed_non_oracle_candidate(tmp_path):
    root = tmp_path / "cooltype_glyph_grid"
    root.mkdir()
    (root / "collision_dual_filter_ablation.json").write_text(json.dumps({
        "decision": "rejected_no_zero_mismatch_non_oracle_filter",
        "train_add_positive_pixels": 10,
        "train_remove_positive_pixels": 2,
        "base_total_mismatches": 96,
        "best_candidate": {
            "add_threshold": 0.9,
            "remove_threshold": 0.9,
            "total_mismatches": 1249,
            "delta_total_mismatches": 1153,
            "accepted": False,
            "verbose": "ignored",
        },
    }), encoding="utf-8")
    status = dual_filter_ablation_status(tmp_path)
    assert status["decision"] == "rejected_no_zero_mismatch_non_oracle_filter"
    assert status["train_add_positive_pixels"] == 10
    assert status["train_remove_positive_pixels"] == 2
    assert status["best_candidate"] == {
        "add_threshold": 0.9,
        "remove_threshold": 0.9,
        "total_mismatches": 1249,
        "delta_total_mismatches": 1153,
        "accepted": False,
    }


def test_boundary_filter_ablation_status_keeps_heldout_out_of_selection(tmp_path):
    root = tmp_path / "cooltype_glyph_grid"
    root.mkdir()
    (root / "collision_boundary_filter_ablation.json").write_text(json.dumps({
        "decision": "rejected_no_zero_mismatch_boundary_filter",
        "selection_protocol": "validation_only; heldout_not_used_for_route_selection",
        "train_add_positive_pixels": 10,
        "train_remove_positive_pixels": 2,
        "base_validation_mismatches": 38,
        "base_heldout_mismatches": 58,
        "base_total_mismatches": 96,
        "selected_candidate": {
            "margin": 0.01,
            "add_threshold": 1.01,
            "remove_threshold": 1.01,
            "validation_mismatches": 38,
            "heldout_mismatches": 58,
            "total_mismatches": 96,
            "correction_pixels": 0,
            "is_abstention": True,
            "verbose": "ignored",
        },
    }), encoding="utf-8")
    status = boundary_filter_ablation_status(tmp_path)
    assert status["decision"] == "rejected_no_zero_mismatch_boundary_filter"
    assert status["selection_protocol"] == "validation_only; heldout_not_used_for_route_selection"
    assert status["base_total_mismatches"] == 96
    assert status["selected_candidate"] == {
        "margin": 0.01,
        "add_threshold": 1.01,
        "remove_threshold": 1.01,
        "validation_mismatches": 38,
        "heldout_mismatches": 58,
        "total_mismatches": 96,
        "correction_pixels": 0,
        "is_abstention": True,
    }


def test_phase_local_residual_status_reports_runtime_geometry_abstention(tmp_path):
    root = tmp_path / "cooltype_glyph_grid"
    root.mkdir()
    (root / "collision_phase_local_residual_ablation.json").write_text(json.dumps({
        "decision": "rejected_no_zero_mismatch_phase_local_filter",
        "selection_protocol": "validation_only; heldout_not_used_for_route_selection",
        "negative_to_positive_ratio": 32,
        "training_counts": {"1.05": {"add_positive_pixels": 10, "remove_positive_pixels": 2}},
        "base_total_mismatches": 96,
        "selected_candidate": {
            "width": 1.05,
            "add_threshold": 1.01,
            "remove_threshold": 1.01,
            "validation_mismatches": 38,
            "heldout_mismatches": 58,
            "total_mismatches": 96,
            "correction_pixels": 0,
            "is_abstention": True,
            "metrics": "ignored",
        },
    }), encoding="utf-8")
    status = phase_local_residual_ablation_status(tmp_path)
    assert status["decision"] == "rejected_no_zero_mismatch_phase_local_filter"
    assert status["negative_to_positive_ratio"] == 32
    assert status["training_counts"] == {"1.05": {"add_positive_pixels": 10, "remove_positive_pixels": 2}}
    assert status["selected_candidate"] == {
        "width": 1.05,
        "add_threshold": 1.01,
        "remove_threshold": 1.01,
        "validation_mismatches": 38,
        "heldout_mismatches": 58,
        "total_mismatches": 96,
        "correction_pixels": 0,
        "is_abstention": True,
    }


def test_scan_converter_global_holdout_status_preserves_independent_counts(tmp_path):
    root = tmp_path / "cooltype_glyph_grid"
    root.mkdir()
    (root / "scan_converter_global_holdout.json").write_text(json.dumps({
        "decision": "rejected_nonzero_direct_scan_policy",
        "selection_protocol": "discovery_only; validation_and_heldout_not_used_for_policy_selection",
        "selected_policy": {"supersample": 4, "threshold": 4},
        "discovery": {"aggregate": {"total_mismatches": 168}},
        "validation": {"aggregate": {"total_mismatches": 456}},
        "heldout": {"aggregate": {"total_mismatches": 47}},
    }), encoding="utf-8")
    status = scan_converter_global_holdout_status(tmp_path)
    assert status["selected_policy"] == {"supersample": 4, "threshold": 4}
    assert status["discovery_total_mismatches"] == 168
    assert status["validation_total_mismatches"] == 456
    assert status["heldout_total_mismatches"] == 47


def test_collision_expert_gate_requires_zero_mismatches(tmp_path):
    (tmp_path / "sans_expert_lofo.json").write_text(json.dumps({
        "external": {"verdana": {"model": {"probe_mismatches": 0}}},
        "out_of_fold": {"arial": {"probe_mismatches": 0}},
    }), encoding="utf-8")
    (tmp_path / "small_sans_expert_holdout.json").write_text(json.dumps({
        "validation_model": {"probe_mismatches": 0},
        "heldout_model": {"probe_mismatches": 2},
    }), encoding="utf-8")
    (tmp_path / "serif_expert_holdout.json").write_text(json.dumps({
        "gate_decision": "candidate_only_not_routed",
        "holdouts": {"cambria": {"model": {"probe_mismatches": 0}}},
    }), encoding="utf-8")
    gate = build_collision_expert_gate(tmp_path)
    assert not gate["passed"]
    small = next(item for item in gate["experts"] if item["expert"] == "small_sans")
    serif = next(item for item in gate["experts"] if item["expert"] == "serif")
    assert small["total_mismatches"] == 2
    assert serif["candidate_only"]
    assert not serif["ready"]


def test_sparse_mismatch_diagnostics_use_sparse_glyphs_and_phases():
    import numpy as np

    target = np.zeros((70, 80), dtype=bool)
    target[30:40, 30:40] = True
    same_as_target = target.copy()
    prediction = np.zeros((70, 80), dtype=bool)
    baseline = np.zeros((70, 80), dtype=bool)
    # Tile index 4 in sparse grid is the fifth sparse-atlas glyph at phase 0.
    rows = [(target, same_as_target, baseline) for _ in range(4)] + [(target, prediction, baseline)]
    details = mismatch_tiles(rows, 0, sparse=True)
    assert details[0]["phase"] == 0
    assert details[0]["glyph"] == SPARSE_GLYPH_GRID_TEXT[4]
    assert details[0]["missing_bbox"] == [30, 30, 40, 40]
    assert details[0]["extra_bbox"] is None
    summary = mismatch_summary(details)
    assert summary["by_glyph"][SPARSE_GLYPH_GRID_TEXT[4]] == details[0]["probe_mismatches"]
