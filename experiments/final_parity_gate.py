"""Fail-closed release gate for the isolated CoolType experiment."""
from __future__ import annotations

import json
from pathlib import Path

from experiments.collision_expert_gate import build_gate as build_collision_expert_gate
from experiments.context_token_parity_gate import context_visual_holdout_status
from experiments.alt_frame_profile_route import holdout_status as alt_frame_profile_holdout_status
from experiments.local_cooltype_api import FontIdentityManifest


IDENTITY_FIELDS = ("path", "face_index", "postscript_name", "sha256", "units_per_em")


def has_exact_font_identity_manifest(root: Path = Path("tmp")) -> bool:
    path = root / "cooltype_glyph_grid" / "font_identity_manifest.json"
    if not path.exists():
        return False
    try:
        FontIdentityManifest.from_file(path, verify_files=True)
    except Exception:
        return False
    return True


def has_structurally_valid_font_identity_manifest(root: Path = Path("tmp")) -> bool:
    """Cheap structural check for tests/diagnostics; release uses full verify."""
    path = root / "cooltype_glyph_grid" / "font_identity_manifest.json"
    if not path.exists():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if data.get("schema") != "cooltype-font-identity-manifest-v1":
        return False
    fonts = data.get("fonts")
    if not isinstance(fonts, list) or not fonts:
        return False
    for item in fonts:
        if not isinstance(item, dict) or any(field not in item for field in IDENTITY_FIELDS):
            return False
        if not isinstance(item["face_index"], int) or not isinstance(item["units_per_em"], int):
            return False
        if not isinstance(item["sha256"], str) or len(item["sha256"]) != 64:
            return False
        if not item["path"] or not item["postscript_name"]:
            return False
    return True


def has_exact_phase_profile_identity_manifest(root: Path = Path("tmp")) -> bool:
    path = root / "cooltype_glyph_grid" / "phase_profile_identity_manifest.json"
    if not path.exists():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        font_manifest = FontIdentityManifest.from_file(root / "cooltype_glyph_grid" / "font_identity_manifest.json", verify_files=True)
    except Exception:
        return False
    if data.get("schema") != "cooltype-phase-profile-identity-manifest-v2":
        return False
    profiles = data.get("profiles")
    if not isinstance(profiles, list) or not profiles:
        return False
    for item in profiles:
        if not isinstance(item, dict):
            return False
        identity = item.get("font_identity")
        if not isinstance(identity, dict):
            return False
        if int(item.get("phase_count", 0)) != 64:
            return False
        try:
            manifest_identity = font_manifest.get(str(item["font_name"]))
        except Exception:
            return False
        if (
            identity.get("sha256") != manifest_identity.sha256
            or int(identity.get("face_index", -1)) != manifest_identity.face_index
            or identity.get("postscript_name") != manifest_identity.postscript_name
        ):
            return False
        if item.get("runtime_profile_key") != [manifest_identity.sha256, str(manifest_identity.face_index), item.get("photoshop_profile")]:
            return False
        config = item.get("profile_config")
        expected_v2 = [
            manifest_identity.sha256, str(manifest_identity.face_index), str(item.get("photoshop_profile")),
            f"{float(item.get('font_size_pt', 0.0)):.6f}", f"{float(item.get('dpi', 0.0)):.6f}",
            "100.000000", "100.000000", "0", "0", "0.000000",
        ]
        if config != {"horizontal_scale": 100.0, "vertical_scale": 100.0, "faux_bold": False, "faux_italic": False, "baseline_shift": 0.0}:
            return False
        if item.get("runtime_profile_key_v2") != expected_v2:
            return False
    return True


def collision_status(root: Path = Path("tmp")) -> dict:
    current = root / "cooltype_glyph_grid" / "binary_fine_grid_edge_holdout.json"
    if current.exists():
        data = json.loads(current.read_text(encoding="utf-8"))
        candidates = {
            key: value for key, value in data.items()
            if key.endswith("_model") and isinstance(value, dict) and "collision_agreement" in value
        }
        if candidates:
            worst_name, worst = min(candidates.items(), key=lambda item: item[1]["collision_agreement"])
            total_mismatches = sum(int(item.get("probe_mismatches", 0)) for item in candidates.values())
            return {
                "source": "tmp/cooltype_glyph_grid/binary_fine_grid_edge_holdout.json",
                "decision_agreement": float(worst["collision_agreement"]),
                "worst_split": worst_name,
                "worst_split_mismatches": int(worst.get("probe_mismatches", 0)),
                "total_model_mismatches": total_mismatches,
            }
    legacy = json.loads((root / "pixel_edge_cooltype" / "report.json").read_text(encoding="utf-8"))
    agreement = legacy["heldout_result"]["collision_decision_agreement"]
    return {
        "source": "tmp/pixel_edge_cooltype/report.json",
        "decision_agreement": float(agreement),
        "worst_split": "legacy_heldout_result",
        "worst_split_mismatches": None,
        "total_model_mismatches": None,
    }


def coverage_gap_status(root: Path = Path("tmp")) -> dict:
    path = root / "cooltype_glyph_grid" / "collision_coverage_gap_plan.json"
    if not path.exists():
        return {
            "source": None,
            "candidate_glyphs": [],
            "blocked_glyphs": [],
        }
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {
            "source": "tmp/cooltype_glyph_grid/collision_coverage_gap_plan.json",
            "candidate_glyphs": [],
            "blocked_glyphs": [],
            "error": "unreadable_coverage_gap_plan",
        }
    candidates = data.get("candidates", [])
    blocked = data.get("blocked", [])
    if not isinstance(candidates, list):
        candidates = []
    if not isinstance(blocked, list):
        blocked = []
    return {
        "source": "tmp/cooltype_glyph_grid/collision_coverage_gap_plan.json",
        "candidate_glyphs": [
            {
                "glyph": item.get("glyph"),
                "probe_mismatches": item.get("probe_mismatches"),
                "edge_contacts": item.get("edge_contacts", {}),
            }
            for item in candidates
            if isinstance(item, dict)
        ],
        "blocked_glyphs": [
            {
                "glyph": item.get("glyph"),
                "probe_mismatches": item.get("probe_mismatches"),
                "blocked_reason": item.get("blocked_reason"),
            }
            for item in blocked
            if isinstance(item, dict)
        ],
    }


def coverage_expansion_ablation_status(root: Path = Path("tmp")) -> dict:
    path = root / "cooltype_glyph_grid" / "collision_coverage_expansion_ablation.json"
    if not path.exists():
        return {"source": None, "decision": None, "best_candidate": None}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {
            "source": "tmp/cooltype_glyph_grid/collision_coverage_expansion_ablation.json",
            "decision": "unreadable_coverage_expansion_ablation",
            "best_candidate": None,
        }
    candidates = data.get("candidates", [])
    if not isinstance(candidates, list):
        candidates = []
    best = None
    if candidates:
        valid = [item for item in candidates if isinstance(item, dict)]
        if valid:
            best_item = min(
                valid,
                key=lambda item: (
                    int(item.get("total_mismatches", 10**12)),
                    len(item.get("regressions", {}) if isinstance(item.get("regressions", {}), dict) else {}),
                    str(item.get("name", "")),
                ),
            )
            best = {
                "name": best_item.get("name"),
                "total_mismatches": best_item.get("total_mismatches"),
                "delta_total_mismatches": best_item.get("delta_total_mismatches"),
                "regressions": best_item.get("regressions", {}),
                "accepted": bool(best_item.get("accepted", False)),
            }
    return {
        "source": "tmp/cooltype_glyph_grid/collision_coverage_expansion_ablation.json",
        "decision": data.get("decision"),
        "base_total_mismatches": data.get("base_total_mismatches"),
        "best_candidate": best,
    }


def phase_residual_status(root: Path = Path("tmp")) -> dict:
    path = root / "cooltype_glyph_grid" / "collision_phase_residual_plan.json"
    if not path.exists():
        return {"source": None, "class_counts": {}, "glyph_plan": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {
            "source": "tmp/cooltype_glyph_grid/collision_phase_residual_plan.json",
            "class_counts": {},
            "glyph_plan": [],
            "error": "unreadable_phase_residual_plan",
        }
    glyph_plan = data.get("glyph_plan", [])
    if not isinstance(glyph_plan, list):
        glyph_plan = []
    return {
        "source": "tmp/cooltype_glyph_grid/collision_phase_residual_plan.json",
        "class_counts": data.get("class_counts", {}),
        "glyph_plan": [
            {
                "glyph": item.get("glyph"),
                "total_mismatches": item.get("total_mismatches"),
                "dominant_class": item.get("dominant_class"),
                "recommended_next_probe": item.get("recommended_next_probe"),
            }
            for item in glyph_plan
            if isinstance(item, dict)
        ],
    }


def oracle_patch_ablation_status(root: Path = Path("tmp")) -> dict:
    path = root / "cooltype_glyph_grid" / "collision_oracle_patch_ablation.json"
    if not path.exists():
        return {"source": None, "decision": None, "best_candidate": None}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {
            "source": "tmp/cooltype_glyph_grid/collision_oracle_patch_ablation.json",
            "decision": "unreadable_oracle_patch_ablation",
            "best_candidate": None,
        }
    candidates = data.get("candidates", [])
    if not isinstance(candidates, list):
        candidates = []
    best = None
    valid = [item for item in candidates if isinstance(item, dict)]
    if valid:
        best_item = min(valid, key=lambda item: (int(item.get("total_mismatches", 10**12)), str(item.get("name", ""))))
        best = {
            "name": best_item.get("name"),
            "total_mismatches": best_item.get("total_mismatches"),
            "delta_total_mismatches": best_item.get("delta_total_mismatches"),
            "reaches_zero": bool(best_item.get("reaches_zero", False)),
        }
    return {
        "source": "tmp/cooltype_glyph_grid/collision_oracle_patch_ablation.json",
        "decision": data.get("decision"),
        "base_total_mismatches": data.get("base_total_mismatches"),
        "best_candidate": best,
    }


def filter_training_plan_status(root: Path = Path("tmp")) -> dict:
    path = root / "cooltype_glyph_grid" / "collision_filter_training_plan.json"
    if not path.exists():
        return {"source": None, "oracle_conclusion": None, "required_filter_outputs": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {
            "source": "tmp/cooltype_glyph_grid/collision_filter_training_plan.json",
            "oracle_conclusion": "unreadable_filter_training_plan",
            "required_filter_outputs": [],
        }
    glyphs = data.get("prioritized_glyphs", [])
    if not isinstance(glyphs, list):
        glyphs = []
    return {
        "source": "tmp/cooltype_glyph_grid/collision_filter_training_plan.json",
        "oracle_conclusion": data.get("oracle_conclusion"),
        "required_filter_outputs": data.get("required_filter_outputs", []),
        "release_safe": bool(data.get("release_safe", False)),
        "prioritized_glyphs": [
            {
                "glyph": item.get("glyph"),
                "training_task": item.get("training_task"),
                "total_mismatches": item.get("total_mismatches"),
            }
            for item in glyphs
            if isinstance(item, dict)
        ],
    }


def dual_filter_ablation_status(root: Path = Path("tmp")) -> dict:
    path = root / "cooltype_glyph_grid" / "collision_dual_filter_ablation.json"
    if not path.exists():
        return {"source": None, "decision": None, "best_candidate": None}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {
            "source": "tmp/cooltype_glyph_grid/collision_dual_filter_ablation.json",
            "decision": "unreadable_dual_filter_ablation",
            "best_candidate": None,
        }
    best = data.get("best_candidate")
    compact_best = None
    if isinstance(best, dict):
        compact_best = {
            "add_threshold": best.get("add_threshold"),
            "remove_threshold": best.get("remove_threshold"),
            "total_mismatches": best.get("total_mismatches"),
            "delta_total_mismatches": best.get("delta_total_mismatches"),
            "accepted": bool(best.get("accepted", False)),
        }
    return {
        "source": "tmp/cooltype_glyph_grid/collision_dual_filter_ablation.json",
        "decision": data.get("decision"),
        "train_add_positive_pixels": data.get("train_add_positive_pixels"),
        "train_remove_positive_pixels": data.get("train_remove_positive_pixels"),
        "base_total_mismatches": data.get("base_total_mismatches"),
        "best_candidate": compact_best,
    }


def boundary_filter_ablation_status(root: Path = Path("tmp")) -> dict:
    path = root / "cooltype_glyph_grid" / "collision_boundary_filter_ablation.json"
    if not path.exists():
        return {"source": None, "decision": None, "selected_candidate": None}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {
            "source": "tmp/cooltype_glyph_grid/collision_boundary_filter_ablation.json",
            "decision": "unreadable_boundary_filter_ablation",
            "selected_candidate": None,
        }
    selected = data.get("selected_candidate")
    compact_selected = None
    if isinstance(selected, dict):
        compact_selected = {
            "margin": selected.get("margin"),
            "add_threshold": selected.get("add_threshold"),
            "remove_threshold": selected.get("remove_threshold"),
            "validation_mismatches": selected.get("validation_mismatches"),
            "heldout_mismatches": selected.get("heldout_mismatches"),
            "total_mismatches": selected.get("total_mismatches"),
            "correction_pixels": selected.get("correction_pixels"),
            "is_abstention": bool(selected.get("is_abstention", False)),
        }
    return {
        "source": "tmp/cooltype_glyph_grid/collision_boundary_filter_ablation.json",
        "decision": data.get("decision"),
        "selection_protocol": data.get("selection_protocol"),
        "train_add_positive_pixels": data.get("train_add_positive_pixels"),
        "train_remove_positive_pixels": data.get("train_remove_positive_pixels"),
        "base_validation_mismatches": data.get("base_validation_mismatches"),
        "base_heldout_mismatches": data.get("base_heldout_mismatches"),
        "base_total_mismatches": data.get("base_total_mismatches"),
        "selected_candidate": compact_selected,
    }


def phase_local_residual_ablation_status(root: Path = Path("tmp")) -> dict:
    path = root / "cooltype_glyph_grid" / "collision_phase_local_residual_ablation.json"
    if not path.exists():
        return {"source": None, "decision": None, "selected_candidate": None}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {
            "source": "tmp/cooltype_glyph_grid/collision_phase_local_residual_ablation.json",
            "decision": "unreadable_phase_local_residual_ablation",
            "selected_candidate": None,
        }
    selected = data.get("selected_candidate")
    compact_selected = None
    if isinstance(selected, dict):
        compact_selected = {
            "width": selected.get("width"),
            "add_threshold": selected.get("add_threshold"),
            "remove_threshold": selected.get("remove_threshold"),
            "validation_mismatches": selected.get("validation_mismatches"),
            "heldout_mismatches": selected.get("heldout_mismatches"),
            "total_mismatches": selected.get("total_mismatches"),
            "correction_pixels": selected.get("correction_pixels"),
            "is_abstention": bool(selected.get("is_abstention", False)),
        }
    return {
        "source": "tmp/cooltype_glyph_grid/collision_phase_local_residual_ablation.json",
        "decision": data.get("decision"),
        "selection_protocol": data.get("selection_protocol"),
        "negative_to_positive_ratio": data.get("negative_to_positive_ratio"),
        "training_counts": data.get("training_counts", {}),
        "base_total_mismatches": data.get("base_total_mismatches"),
        "selected_candidate": compact_selected,
    }


def scan_converter_global_holdout_status(root: Path = Path("tmp")) -> dict:
    path = root / "cooltype_glyph_grid" / "scan_converter_global_holdout.json"
    if not path.exists():
        return {"source": None, "decision": None, "selected_policy": None}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {
            "source": "tmp/cooltype_glyph_grid/scan_converter_global_holdout.json",
            "decision": "unreadable_scan_converter_global_holdout",
            "selected_policy": None,
        }
    def totals(name: str) -> int | None:
        value = data.get(name, {})
        aggregate = value.get("aggregate", {}) if isinstance(value, dict) else {}
        return aggregate.get("total_mismatches") if isinstance(aggregate, dict) else None
    return {
        "source": "tmp/cooltype_glyph_grid/scan_converter_global_holdout.json",
        "decision": data.get("decision"),
        "selection_protocol": data.get("selection_protocol"),
        "selected_policy": data.get("selected_policy"),
        "discovery_total_mismatches": totals("discovery"),
        "validation_total_mismatches": totals("validation"),
        "heldout_total_mismatches": totals("heldout"),
    }


def fresh_frame_status(root: Path = Path("tmp")) -> dict:
    """Require the post-freeze profile-route holdout; never use old regression output."""
    path = root / "alt_frame_profile_route" / "fresh_holdout.json"
    if not path.exists():
        return {"source": str(path), "kind": None, "route_frozen_before_holdout": False, "cases": 0, "max_error_px": float("inf"), "passed": False}
    try:
        return alt_frame_profile_holdout_status(path)
    except Exception:
        return {"source": str(path), "kind": None, "route_frozen_before_holdout": False, "cases": 0, "max_error_px": float("inf"), "passed": False}


def build_gate(root: Path = Path("tmp")) -> dict:
    alt = root / "alt_frame_probe"
    fresh = fresh_frame_status(root)
    wrap = json.loads((alt / "wrap_report.json").read_text(encoding="utf-8"))
    collision = collision_status(root)
    coverage_gap = coverage_gap_status(root)
    expansion_ablation = coverage_expansion_ablation_status(root)
    residual_plan = phase_residual_status(root)
    oracle_patch = oracle_patch_ablation_status(root)
    filter_training = filter_training_plan_status(root)
    dual_filter = dual_filter_ablation_status(root)
    boundary_filter = boundary_filter_ablation_status(root)
    phase_local_filter = phase_local_residual_ablation_status(root)
    scan_converter = scan_converter_global_holdout_status(root)
    collision_experts = build_collision_expert_gate(root / "cooltype_glyph_grid")
    context_visual = context_visual_holdout_status(root)
    collision_agreement = collision["decision_agreement"]
    def load_alt_report(name: str) -> dict:
        path = alt / name
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    def passed_report(name: str) -> bool:
        return bool(load_alt_report(name).get("passed", False))
    fallback_report = load_alt_report("font_fallback_report.json")
    checks = {
        "fresh_frame_1_64px": bool(fresh["passed"] and fresh["max_error_px"] <= 1.0 / 64.0),
        "wrapping_exact": bool(wrap["passed"] and wrap["exact"] == wrap["cases"]),
        "collision_decisions_100pct": collision_agreement == 1.0,
        "collision_experts_zero_mismatch": bool(collision_experts.get("passed", False)),
        "context_visual_truly_fresh_holdout_exact": bool(context_visual["passed"]),
        "shadow_photoshop_validated": passed_report("shadow_report.json"),
        "glow_photoshop_validated": passed_report("glow_report.json"),
        "mixed_styles_photoshop_validated": passed_report("mixed_styles_report.json"),
        "font_fallback_photoshop_validated": passed_report("font_fallback_report.json"),
        "exact_font_identity_manifest": has_exact_font_identity_manifest(root),
        "exact_phase_profile_identity_manifest": has_exact_phase_profile_identity_manifest(root),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "observed": {
            "fresh_frame_max_error_px": fresh["max_error_px"],
            "fresh_frame_required_max_error_px": 1.0 / 64.0,
            "fresh_frame_holdout": fresh,
            "collision_decision_agreement": collision_agreement,
            "collision_required_decision_agreement": 1.0,
            "collision_source": collision["source"],
            "collision_worst_split": collision["worst_split"],
            "collision_worst_split_mismatches": collision["worst_split_mismatches"],
            "collision_total_model_mismatches": collision["total_model_mismatches"],
            "collision_coverage_gap_candidates": coverage_gap["candidate_glyphs"],
            "collision_coverage_gap_blocked": coverage_gap["blocked_glyphs"],
            "collision_coverage_expansion_ablation": expansion_ablation,
            "collision_phase_residuals": residual_plan,
            "collision_oracle_patch_ablation": oracle_patch,
            "collision_filter_training_plan": filter_training,
            "collision_dual_filter_ablation": dual_filter,
            "collision_boundary_filter_ablation": boundary_filter,
            "collision_phase_local_residual_ablation": phase_local_filter,
            "collision_scan_converter_global_holdout": scan_converter,
            "collision_experts": collision_experts.get("experts", []),
            "context_visual_holdout": context_visual,
            "font_fallback_missing_local_faces": fallback_report.get("missing_local_faces", []),
            "font_fallback_mappings": fallback_report.get("mappings", {}),
        },
    }


def require_release(gate: dict) -> None:
    if not gate.get("passed", False):
        failed = ", ".join(name for name, passed in gate.get("checks", {}).items() if not passed)
        raise RuntimeError(f"CoolType integration blocked: {failed}")


if __name__ == "__main__":
    report = build_gate()
    output = Path("tmp/final_cooltype_gate.json")
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
