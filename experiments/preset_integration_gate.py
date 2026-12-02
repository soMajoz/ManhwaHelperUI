"""Fail-closed readiness gate for publishing the local collision predictor."""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

from experiments.local_cooltype_api import FontFaceIdentity, phase_profile_runtime_key


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "font"


def run(scope_path: str | Path, catalog_path: str | Path, holdout_path: str | Path, output: str | Path) -> dict:
    scope = json.loads(Path(scope_path).read_text(encoding="utf-8"))
    catalog = json.loads(Path(catalog_path).read_text(encoding="utf-8"))
    holdout = json.loads(Path(holdout_path).read_text(encoding="utf-8"))
    catalog_keys = {tuple(item["runtime_profile_key"]) for item in catalog.get("profiles", [])}
    cases = holdout.get("cases", [])
    jobs = []
    for job in scope.get("calibration_jobs", []):
        raw = job["font_identity"]
        face = FontFaceIdentity(str(raw["path"]), int(raw["face_index"]), str(raw["postscript_name"]), str(raw["sha256"]), int(raw["units_per_em"]))
        key = phase_profile_runtime_key(face, job["anti_alias"], job["font_size_pt"], 72.0, job["horizontal_scale"], job["vertical_scale"], job["faux_bold"], job["faux_italic"], job["baseline_shift"])
        # The holdout artifact includes the exact raster size in its stable ID.
        # Do not merge 20pt faux italic and 24pt regular just because both use
        # the same PostScript font name.
        prefix = f"{_slug(str(job['font_name']))}_{int(float(job['font_size_pt']))}_"
        related = [case for case in cases if str(case.get("id", "")).startswith(prefix)]
        reasons = []
        if key not in catalog_keys:
            reasons.append("missing_exact_published_profile")
        if len(related) < 15:
            reasons.append("insufficient_independent_centered_holdout")
        elif not all(case["mutual_support_within_1px"] for case in related):
            reasons.append("centered_holdout_exceeds_1px")
        jobs.append({"font_name": job["font_name"], "font_size_pt": job["font_size_pt"], "faux_italic": job["faux_italic"], "ready": not reasons, "reasons": reasons, "holdout_cases": len(related)})
    mismatches = scope.get("identity_mismatches", [])
    result = {
        "kind": "preset_local_collision_integration_gate_v1",
        "runtime_policy": "fail_closed; no_Photoshop_at_runtime",
        "jobs": jobs,
        "identity_mismatches": mismatches,
        "ready_for_main_integration": not mismatches and all(job["ready"] for job in jobs),
    }
    Path(output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run(
        "tmp/preset_font_training_scope_style_aware_probe.json",
        "tmp/preset_font_calibration/profile_catalog.json",
        "tmp/preset_centered_wrapped_actual_holdout.json",
        "tmp/preset_integration_gate.json",
    ), ensure_ascii=False, indent=2))
