"""Audit completion and exactness of locally stored preset-font calibrations."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from experiments.preset_font_glyph_calibration import _job_key, eligible_jobs


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_gate(scope_path: str | Path, output_root: str | Path) -> dict:
    scope_path = Path(scope_path).resolve()
    scope, jobs = eligible_jobs(scope_path)
    output_root = Path(output_root).resolve()
    completed, pending = [], []
    for job in jobs:
        key = _job_key(job)
        folder = output_root / f"{job['font_name']}_{key}"
        record_path = folder / "calibration_record.json"
        if not record_path.is_file():
            pending.append({"job_key": key, "font_name": job["font_name"], "font_size_pt": job["font_size_pt"]})
            continue
        record = json.loads(record_path.read_text(encoding="utf-8"))
        profile = folder / str(record.get("profile_file", ""))
        reference = folder / str(record.get("reference_file", ""))
        valid = (
            record.get("job") == job and profile.is_file() and reference.is_file()
            and record.get("profile_sha256") == _sha256(profile)
            and record.get("reference_sha256") == _sha256(reference)
        )
        metrics = record.get("metrics", {})
        exact = valid and all(float(metrics.get(name, 0.0)) == 1.0 for name in ("mean_binary_iou", "collision_decision_agreement", "exact_alpha_ratio"))
        completed.append({"job_key": key, "font_name": job["font_name"], "font_size_pt": job["font_size_pt"], "valid": valid, "strict_exact": exact, "metrics": metrics, "record": str(record_path)})
    return {
        "schema": "cooltype-preset-font-calibration-gate-v1",
        "scope": str(scope_path), "scope_sha256": _sha256(scope_path),
        "eligible_jobs": len(jobs), "completed_jobs": len(completed), "pending_jobs": pending,
        "all_artifacts_verified": not pending and all(item["valid"] for item in completed),
        "strict_exact_parity": not pending and bool(completed) and all(item["strict_exact"] for item in completed),
        "blocked_identity_mismatches": scope.get("identity_mismatches", []),
        "completed": completed,
    }


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", type=Path, default=Path("tmp/preset_font_training_scope.json"))
    parser.add_argument("--output-root", type=Path, default=Path("tmp/preset_font_calibration"))
    parser.add_argument("--output", type=Path, default=Path("tmp/preset_font_calibration_gate.json"))
    args = parser.parse_args()
    result = build_gate(args.scope, args.output_root)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
