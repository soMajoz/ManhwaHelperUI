"""Pipeline one Photoshop capture stream into independent CPU profile fits.

Photoshop remains strictly single-client.  Once a glyph grid has been saved,
the FreeType/OpenCV fitting work is independent and runs in separate CPU
processes; no worker imports win32com or uses Photoshop.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path
from typing import Any

from experiments.cooltype_compat_lab import fit_glyph_grid_profile
from experiments.preset_font_glyph_calibration import _capture_chunked_reference, _job_key, _sha256, _slug, eligible_jobs


def _completed(record: Path, profile: Path, reference: Path, job: dict[str, Any], scope_sha256: str) -> bool:
    if not record.is_file():
        return False
    try:
        data = json.loads(record.read_text(encoding="utf-8"))
        return data.get("scope_sha256") == scope_sha256 and data.get("job") == job and profile.is_file() and reference.is_file() and data.get("profile_sha256") == _sha256(profile) and data.get("reference_sha256") == _sha256(reference)
    except (OSError, ValueError):
        return False


def _fit_saved_reference(job: dict[str, Any], job_dir: str, scope_path: str, scope_sha256: str) -> str:
    """CPU-only worker: fit an already-captured reference and write its record."""
    folder = Path(job_dir)
    reference, profile, record = folder / "photoshop_glyph_grid.png", folder / "local_profile.json", folder / "calibration_record.json"
    if _completed(record, profile, reference, job, scope_sha256):
        return str(record)
    identity = job["font_identity"]
    fitted = fit_glyph_grid_profile(reference, str(job["font_name"]), str(identity["path"]), float(job["font_size_pt"]), 72.0, profile, str(job["anti_alias"]))
    record.write_text(json.dumps({
        "schema": "cooltype-preset-font-glyph-calibration-v1",
        "scope_file": scope_path, "scope_sha256": scope_sha256, "job": job,
        "reference_file": reference.name, "reference_sha256": _sha256(reference),
        "profile_file": profile.name, "profile_sha256": _sha256(profile),
        "metrics": {"mean_binary_iou": fitted.mean_binary_iou, "collision_decision_agreement": fitted.collision_decision_agreement, "exact_alpha_ratio": fitted.exact_alpha_ratio},
        "runtime_policy": "offline_calibration_complete; local_profile_only; Photoshop_prohibited_at_runtime",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(record)


def calibrate_parallel(scope_path: str | Path, output_root: str | Path, workers: int = 4, capture_seconds: float | None = None) -> dict[str, Any]:
    if workers < 1:
        raise ValueError("workers must be positive")
    scope_path = Path(scope_path).resolve()
    _scope, jobs = eligible_jobs(scope_path)
    scope_sha256 = _sha256(scope_path)
    root = Path(output_root).resolve()
    submitted: list[Future[str]] = []
    deadline = time.monotonic() + capture_seconds if capture_seconds is not None else None
    stopped_by_deadline = False
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for job in jobs:
            if deadline is not None and time.monotonic() >= deadline:
                stopped_by_deadline = True
                break
            folder = root / f"{_slug(str(job['font_name']))}_{_job_key(job)}"
            reference, profile, record = folder / "photoshop_glyph_grid.png", folder / "local_profile.json", folder / "calibration_record.json"
            if _completed(record, profile, reference, job, scope_sha256):
                continue
            folder.mkdir(parents=True, exist_ok=True)
            # This is the sole Photoshop call, deliberately kept in the parent.
            _capture_chunked_reference(reference, job)
            submitted.append(pool.submit(_fit_saved_reference, job, str(folder), str(scope_path), scope_sha256))
        records = [future.result() for future in submitted]
    return {"schema": "cooltype-preset-font-parallel-calibration-v1", "workers": workers, "capture_seconds": capture_seconds, "stopped_by_deadline": stopped_by_deadline, "submitted_fits": len(records), "records": records}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", type=Path, default=Path("tmp/preset_font_training_scope_1_100.json"))
    parser.add_argument("--output-root", type=Path, default=Path("tmp/preset_font_calibration_1_100"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--capture-seconds", type=float, help="Stop beginning new Photoshop captures after this many seconds, then finish queued CPU fits.")
    args = parser.parse_args()
    print(json.dumps(calibrate_parallel(args.scope, args.output_root, args.workers, args.capture_seconds), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
