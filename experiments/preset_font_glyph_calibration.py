"""Capture and fit glyph profiles for the checksum-bound current preset scope.

Photoshop is invoked only by this offline command.  The output is a local
per-font/per-size profile; production resolution never invokes this module.
The input scope is produced by ``preset_font_training_scope`` and contains no
fonts discovered outside the user's active presets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from PIL import Image

from experiments.styled_glyph_phase_calibration import capture_styled_glyph_phase_grid, fit_styled_glyph_grid_profile
from experiments.preset_font_training_scope import SCHEMA


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def eligible_jobs(scope_path: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    scope_path = Path(scope_path)
    scope = json.loads(scope_path.read_text(encoding="utf-8"))
    if scope.get("schema") != SCHEMA:
        raise ValueError("unsupported preset font training scope")
    presets = Path(str(scope.get("presets_file", "")))
    if not presets.is_file() or scope.get("presets_sha256") != _sha256(presets):
        raise LookupError("preset scope is stale; rebuild it before calibration")
    jobs = scope.get("calibration_jobs")
    if not isinstance(jobs, list) or not jobs:
        raise LookupError("preset scope has no exact calibration jobs")
    for job in jobs:
        if not isinstance(job, dict):
            raise ValueError("preset scope has an invalid calibration job")
        identity = job.get("font_identity")
        if not isinstance(identity, dict) or not Path(str(identity.get("path", ""))).is_file():
            raise LookupError("preset calibration font file is missing")
        if _sha256(Path(str(identity["path"]))) != identity.get("sha256"):
            raise LookupError("preset calibration font file changed after scope creation")
    return scope, jobs


def _job_key(job: dict[str, Any]) -> str:
    identity = job["font_identity"]
    raw = json.dumps({
        "font": identity["sha256"], "face_index": identity["face_index"],
        "size": job["font_size_pt"], "aa": job["anti_alias"],
        "horizontal_scale": job.get("horizontal_scale", 100.0),
        "vertical_scale": job.get("vertical_scale", 100.0),
        "faux_bold": job.get("faux_bold", False),
        "faux_italic": job.get("faux_italic", False),
        "baseline_shift": job.get("baseline_shift", 0.0),
    }, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "font"


def phase_chunks(phase_count: int = 64, chunk_rows: int = 16) -> tuple[tuple[int, int], ...]:
    if phase_count < 1 or chunk_rows < 1:
        raise ValueError("phase counts must be positive")
    return tuple((start, min(chunk_rows, phase_count - start)) for start in range(0, phase_count, chunk_rows))


def _capture_chunked_reference(reference: Path, job: dict[str, Any]) -> None:
    """Capture 64 phases in resumable 16-row Photoshop scripts, then stitch."""
    chunks = []
    for start, rows in phase_chunks():
        chunk = reference.parent / f"phase_{start:04d}.png"
        if not chunk.exists():
            capture_styled_glyph_phase_grid(
                chunk, str(job["font_name"]), float(job["font_size_pt"]), 72.0,
                str(job["anti_alias"]), horizontal_scale=float(job.get("horizontal_scale", 100.0)),
                vertical_scale=float(job.get("vertical_scale", 100.0)), faux_bold=bool(job.get("faux_bold", False)),
                faux_italic=bool(job.get("faux_italic", False)), baseline_shift=float(job.get("baseline_shift", 0.0)),
                phase_count=64, phase_start=start, phase_rows=rows,
            )
        image = Image.open(chunk).convert("RGBA")
        if image.size != (320, rows * 70):
            raise RuntimeError(f"invalid phase chunk {chunk.name}: {image.size}")
        chunks.append((start, image.copy()))
    stitched = Image.new("RGBA", (320, 64 * 70), (0, 0, 0, 0))
    for start, image in chunks:
        stitched.paste(image, (0, start * 70))
    stitched.save(reference)


def calibrate(
    scope_path: str | Path, output_root: str | Path, *, dry_run: bool = False,
    only_font_names: set[str] | None = None,
) -> dict[str, Any]:
    scope_path = Path(scope_path).resolve()
    scope, jobs = eligible_jobs(scope_path)
    scope_sha256 = _sha256(scope_path)
    output_root = Path(output_root).resolve()
    selected_jobs = [job for job in jobs if only_font_names is None or str(job["font_name"]) in only_font_names]
    if not selected_jobs:
        raise LookupError("no calibration jobs match the requested font filter")
    results = []
    for job in selected_jobs:
        key = _job_key(job)
        identity = job["font_identity"]
        job_dir = output_root / f"{_slug(str(job['font_name']))}_{key}"
        reference = job_dir / "photoshop_glyph_grid.png"
        profile = job_dir / "local_profile.json"
        record = job_dir / "calibration_record.json"
        result = {"job_key": key, "font_name": job["font_name"], "font_size_pt": job["font_size_pt"], "anti_alias": job["anti_alias"], "output": str(job_dir)}
        if not dry_run and record.is_file():
            existing = json.loads(record.read_text(encoding="utf-8"))
            if (
                existing.get("scope_sha256") == scope_sha256
                and existing.get("job") == job
                and profile.is_file() and reference.is_file()
                and existing.get("profile_sha256") == _sha256(profile)
                and existing.get("reference_sha256") == _sha256(reference)
            ):
                result.update({"action": "reused_completed_calibration", "record": str(record)})
                results.append(result)
                continue
        if dry_run:
            result["action"] = "would_capture_then_fit"
        else:
            job_dir.mkdir(parents=True, exist_ok=True)
            _capture_chunked_reference(reference, job)
            fitted = fit_styled_glyph_grid_profile(
                reference, str(job["font_name"]), str(identity["path"]), float(job["font_size_pt"]), 72.0,
                profile, str(job["anti_alias"]), horizontal_scale=float(job.get("horizontal_scale", 100.0)),
                vertical_scale=float(job.get("vertical_scale", 100.0)), faux_bold=bool(job.get("faux_bold", False)),
                faux_italic=bool(job.get("faux_italic", False)), baseline_shift=float(job.get("baseline_shift", 0.0)),
            )
            record.write_text(json.dumps({
                "schema": "cooltype-preset-font-glyph-calibration-v1",
                "scope_file": str(scope_path), "scope_sha256": scope_sha256,
                "job": job, "reference_file": reference.name, "reference_sha256": _sha256(reference),
                "profile_file": profile.name, "profile_sha256": _sha256(profile),
                "metrics": {"mean_binary_iou": fitted.mean_binary_iou, "collision_decision_agreement": fitted.collision_decision_agreement, "exact_alpha_ratio": fitted.exact_alpha_ratio},
                "runtime_policy": "offline_calibration_complete; local_profile_only; Photoshop_prohibited_at_runtime",
            }, ensure_ascii=False, indent=2), encoding="utf-8")
            result.update({"action": "captured_and_fitted", "record": str(record), "metrics": json.loads(profile.read_text(encoding="utf-8"))})
        results.append(result)
    return {
        "schema": "cooltype-preset-font-glyph-calibration-run-v1",
        "scope": str(scope_path), "scope_sha256": scope_sha256,
        "dry_run": dry_run, "jobs": results,
        "selected_font_names": sorted(only_font_names) if only_font_names is not None else None,
        "blocked_identity_mismatches": scope.get("identity_mismatches", []),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", type=Path, default=Path("tmp/preset_font_training_scope.json"))
    parser.add_argument("--output-root", type=Path, default=Path("tmp/preset_font_calibration"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--only-font", action="append", default=[])
    args = parser.parse_args()
    selected = set(args.only_font) or None
    print(json.dumps(calibrate(args.scope, args.output_root, dry_run=args.dry_run, only_font_names=selected), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
