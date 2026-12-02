"""Offline/on-initialization calibration worker for adaptive profile requests.

Normal rendering must only call ``queue_unknown_profile``.  This command is
the explicitly separate local calibration stage permitted to use Photoshop.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from experiments.adaptive_profile_family import QUEUE_SCHEMA, build_family_catalog
from experiments.cooltype_compat_lab import fit_glyph_grid_profile
from experiments.preset_font_glyph_calibration import _capture_chunked_reference, _job_key, _sha256, _slug


def process_queue(queue_path: str | Path, output_root: str | Path, *, max_jobs: int | None = None, dry_run: bool = False) -> dict[str, Any]:
    queue_path, root = Path(queue_path), Path(output_root).resolve()
    queue = json.loads(queue_path.read_text(encoding="utf-8"))
    if queue.get("schema") != QUEUE_SCHEMA:
        raise ValueError("unsupported adaptive profile calibration queue")
    completed = set(queue.get("completed_request_keys", []))
    results = []
    for request in queue.get("requests", []):
        if request["request_key"] in completed:
            continue
        if max_jobs is not None and len(results) >= max_jobs:
            break
        job = request["job"]; identity = job["font_identity"]
        font_path = Path(identity["path"])
        if not font_path.is_file() or _sha256(font_path) != identity["sha256"]:
            results.append({"request_key": request["request_key"], "action": "rejected_changed_or_missing_font"})
            continue
        folder = root / f"{_slug(str(job['font_name']))}_{_job_key(job)}"
        reference, profile, record = folder / "photoshop_glyph_grid.png", folder / "local_profile.json", folder / "calibration_record.json"
        if dry_run:
            results.append({"request_key": request["request_key"], "action": "would_capture_and_fit"})
            continue
        folder.mkdir(parents=True, exist_ok=True)
        _capture_chunked_reference(reference, job)
        fitted = fit_glyph_grid_profile(reference, str(job["font_name"]), str(font_path), float(job["font_size_pt"]), 72.0, profile, str(job["anti_alias"]))
        record.write_text(json.dumps({
            "schema": "cooltype-adaptive-profile-calibration-v1", "job": job,
            "reference_file": reference.name, "reference_sha256": _sha256(reference),
            "profile_file": profile.name, "profile_sha256": _sha256(profile),
            "metrics": {"mean_binary_iou": fitted.mean_binary_iou, "collision_decision_agreement": fitted.collision_decision_agreement, "exact_alpha_ratio": fitted.exact_alpha_ratio},
            "runtime_policy": "offline_or_initialization_calibration_only; Photoshop_prohibited_during_normal_runtime",
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        completed.add(request["request_key"])
        results.append({"request_key": request["request_key"], "action": "captured_and_fitted", "record": str(record)})
    if not dry_run:
        queue["completed_request_keys"] = sorted(completed)
        queue_path.write_text(json.dumps(queue, ensure_ascii=False, indent=2), encoding="utf-8")
        build_family_catalog(root, root / "adaptive_profile_family.json")
    return {"processed": len(results), "results": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, default=Path("tmp/adaptive_profile_queue.json"))
    parser.add_argument("--output-root", type=Path, default=Path("tmp/adaptive_profile_calibration"))
    parser.add_argument("--max-jobs", type=int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print(json.dumps(process_queue(args.queue, args.output_root, max_jobs=args.max_jobs, dry_run=args.dry_run), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
