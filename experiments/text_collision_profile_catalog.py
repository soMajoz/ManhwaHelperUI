"""Checksum-bound registry of promoted base text-collision profiles."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

from experiments.exact_paragraph_run_capture_worker import _spec_from_payload
from experiments.exact_text_constraint_runtime import ExactTextConstraintRuntime, collision_key
from experiments.offline_exact_paragraph_run_calibration_queue import promotion_status


SCHEMA = "cooltype-text-collision-profile-catalog-v1"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _base_spec(promotion_path: Path):
    status = promotion_status(promotion_path)
    if not status.get("eligible"):
        raise LookupError("collision catalog entry has no eligible promotion")
    promotion = json.loads(promotion_path.read_text(encoding="utf-8"))
    request = json.loads(Path(promotion["request_file"]).read_text(encoding="utf-8"))
    spec = _spec_from_payload(request["spec"])
    if spec.stroke_px != 0:
        raise LookupError("collision catalog accepts only no-stroke base promotions")
    return spec


def build_catalog_manifest(promotion_paths: Iterable[str | Path], output_path: str | Path) -> dict:
    """Persist only currently eligible base profiles and their exact file hashes."""
    output_path = Path(output_path); parent = output_path.parent.resolve()
    entries = []
    seen = set()
    for raw_path in promotion_paths:
        path = Path(raw_path).resolve(); spec = _base_spec(path); key = collision_key(spec)
        if spec.stroke_px != 0:
            raise LookupError("collision catalog accepts only no-stroke base promotions")
        if key in seen:
            raise ValueError("collision catalog repeats a normalized text profile")
        seen.add(key)
        entries.append({
            "collision_key": key,
            "promotion_file": str(path.relative_to(parent) if path.is_relative_to(parent) else path),
            "promotion_sha256": _sha256(path),
        })
    if not entries:
        raise ValueError("collision catalog requires at least one profile")
    result = {
        "schema": SCHEMA,
        "runtime_policy": "offline_base_text_masks_only; Photoshop_prohibited_at_runtime; unknown_run_is_queue_offline_calibration",
        "profiles": sorted(entries, key=lambda entry: entry["collision_key"]),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def load_runtime(catalog_path: str | Path) -> ExactTextConstraintRuntime:
    """Load a runtime only if every catalog entry and promotion remains intact."""
    catalog_path = Path(catalog_path); data = json.loads(catalog_path.read_text(encoding="utf-8"))
    if data.get("schema") != SCHEMA or not isinstance(data.get("profiles"), list) or not data["profiles"]:
        raise LookupError("unsupported text collision profile catalog")
    promotions = []
    seen = set()
    for entry in data["profiles"]:
        key = entry.get("collision_key"); promotion = catalog_path.parent / str(entry.get("promotion_file", ""))
        if not isinstance(key, str) or key in seen or not promotion.is_file() or _sha256(promotion) != entry.get("promotion_sha256"):
            raise LookupError("collision catalog promotion checksum or key is invalid")
        spec = _base_spec(promotion)
        if collision_key(spec) != key:
            raise LookupError("collision catalog promotion no longer matches its normalized key")
        seen.add(key); promotions.append(promotion)
    return ExactTextConstraintRuntime.from_promotions(tuple(promotions))
