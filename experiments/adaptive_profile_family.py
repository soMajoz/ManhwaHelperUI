"""Adaptive, checksum-bound CoolType profile families.

Exact records remain the source of truth.  A family can predict an unmeasured
size from its neighbouring exact anchors, but that result is explicitly marked
approximate and queues one local calibration request.  Runtime itself never
uses Photoshop.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

from experiments.preset_font_glyph_calibration import _job_key, _sha256

SCHEMA = "cooltype-adaptive-profile-family-v1"
QUEUE_SCHEMA = "cooltype-adaptive-profile-calibration-queue-v1"


def _identity_key(identity: dict[str, Any]) -> tuple[str, int]:
    return str(identity["sha256"]), int(identity["face_index"])


def build_family_catalog(calibration_root: str | Path, output: str | Path) -> dict[str, Any]:
    """Collect valid exact records into a catalog; altered profiles are skipped."""
    root = Path(calibration_root).resolve()
    entries: list[dict[str, Any]] = []
    for record_path in root.rglob("calibration_record.json"):
        try:
            record = json.loads(record_path.read_text(encoding="utf-8"))
            job = record["job"]
            profile = record_path.parent / record["profile_file"]
            if not profile.is_file() or _sha256(profile) != record.get("profile_sha256"):
                continue
            phases = json.loads(profile.read_text(encoding="utf-8")).get("phases", [])
            if len(phases) != 64:
                continue
            entries.append({
                "job": job,
                "job_key": _job_key(job),
                "profile_file": str(profile.relative_to(root)),
                "profile_sha256": _sha256(profile),
            })
        except (KeyError, OSError, ValueError):
            continue
    entries.sort(key=lambda item: (item["job"]["font_identity"]["sha256"], item["job"]["anti_alias"], float(item["job"]["font_size_pt"])))
    result = {"schema": SCHEMA, "calibration_root": str(root), "profiles": entries, "runtime_policy": "exact_when_present; prediction_is_approximate_and_queues_local_calibration; Photoshop_prohibited_at_runtime"}
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def _load_entry(catalog: dict[str, Any], entry: dict[str, Any]) -> list[dict[str, Any]]:
    profile = Path(catalog["calibration_root"]) / entry["profile_file"]
    if not profile.is_file() or _sha256(profile) != entry["profile_sha256"]:
        raise LookupError("adaptive family profile changed or is missing")
    phases = json.loads(profile.read_text(encoding="utf-8")).get("phases", [])
    if len(phases) != 64:
        raise LookupError("adaptive family profile has invalid phase count")
    return phases


def _interpolate(lower: list[dict[str, Any]], upper: list[dict[str, Any]], ratio: float) -> list[dict[str, Any]]:
    """Interpolate only continuous coverage values; use nearest geometry safely."""
    nearest = lower if ratio <= 0.5 else upper
    phases = []
    for left, right, geometry in zip(lower, upper, nearest):
        phases.append({
            "alpha_threshold": int(round(float(left["alpha_threshold"]) + ratio * (float(right["alpha_threshold"]) - float(left["alpha_threshold"]))),),
            "gamma": float(left["gamma"]) + ratio * (float(right["gamma"]) - float(left["gamma"])),
            "gain": float(left["gain"]) + ratio * (float(right["gain"]) - float(left["gain"])),
            "offset_x_px": int(geometry.get("offset_x_px", 0)),
            "offset_y_px": int(geometry.get("offset_y_px", 0)),
            "morphology_px": int(geometry.get("morphology_px", 0)),
        })
    return phases


def resolve_profile(catalog_path: str | Path, font_identity: dict[str, Any], font_size_pt: float, anti_alias: str) -> dict[str, Any]:
    """Return an exact profile or an explicitly approximate size interpolation."""
    catalog = json.loads(Path(catalog_path).read_text(encoding="utf-8"))
    if catalog.get("schema") != SCHEMA:
        raise ValueError("unsupported adaptive profile family catalog")
    key = _identity_key(font_identity)
    candidates = [item for item in catalog.get("profiles", []) if _identity_key(item["job"]["font_identity"]) == key and item["job"]["anti_alias"] == anti_alias]
    if not candidates:
        return {"status": "unknown", "reason": "no_profiles_for_font_and_aa"}
    candidates.sort(key=lambda item: float(item["job"]["font_size_pt"]))
    exact = next((item for item in candidates if float(item["job"]["font_size_pt"]) == float(font_size_pt)), None)
    if exact is not None:
        return {"status": "exact", "phases": _load_entry(catalog, exact), "source_job_keys": [exact["job_key"]]}
    lower = max((item for item in candidates if float(item["job"]["font_size_pt"]) < float(font_size_pt)), key=lambda item: float(item["job"]["font_size_pt"]), default=None)
    upper = min((item for item in candidates if float(item["job"]["font_size_pt"]) > float(font_size_pt)), key=lambda item: float(item["job"]["font_size_pt"]), default=None)
    if lower is None or upper is None:
        nearest = min(candidates, key=lambda item: abs(float(item["job"]["font_size_pt"]) - float(font_size_pt)))
        return {"status": "approximate_extrapolation", "phases": _load_entry(catalog, nearest), "source_job_keys": [nearest["job_key"]]}
    low_size, high_size = float(lower["job"]["font_size_pt"]), float(upper["job"]["font_size_pt"])
    return {"status": "approximate_interpolation", "phases": _interpolate(_load_entry(catalog, lower), _load_entry(catalog, upper), (float(font_size_pt) - low_size) / (high_size - low_size)), "source_job_keys": [lower["job_key"], upper["job_key"]]}


def queue_unknown_profile(queue_path: str | Path, font_name: str, font_identity: dict[str, Any], font_size_pt: float, anti_alias: str) -> dict[str, Any]:
    """Deduplicate a local, offline calibration request for a used unknown key."""
    job = {"font_name": font_name, "font_identity": font_identity, "font_size_pt": float(font_size_pt), "anti_alias": anti_alias, "capture_policy": "local_calibration_on_unknown_profile_use; Photoshop_prohibited_during_normal_runtime"}
    request = {"request_key": _job_key(job), "job": job, "requested_at_unix": time.time()}
    queue_path = Path(queue_path); queue_path.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(queue_path.read_text(encoding="utf-8")) if queue_path.exists() else {"schema": QUEUE_SCHEMA, "requests": []}
    if data.get("schema") != QUEUE_SCHEMA:
        raise ValueError("unsupported adaptive profile calibration queue")
    if not any(item.get("request_key") == request["request_key"] for item in data["requests"]):
        data["requests"].append(request)
        queue_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return request
