"""Publish and load checksum-bound local profiles for the active preset scope.

The catalog is a runtime-only artifact: publishing may happen after an offline
Photoshop calibration, while loading it never imports or talks to Photoshop.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from experiments.local_cooltype_api import FontFaceIdentity, FontIdentityManifest, LocalCoolTypeEngine, phase_profile_runtime_key
from experiments.preset_font_calibration_gate import build_gate

SCHEMA = "cooltype-preset-font-profile-catalog-v1"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def publish_catalog(scope_path: str | Path, output_root: str | Path, catalog_path: str | Path) -> dict[str, Any]:
    """Write a complete profile catalog, refusing partial or altered artifacts."""
    gate = build_gate(scope_path, output_root)
    if not gate["all_artifacts_verified"]:
        raise LookupError("preset font calibration is incomplete or has invalid artifacts")
    root = Path(output_root).resolve()
    catalog_path = Path(catalog_path).resolve()
    entries = []
    for item in gate["completed"]:
        record_path = Path(item["record"])
        record = json.loads(record_path.read_text(encoding="utf-8"))
        job = record["job"]
        identity = job["font_identity"]
        profile = record_path.parent / record["profile_file"]
        data = json.loads(profile.read_text(encoding="utf-8"))
        if len(data.get("phases", [])) != 64:
            raise ValueError(f"invalid phase count in {profile}")
        face = FontFaceIdentity(
            path=str(Path(identity["path"]).resolve()), face_index=int(identity["face_index"]),
            postscript_name=str(identity["postscript_name"]), sha256=str(identity["sha256"]),
            units_per_em=int(identity["units_per_em"]),
        )
        face.verify_current_file()
        entries.append({
            "job": job,
            "profile_file": str(profile.relative_to(root)),
            "profile_sha256": _sha256(profile),
            "runtime_profile_key": list(phase_profile_runtime_key(
                face, str(job["anti_alias"]), float(job["font_size_pt"]), 72.0,
                float(job.get("horizontal_scale", 100.0)), float(job.get("vertical_scale", 100.0)),
                bool(job.get("faux_bold", False)), bool(job.get("faux_italic", False)),
                float(job.get("baseline_shift", 0.0)),
            )),
        })
    result = {
        "schema": SCHEMA,
        "scope": str(Path(scope_path).resolve()),
        "scope_sha256": _sha256(Path(scope_path)),
        "profile_root": str(root),
        "profiles": entries,
        "runtime_policy": "local_checksum_bound_profiles_only; unknown_font_or_raster_key_is_error; Photoshop_prohibited_at_runtime",
    }
    catalog_path.parent.mkdir(parents=True, exist_ok=True)
    catalog_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def load_catalog(catalog_path: str | Path) -> tuple[dict[tuple[str, ...], list[dict]], FontIdentityManifest]:
    """Load validated profiles for ``LocalCoolTypeEngine`` without Photoshop."""
    catalog_path = Path(catalog_path).resolve()
    data = json.loads(catalog_path.read_text(encoding="utf-8"))
    if data.get("schema") != SCHEMA:
        raise ValueError("unsupported preset font profile catalog")
    root = Path(data["profile_root"])
    profiles: dict[tuple[str, ...], list[dict]] = {}
    identities: dict[str, FontFaceIdentity] = {}
    for item in data.get("profiles", []):
        job, raw_identity = item["job"], item["job"]["font_identity"]
        profile = root / item["profile_file"]
        if not profile.is_file() or _sha256(profile) != item["profile_sha256"]:
            raise LookupError(f"preset phase profile changed or is missing: {profile}")
        face = FontFaceIdentity(
            path=str(Path(raw_identity["path"]).resolve()), face_index=int(raw_identity["face_index"]),
            postscript_name=str(raw_identity["postscript_name"]), sha256=str(raw_identity["sha256"]),
            units_per_em=int(raw_identity["units_per_em"]),
        )
        face.verify_current_file()
        expected_key = phase_profile_runtime_key(
            face, str(job["anti_alias"]), float(job["font_size_pt"]), 72.0,
            float(job.get("horizontal_scale", 100.0)), float(job.get("vertical_scale", 100.0)),
            bool(job.get("faux_bold", False)), bool(job.get("faux_italic", False)),
            float(job.get("baseline_shift", 0.0)),
        )
        if tuple(item["runtime_profile_key"]) != expected_key:
            raise LookupError("preset phase profile runtime key is invalid")
        raw_profile = json.loads(profile.read_text(encoding="utf-8"))
        phases = raw_profile.get("phases", [])
        if len(phases) != 64:
            raise LookupError("preset phase profile has invalid phase count")
        if expected_key in profiles:
            raise ValueError("duplicate preset phase profile runtime key")
        profiles[expected_key] = phases
        previous = identities.get(face.postscript_name)
        if previous is not None and previous.cache_key != face.cache_key:
            raise ValueError("duplicate PostScript name with different preset identity")
        identities[face.postscript_name] = face
    if not profiles:
        raise LookupError("preset phase profile catalog is empty")
    return profiles, FontIdentityManifest(identities)


def engine_from_catalog(catalog_path: str | Path, coefficients: list[float], calibrated_ratios: dict[str, float] | None = None) -> LocalCoolTypeEngine:
    profiles, manifest = load_catalog(catalog_path)
    return LocalCoolTypeEngine(coefficients, calibrated_ratios, profiles, manifest, strict_phase_profiles=True)


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", type=Path, default=Path("tmp/preset_font_training_scope.json"))
    parser.add_argument("--output-root", type=Path, default=Path("tmp/preset_font_calibration"))
    parser.add_argument("--output", type=Path, default=Path("tmp/preset_font_calibration/profile_catalog.json"))
    args = parser.parse_args()
    print(json.dumps(publish_catalog(args.scope, args.output_root, args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
