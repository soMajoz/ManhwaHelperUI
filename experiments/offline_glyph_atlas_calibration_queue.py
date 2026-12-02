"""Fail-closed local queue for measuring an unknown glyph-atlas profile.

The runtime-facing decision function never starts Photoshop.  It returns a
queue action for an unknown exact profile or glyph; an offline worker may later
promote a checksum-bound all-phase atlas only after an independent PNG row
matches exactly.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from fontTools.ttLib import TTFont

from experiments.exact_glyph_phase_atlas import (
    ExactGlyphPhaseAtlas, ExactGlyphPhaseAtlasCatalog, ExactGlyphPhaseAtlasSpec,
    _from_payload, _payload, compare_independent_phase_grid,
)


REQUEST_SCHEMA = "cooltype-offline-glyph-atlas-calibration-request-v1"
PROMOTION_SCHEMA = "cooltype-offline-glyph-atlas-calibration-promotion-v1"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def request_key(spec: ExactGlyphPhaseAtlasSpec) -> str:
    raw = json.dumps({"profile": list(spec.compatibility_key), "glyph_ids": list(spec.glyph_ids)}, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _capture_glyphs(spec: ExactGlyphPhaseAtlasSpec) -> str:
    """Choose one stable Unicode scalar for every requested glyph ID."""
    font = TTFont(spec.font_identity.path, fontNumber=spec.font_identity.face_index, lazy=True)
    try:
        cmap = font.getBestCmap() or {}
        by_id: dict[int, list[int]] = {}
        for codepoint, glyph_name in cmap.items():
            by_id.setdefault(int(font.getGlyphID(glyph_name)), []).append(int(codepoint))
        chars = []
        for glyph_id in spec.glyph_ids:
            candidates = [value for value in by_id.get(int(glyph_id), ()) if value >= 0x20 and chr(value) not in "\r\n"]
            if not candidates:
                raise LookupError(f"requested glyph ID {glyph_id} has no capturable Unicode scalar")
            chars.append(chr(min(candidates)))
        if len(set(chars)) != len(chars):
            raise LookupError("requested glyph IDs do not have distinct capturable Unicode scalars")
        return "".join(chars)
    finally:
        font.close()


def write_request(spec: ExactGlyphPhaseAtlasSpec, output_path: str | Path) -> dict:
    """Persist one unknown profile/glyph set without touching Photoshop."""
    spec.font_identity.verify_current_file()
    result = {
        "schema": REQUEST_SCHEMA, "request_key": request_key(spec), "spec": _payload(spec),
        "capture_glyphs": _capture_glyphs(spec),
        "runtime_policy": "unknown_profile_or_glyph_is_queue_offline_calibration; Photoshop_prohibited_at_runtime; unpromoted_request_is_error",
        "required_evidence": ["complete_checksum_bound_all_phase_glyph_grid", "independent_one_phase_glyph_grid_exact_alpha_match"],
    }
    output_path = Path(output_path); output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def _read_request(path: str | Path) -> tuple[dict, ExactGlyphPhaseAtlasSpec]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema") != REQUEST_SCHEMA:
        raise LookupError("unsupported glyph atlas calibration request")
    spec = _from_payload(data.get("spec")); spec.font_identity.verify_current_file()
    if data.get("request_key") != request_key(spec):
        raise LookupError("glyph atlas calibration request has a stale key")
    if data.get("capture_glyphs") != _capture_glyphs(spec):
        raise LookupError("glyph atlas calibration request has a stale capture glyph mapping")
    return data, spec


def promote_request(request_path: str | Path, manifest_path: str | Path, independent_phase_path: str | Path, phase: int, output_path: str | Path) -> dict:
    """Promote only a complete manifest with an independently equal phase row."""
    request_path, manifest_path, independent_phase_path = map(Path, (request_path, manifest_path, independent_phase_path))
    request, spec = _read_request(request_path)
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    image_path = manifest_path.parent / str(manifest_data.get("image_file", ""))
    frozen_at = request_path.stat().st_mtime_ns
    if any(not item.is_file() or item.stat().st_mtime_ns < frozen_at for item in (manifest_path, image_path, independent_phase_path)):
        raise LookupError("glyph atlas evidence predates its frozen calibration request")
    atlas = ExactGlyphPhaseAtlas.from_manifest(spec, manifest_path)
    proof = compare_independent_phase_grid(independent_phase_path, atlas, int(phase))
    if proof["mismatches"] != 0 or proof["exact_alpha_ratio"] != 1.0:
        raise LookupError("glyph atlas independent phase does not match exactly")
    result = {
        "schema": PROMOTION_SCHEMA, "request_file": str(request_path.resolve()), "request_sha256": _sha256(request_path),
        "request_key": request["request_key"], "manifest_file": str(manifest_path.resolve()), "manifest_sha256": _sha256(manifest_path),
        "independent_phase_file": str(independent_phase_path.resolve()), "independent_phase_sha256": _sha256(independent_phase_path),
        "independent_phase": proof, "passed": True,
        "runtime_policy": "offline_artifacts_only; exact_profile_and_all_glyph_ids_required; unknown_or_unpromoted_is_queue_offline_calibration",
    }
    output_path = Path(output_path); output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def action_for_request(catalog: ExactGlyphPhaseAtlasCatalog, spec: ExactGlyphPhaseAtlasSpec) -> str:
    """Return the only safe runtime action without invoking Photoshop."""
    try:
        catalog.require(spec, spec.glyph_ids)
        return "use_measured_glyph_atlas"
    except LookupError:
        return "queue_offline_glyph_atlas_calibration"
