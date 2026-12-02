"""Frozen exact-run capture for text requiring an explicit Photoshop fallback chain.

It is separate from the non-fallback route protocol so completed captures keep
their source hashes stable.  Photoshop is used only while producing offline
PNG evidence; runtime reads the resulting checksummed artifacts only.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.cooltype_compat_lab import capture_exact_document_run_phase, capture_point_text_horizontal_phase_strip
from experiments.exact_document_horizontal_collision_policy import build_collision_policy
from experiments.exact_document_horizontal_phase_atlas import ExactDocumentHorizontalPhaseAtlas, build_manifest, compare_independent_phase
from experiments.exact_document_run_atlas import ExactDocumentRunSpec, _spec_from_payload, _spec_payload
from experiments.photoshop_fallback_chain import verify_record


FREEZE_NAME = "route_freeze.json"
VISUAL_MANIFEST = "visual_manifest.json"
COLLISION_MANIFEST = "collision_manifest.json"
VERIFY_NAME = "independent_verification.json"
SCHEMA = "cooltype-exact-document-horizontal-fallback-capture-route-v1"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_hashes() -> dict[str, str]:
    paths = (
        Path("experiments/exact_document_fallback_run_capture.py"),
        Path("experiments/cooltype_compat_lab.py"),
        Path("experiments/exact_document_horizontal_phase_atlas.py"),
        Path("experiments/exact_document_horizontal_collision_policy.py"),
        Path("experiments/photoshop_fallback_chain.py"),
    )
    return {str(path).replace("\\", "/"): _sha256(path) for path in paths}


def freeze_route(root: Path, spec: ExactDocumentRunSpec, fallback_chain_record: str | Path, *, phase_rows: int, verification_phase: int) -> dict:
    """Freeze exact fonts, fallback proof, phase geometry, and sources first."""
    if not spec.fallback_identities:
        raise ValueError("fallback capture route requires declared fallback identities")
    if phase_rows < 1 or spec.phase_count % phase_rows or not 0 <= verification_phase < spec.phase_count:
        raise ValueError("fallback capture phase geometry is invalid")
    path = root / FREEZE_NAME
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    spec.verify_current_fonts()
    record = Path(fallback_chain_record).resolve()
    verify_record(record, base_identity=spec.font_identity, fallback_identities=spec.fallback_identities, text=spec.text, size_pt=spec.font_size_pt)
    root.mkdir(parents=True, exist_ok=True)
    result = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "bounded exact fallback visual/collision run; unknown run is an error",
        "spec": _spec_payload(spec), "phase_rows": phase_rows, "verification_phase": verification_phase,
        "fallback_chain_record_file": str(record), "fallback_chain_record_sha256": _sha256(record),
        "capture_sources_sha256": _source_hashes(),
    }
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def read_freeze(root: Path) -> tuple[dict, ExactDocumentRunSpec, Path]:
    path = root / FREEZE_NAME
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != SCHEMA or data.get("capture_sources_sha256") != _source_hashes():
        raise RuntimeError("fallback exact run freeze is stale or unsupported")
    spec = _spec_from_payload(data.get("spec"))
    if not spec.fallback_identities:
        raise RuntimeError("fallback exact run freeze lost its fallback identities")
    spec.verify_current_fonts()
    record = Path(str(data.get("fallback_chain_record_file", "")))
    if not record.is_file() or _sha256(record) != data.get("fallback_chain_record_sha256"):
        raise RuntimeError("fallback exact run chain evidence is invalid")
    verify_record(record, base_identity=spec.font_identity, fallback_identities=spec.fallback_identities, text=spec.text, size_pt=spec.font_size_pt)
    return data, spec, record


def _valid_chunk(path: Path, spec: ExactDocumentRunSpec, slots: int) -> bool:
    try:
        alpha = np.asarray(Image.open(path).convert("RGBA"))[:, :, 3]
        return alpha.shape == (spec.height, spec.width * slots) and bool(np.any(alpha))
    except Exception:
        return False


def capture_and_verify(root: Path) -> dict:
    """Capture all phases and independently verify a fallback-aware exact run."""
    freeze, spec, fallback_record = read_freeze(root)
    rows = int(freeze["phase_rows"]); chunks = []
    for start in range(0, spec.phase_count, rows):
        path = root / f"phase_{start:04d}.png"
        if not _valid_chunk(path, spec, rows):
            capture_point_text_horizontal_phase_strip(path, spec.text, spec.font_identity.postscript_name, spec.font_size_pt, spec.dpi, spec.anti_alias, width=spec.width, height=spec.height, anchor_x=spec.anchor_x, baseline_y=spec.baseline_y, phase_count=spec.phase_count, phase_start=start, strip_count=rows)
        if not _valid_chunk(path, spec, rows):
            raise RuntimeError(f"invalid fallback horizontal phase chunk {start}")
        chunks.append((start, path))
    visual_path = root / VISUAL_MANIFEST
    build_manifest(spec, tuple(chunks), visual_path, fallback_chain_record=fallback_record)
    atlas = ExactDocumentHorizontalPhaseAtlas.from_manifest(spec, visual_path)
    phase = int(freeze["verification_phase"]); independent_path = root / f"independent_phase_{phase:04d}.png"
    if not _valid_chunk(independent_path, spec, 1):
        capture_exact_document_run_phase(independent_path, spec.text, spec.font_identity.postscript_name, spec.font_size_pt, spec.dpi, spec.anti_alias, width=spec.width, height=spec.height, anchor_x=spec.anchor_x, baseline_y=spec.baseline_y, phase=phase, phase_count=spec.phase_count)
    independent = compare_independent_phase(independent_path, atlas, phase)
    result = {
        "schema": "cooltype-exact-document-horizontal-independent-verification-v1",
        "route_freeze_sha256": _sha256(root / FREEZE_NAME), "visual_manifest_sha256": _sha256(visual_path),
        "fallback_chain_record_sha256": _sha256(fallback_record), "independent": independent,
        "passed": independent["mismatches"] == 0,
        "scope": "exact text/canvas/anchor/profile/fallback-chain only; no universal parity claim",
    }
    (root / VERIFY_NAME).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if not result["passed"]:
        raise RuntimeError("fallback exact run independent verification failed")
    build_collision_policy(spec, visual_path, root / COLLISION_MANIFEST)
    return result
