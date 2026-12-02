"""Frozen offline capture route for one bounded exact document run.

The route keeps the original document height and stores horizontal phase slots.
It is intentionally run-specific: a verified artifact covers exactly one text,
canvas, anchor, font identity and AA configuration; every other request fails
closed in the existing exact-run backend.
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
from experiments.exact_document_horizontal_phase_atlas import build_manifest, compare_independent_phase
from experiments.exact_document_run_atlas import ExactDocumentRunSpec, _spec_from_payload, _spec_payload


FREEZE_NAME = "route_freeze.json"
VISUAL_MANIFEST = "visual_manifest.json"
COLLISION_MANIFEST = "collision_manifest.json"
VERIFY_NAME = "independent_verification.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_hashes() -> dict[str, str]:
    paths = (
        Path("experiments/exact_document_run_capture.py"),
        Path("experiments/cooltype_compat_lab.py"),
        Path("experiments/exact_document_horizontal_phase_atlas.py"),
        Path("experiments/exact_document_horizontal_collision_policy.py"),
    )
    return {str(path).replace("\\", "/"): _sha256(path) for path in paths}


def freeze_route(root: Path, spec: ExactDocumentRunSpec, *, phase_rows: int, verification_phase: int) -> dict:
    """Freeze the exact capture contract before any phase PNG is created."""
    if phase_rows < 1 or spec.phase_count % phase_rows or not 0 <= verification_phase < spec.phase_count:
        raise ValueError("phase chunk geometry or independent phase is invalid")
    path = root / FREEZE_NAME
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    spec.verify_current_fonts()
    data = {
        "schema": "cooltype-exact-document-horizontal-capture-route-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "bounded exact visual and collision run; unknown run is an error",
        "spec": _spec_payload(spec),
        "phase_rows": phase_rows,
        "verification_phase": verification_phase,
        "capture_sources_sha256": _source_hashes(),
    }
    root.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data


def _read_freeze(root: Path) -> tuple[dict, ExactDocumentRunSpec]:
    path = root / FREEZE_NAME
    if not path.exists():
        raise RuntimeError("exact run must be frozen before capture")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != "cooltype-exact-document-horizontal-capture-route-v1":
        raise RuntimeError("unsupported exact run capture schema")
    if data.get("capture_sources_sha256") != _source_hashes():
        raise RuntimeError("capture source changed after route freeze")
    spec = _spec_from_payload(data.get("spec"))
    spec.verify_current_fonts()
    return data, spec


def _valid_chunk(path: Path, spec: ExactDocumentRunSpec, slots: int) -> bool:
    try:
        alpha = np.asarray(Image.open(path).convert("RGBA"))[:, :, 3]
        return alpha.shape == (spec.height, spec.width * slots) and bool(np.any(alpha))
    except Exception:
        return False


def capture_and_verify(root: Path) -> dict:
    """Capture/checksum-bind all phases, then compare one independent document."""
    freeze, spec = _read_freeze(root)
    rows = int(freeze["phase_rows"])
    chunks: list[tuple[int, Path]] = []
    for start in range(0, spec.phase_count, rows):
        path = root / f"phase_{start:04d}.png"
        if not _valid_chunk(path, spec, rows):
            capture_point_text_horizontal_phase_strip(
                path, spec.text, spec.font_identity.postscript_name, spec.font_size_pt, spec.dpi, spec.anti_alias,
                width=spec.width, height=spec.height, anchor_x=spec.anchor_x, baseline_y=spec.baseline_y,
                phase_count=spec.phase_count, phase_start=start, strip_count=rows,
            )
        if not _valid_chunk(path, spec, rows):
            raise RuntimeError(f"invalid horizontal phase chunk {start}")
        chunks.append((start, path))
    visual_path = root / VISUAL_MANIFEST
    build_manifest(spec, tuple(chunks), visual_path)
    from experiments.exact_document_horizontal_phase_atlas import ExactDocumentHorizontalPhaseAtlas
    atlas = ExactDocumentHorizontalPhaseAtlas.from_manifest(spec, visual_path)
    phase = int(freeze["verification_phase"])
    independent = root / f"independent_phase_{phase:04d}.png"
    if not _valid_chunk(independent, spec, 1):
        capture_exact_document_run_phase(
            independent, spec.text, spec.font_identity.postscript_name, spec.font_size_pt, spec.dpi, spec.anti_alias,
            width=spec.width, height=spec.height, anchor_x=spec.anchor_x, baseline_y=spec.baseline_y,
            phase=phase, phase_count=spec.phase_count,
        )
    result = compare_independent_phase(independent, atlas, phase)
    verification = {
        "schema": "cooltype-exact-document-horizontal-independent-verification-v1",
        "route_freeze_sha256": _sha256(root / FREEZE_NAME),
        "visual_manifest_sha256": _sha256(visual_path),
        "independent": result,
        "passed": result["mismatches"] == 0,
        "scope": "exact text/canvas/anchor/profile only; no universal parity claim",
    }
    (root / VERIFY_NAME).write_text(json.dumps(verification, ensure_ascii=False, indent=2), encoding="utf-8")
    if not verification["passed"]:
        raise RuntimeError("independent exact-run verification failed")
    build_collision_policy(spec, visual_path, root / COLLISION_MANIFEST)
    return verification

