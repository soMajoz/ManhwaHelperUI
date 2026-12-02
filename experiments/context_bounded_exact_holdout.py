"""Fresh, bounded visual holdout for the full-height exact-document route.

This is deliberately not evidence for the invalid token compositor or for an
arbitrary text renderer.  It proves one predeclared exact run only; all other
runs remain fail-closed.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from experiments.exact_document_horizontal_phase_atlas import (
    ExactDocumentHorizontalPhaseAtlas,
    compare_independent_phase,
)
from experiments.exact_document_run_atlas import ExactDocumentRunSpec, _spec_payload


FREEZE_SCHEMA = "cooltype-context-bounded-exact-route-freeze-v1"
REPORT_SCHEMA = "cooltype-context-bounded-exact-holdout-v1"
FORBIDDEN_DISCOVERY_TEXTS = ("BCDB", "CDB", "BCD", "BCDA", "A漢B")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze_route(spec: ExactDocumentRunSpec, phase: int, output_path: str | Path) -> dict:
    """Freeze an unused exact key before any holdout PNG is captured."""
    if spec.text in FORBIDDEN_DISCOVERY_TEXTS or not 0 <= phase < spec.phase_count:
        raise ValueError("fresh bounded holdout must use a new text and in-range phase")
    sources = (
        Path("experiments/cooltype_compat_lab.py"),
        Path("experiments/exact_document_horizontal_phase_atlas.py"),
        Path(__file__),
    )
    if any(not path.is_file() for path in sources):
        raise LookupError("route-freeze source is missing")
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError("bounded exact route is immutable once frozen")
    result = {
        "schema": FREEZE_SCHEMA,
        "scope": "one predeclared full-height exact document run; unknown runs are errors; not a universal context claim",
        "spec": _spec_payload(spec),
        "phase": phase,
        "forbidden_discovery_texts": list(FORBIDDEN_DISCOVERY_TEXTS),
        "source_sha256": {str(path): _sha256(path) for path in sources},
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def build_report(
    *,
    spec: ExactDocumentRunSpec,
    phase: int,
    freeze_path: str | Path,
    manifest_path: str | Path,
    reference_path: str | Path,
    output_path: str | Path,
) -> dict:
    """Verify a post-freeze independent reference and persist checksum evidence."""
    freeze_path, manifest_path, reference_path = map(Path, (freeze_path, manifest_path, reference_path))
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    if (
        freeze.get("schema") != FREEZE_SCHEMA
        or freeze.get("spec") != _spec_payload(spec)
        or freeze.get("phase") != phase
        or freeze.get("forbidden_discovery_texts") != list(FORBIDDEN_DISCOVERY_TEXTS)
    ):
        raise LookupError("bounded exact holdout route-freeze does not match the requested run")
    for raw_path, expected in freeze.get("source_sha256", {}).items():
        source = Path(raw_path)
        if not source.is_file() or _sha256(source) != expected:
            raise LookupError("bounded exact holdout route source changed after freeze")
    atlas = ExactDocumentHorizontalPhaseAtlas.from_manifest(spec, manifest_path)
    comparison = compare_independent_phase(reference_path, atlas, phase)
    chunk_paths = [manifest_path.parent / str(item["image_file"]) for item in json.loads(manifest_path.read_text(encoding="utf-8"))["chunks"]]
    capture_paths = [*chunk_paths, reference_path]
    if any(not path.is_file() or freeze_path.stat().st_mtime_ns > path.stat().st_mtime_ns for path in capture_paths):
        raise LookupError("bounded exact holdout capture predates its frozen route")
    result = {
        "schema": REPORT_SCHEMA,
        "scope": "DABC exact profile/canvas/anchor only; unknown run is an error; not a universal context claim",
        "kind": "truly_fresh_holdout",
        "route_frozen_before_holdout": True,
        "spec": _spec_payload(spec),
        "runtime_key": list(spec.runtime_key),
        "phase": phase,
        "route_freeze_path": str(freeze_path.resolve()),
        "route_freeze_sha256": _sha256(freeze_path),
        "atlas_manifest_path": str(manifest_path.resolve()),
        "atlas_manifest_sha256": _sha256(manifest_path),
        "reference_path": str(reference_path.resolve()),
        "reference_sha256": _sha256(reference_path),
        **comparison,
    }
    output_path = Path(output_path)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
