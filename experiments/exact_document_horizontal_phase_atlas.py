"""Checksum-bound horizontal phase strips for exact document runs.

Unlike vertical token grids, a strip retains the original document height and
puts each horizontal subpixel phase in a separate full-width slot.  Callers
must still validate a freshly captured independent phase before treating a
new capture route as exact.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.exact_document_run_atlas import ExactDocumentRunSpec, _spec_from_payload, _spec_payload


SCHEMA = "cooltype-exact-document-horizontal-phase-atlas-v1"


class ExactDocumentHorizontalPhaseAtlas:
    def __init__(self, spec: ExactDocumentRunSpec, chunks: tuple[tuple[int, np.ndarray], ...]) -> None:
        owners: dict[int, tuple[np.ndarray, int]] = {}
        for start, source_alpha in chunks:
            alpha = source_alpha.copy()
            if start < 0 or alpha.ndim != 2 or alpha.shape[0] != spec.height or alpha.shape[1] % spec.width:
                raise ValueError("horizontal phase chunks must contain full-height width-aligned slots")
            count = alpha.shape[1] // spec.width
            for phase in range(start, start + count):
                if phase in owners or phase >= spec.phase_count:
                    raise LookupError("horizontal phase chunks overlap or exceed the exact run")
                owners[phase] = (alpha, phase - start)
        if set(owners) != set(range(spec.phase_count)):
            raise LookupError("horizontal phase atlas must cover every exact run phase")
        self.spec, self._owners = spec, owners

    def alpha_phase(self, phase: int) -> np.ndarray:
        try:
            alpha, slot = self._owners[phase]
        except KeyError as error:
            raise LookupError("horizontal phase is not calibrated") from error
        return alpha[:, slot * self.spec.width:(slot + 1) * self.spec.width].copy()

    @classmethod
    def from_manifest(cls, spec: ExactDocumentRunSpec, manifest_path: str | Path) -> "ExactDocumentHorizontalPhaseAtlas":
        spec.verify_current_fonts()
        manifest_path = Path(manifest_path)
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if data.get("schema") != SCHEMA or data.get("runtime_key") != list(spec.runtime_key):
            raise LookupError("horizontal phase manifest does not match the requested exact run")
        if spec.fallback_identities:
            from experiments.photoshop_fallback_chain import verify_record
            record = manifest_path.parent / str(data.get("fallback_chain_record_file", ""))
            if not record.is_file() or hashlib.sha256(record.read_bytes()).hexdigest() != data.get("fallback_chain_record_sha256"):
                raise LookupError("horizontal phase fallback-chain record checksum is invalid")
            verify_record(record, base_identity=spec.font_identity, fallback_identities=spec.fallback_identities, text=spec.text, size_pt=spec.font_size_pt)
        elif "fallback_chain_record_file" in data or "fallback_chain_record_sha256" in data:
            raise LookupError("horizontal phase manifest declares an unexpected fallback-chain record")
        chunks = []
        for item in data.get("chunks", []):
            source = manifest_path.parent / str(item.get("image_file", ""))
            if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != item.get("sha256"):
                raise LookupError("horizontal phase PNG checksum is invalid")
            alpha = np.asarray(Image.open(source).convert("RGBA"))[:, :, 3]
            if item.get("expected_shape") != [spec.height, alpha.shape[1]]:
                raise LookupError("horizontal phase PNG shape is invalid")
            chunks.append((int(item.get("phase_start", -1)), alpha))
        return cls(spec, tuple(chunks))


class ExactDocumentHorizontalPhaseAtlasCatalog:
    """Bounded exact-run coverage backed by horizontal phase strips."""

    def __init__(self, atlases: tuple[ExactDocumentHorizontalPhaseAtlas, ...]) -> None:
        if not atlases:
            raise ValueError("horizontal phase catalog requires at least one atlas")
        self._atlases = {atlas.spec.runtime_key: atlas for atlas in atlases}
        if len(self._atlases) != len(atlases):
            raise ValueError("horizontal phase catalog repeats an exact run key")

    def require(self, spec: ExactDocumentRunSpec) -> ExactDocumentHorizontalPhaseAtlas:
        try:
            return self._atlases[spec.runtime_key]
        except KeyError as error:
            raise LookupError("no horizontal phase atlas for this exact text/canvas/anchor/profile") from error

    @classmethod
    def from_catalog_manifest(cls, path: str | Path) -> "ExactDocumentHorizontalPhaseAtlasCatalog":
        path = Path(path); data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("schema") != "cooltype-exact-document-horizontal-phase-catalog-v1" or not isinstance(data.get("runs"), list):
            raise ValueError("unsupported horizontal phase catalog manifest")
        atlases = []
        for entry in data["runs"]:
            source = path.parent / str(entry.get("manifest_file", ""))
            if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != entry.get("manifest_sha256"):
                raise LookupError("horizontal phase catalog source checksum is invalid")
            spec = _spec_from_payload(entry.get("spec"))
            if entry.get("runtime_key") != list(spec.runtime_key):
                raise LookupError("horizontal phase catalog source has a stale run key")
            atlases.append(ExactDocumentHorizontalPhaseAtlas.from_manifest(spec, source))
        return cls(tuple(atlases))


def build_manifest(
    spec: ExactDocumentRunSpec, chunks: tuple[tuple[int, str | Path], ...], output_path: str | Path,
    *, fallback_chain_record: str | Path | None = None,
) -> dict:
    """Persist only full-height, contiguous complete horizontal phase slots."""
    spec.verify_current_fonts()
    resolved = tuple((int(start), Path(path).resolve()) for start, path in chunks)
    atlas = ExactDocumentHorizontalPhaseAtlas(spec, tuple(
        (start, np.asarray(Image.open(path).convert("RGBA"))[:, :, 3]) for start, path in resolved
    ))
    output_path = Path(output_path); parent = output_path.parent.resolve()
    fallback_entry = {}
    if spec.fallback_identities:
        if fallback_chain_record is None:
            raise LookupError("exact run with fallbacks requires a Photoshop fallback-chain record")
        from experiments.photoshop_fallback_chain import verify_record
        record = Path(fallback_chain_record).resolve()
        verify_record(record, base_identity=spec.font_identity, fallback_identities=spec.fallback_identities, text=spec.text, size_pt=spec.font_size_pt)
        fallback_entry = {
            "fallback_chain_record_file": str(record.relative_to(parent) if record.is_relative_to(parent) else record),
            "fallback_chain_record_sha256": hashlib.sha256(record.read_bytes()).hexdigest(),
        }
    elif fallback_chain_record is not None:
        raise ValueError("fallback-chain record is forbidden for a run without fallbacks")
    entries = []
    for start, path in sorted(resolved):
        alpha = np.asarray(Image.open(path).convert("RGBA"))[:, :, 3]
        entries.append({"phase_start": start, "image_file": str(path.relative_to(parent) if path.is_relative_to(parent) else path), "expected_shape": [int(alpha.shape[0]), int(alpha.shape[1])], "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    result = {"schema": SCHEMA, "runtime_key": list(spec.runtime_key), "runtime_policy": "offline_png_only; original_document_height_required; full_phase_coverage_required; exact_text_canvas_anchor_profile_required; fallback_chain_required_when_declared; unknown_run_is_error", "chunks": entries, **fallback_entry}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def build_catalog_manifest(runs: tuple[tuple[ExactDocumentRunSpec, str | Path], ...], output_path: str | Path) -> dict:
    if not runs:
        raise ValueError("horizontal phase catalog requires exact-run manifests")
    output_path = Path(output_path); parent = output_path.parent.resolve(); entries = []
    for spec, source in runs:
        source = Path(source).resolve(); ExactDocumentHorizontalPhaseAtlas.from_manifest(spec, source)
        entries.append({"spec": _spec_payload(spec), "runtime_key": list(spec.runtime_key), "manifest_file": str(source.relative_to(parent) if source.is_relative_to(parent) else source), "manifest_sha256": hashlib.sha256(source.read_bytes()).hexdigest()})
    result = {"schema": "cooltype-exact-document-horizontal-phase-catalog-v1", "runtime_policy": "offline_png_only; exact_run_key_required; unknown_run_is_error", "runs": entries}
    output_path.parent.mkdir(parents=True, exist_ok=True); output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def compare_independent_phase(reference_path: str | Path, atlas: ExactDocumentHorizontalPhaseAtlas, phase: int) -> dict:
    """Report exact alpha parity against a separately captured full document."""
    reference_path = Path(reference_path)
    reference = np.asarray(Image.open(reference_path).convert("RGBA"))[:, :, 3]
    candidate = atlas.alpha_phase(phase)
    if reference.shape != candidate.shape:
        raise LookupError("independent phase reference has a different exact document geometry")
    mismatches = int(np.count_nonzero(reference != candidate))
    return {"phase": phase, "reference_sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest(), "mismatches": mismatches, "exact_alpha_ratio": float(np.mean(reference == candidate))}
