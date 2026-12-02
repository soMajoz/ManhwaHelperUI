"""Fail-closed atlas for a complete text run in its original document geometry.

Unlike token grids, a phase is stored as its own PNG with the exact canvas and
point-text anchor used by the reference document.  This is intentionally
expensive, but it avoids claiming that a tall tile document reproduces the
CoolType state of a production-sized canvas.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.local_cooltype_api import FontFaceIdentity, phase_profile_runtime_key


@dataclass(frozen=True)
class ExactDocumentRunSpec:
    font_identity: FontFaceIdentity
    anti_alias: str
    font_size_pt: float
    dpi: float
    text: str
    width: int
    height: int
    anchor_x: int
    baseline_y: int
    phase_count: int = 512
    fallback_identities: tuple[FontFaceIdentity, ...] = ()

    def __post_init__(self) -> None:
        if not self.text or self.width < 1 or self.height < 1 or self.phase_count < 1:
            raise ValueError("exact document run requires text, a non-empty canvas, and phases")
        if not 0 <= self.anchor_x < self.width or not 0 <= self.baseline_y < self.height:
            raise ValueError("run anchor must lie inside its exact document canvas")
        keys = tuple(identity.cache_key for identity in self.fallback_identities)
        if len(set(keys)) != len(keys):
            raise ValueError("exact document fallbacks must not repeat a font identity")

    @property
    def runtime_key(self) -> tuple[str, ...]:
        fallbacks = tuple(
            item
            for identity in self.fallback_identities
            for item in (identity.sha256, str(identity.face_index), identity.postscript_name)
        )
        key = phase_profile_runtime_key(self.font_identity, self.anti_alias, self.font_size_pt, self.dpi) + (
            "exact_document_run", hashlib.sha256(self.text.encode("utf-8")).hexdigest(),
            "canvas", f"{self.width}x{self.height}",
            "anchor", f"{self.anchor_x},{self.baseline_y}",
            "phase_count", str(self.phase_count),
        )
        return key if not self.fallback_identities else key + (
            "fallback_count", str(len(self.fallback_identities)), "fallbacks", *fallbacks,
        )

    def verify_current_fonts(self) -> None:
        self.font_identity.verify_current_file()
        for identity in self.fallback_identities:
            identity.verify_current_file()


class ExactDocumentRunAtlas:
    """Read-only full-document alpha PNGs keyed by their measured phase."""

    def __init__(self, spec: ExactDocumentRunSpec, phases: dict[int, np.ndarray]):
        if set(phases) != set(range(spec.phase_count)):
            raise LookupError("exact document run atlas must cover every phase")
        expected = (spec.height, spec.width)
        if any(value.ndim != 2 or value.shape != expected for value in phases.values()):
            raise ValueError(f"exact document run phase shape must be {expected}")
        self.spec = spec
        self._phases = {phase: value.copy() for phase, value in phases.items()}

    def alpha_phase(self, phase: int) -> np.ndarray:
        if phase not in self._phases:
            raise LookupError("exact document run phase is not calibrated")
        return self._phases[phase].copy()

    @classmethod
    def from_manifest(cls, spec: ExactDocumentRunSpec, manifest_path: str | Path) -> "ExactDocumentRunAtlas":
        spec.verify_current_fonts()
        manifest_path = Path(manifest_path)
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if data.get("schema") != "cooltype-exact-document-run-atlas-v1" or data.get("runtime_key") != list(spec.runtime_key):
            raise LookupError("exact document run manifest does not match the requested run geometry")
        entries = data.get("phases")
        if not isinstance(entries, list):
            raise ValueError("exact document run manifest has no phase entries")
        phases = {}
        for item in entries:
            phase = int(item.get("phase", -1))
            path = manifest_path.parent / str(item.get("image_file", ""))
            if phase in phases or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != item.get("sha256"):
                raise LookupError("exact document run PNG checksum or phase is invalid")
            phases[phase] = np.asarray(Image.open(path).convert("RGBA"))[:, :, 3]
        return cls(spec, phases)


class ExactDocumentRunAtlasCatalog:
    """Bounded exact-run coverage; no similar-text or geometry fallback."""

    def __init__(self, atlases: tuple[ExactDocumentRunAtlas, ...]):
        if not atlases:
            raise ValueError("exact document run catalog requires at least one atlas")
        self._atlases = {atlas.spec.runtime_key: atlas for atlas in atlases}
        if len(self._atlases) != len(atlases):
            raise ValueError("exact document run catalog repeats a runtime key")

    def require(self, spec: ExactDocumentRunSpec) -> ExactDocumentRunAtlas:
        try:
            return self._atlases[spec.runtime_key]
        except KeyError as error:
            raise LookupError("no exact-document run atlas for this text/canvas/anchor/profile") from error

    @classmethod
    def from_catalog_manifest(cls, path: str | Path) -> "ExactDocumentRunAtlasCatalog":
        path = Path(path); data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("schema") != "cooltype-exact-document-run-catalog-v1" or not isinstance(data.get("runs"), list):
            raise ValueError("unsupported exact document run catalog manifest")
        atlases = []
        for entry in data["runs"]:
            source = path.parent / str(entry.get("manifest_file", ""))
            if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != entry.get("manifest_sha256"):
                raise LookupError("exact document run catalog source checksum does not match")
            spec = _spec_from_payload(entry.get("spec"))
            if entry.get("runtime_key") != list(spec.runtime_key):
                raise LookupError("exact document run catalog source has a stale runtime key")
            atlases.append(ExactDocumentRunAtlas.from_manifest(spec, source))
        return cls(tuple(atlases))


def _identity_payload(identity: FontFaceIdentity) -> dict:
    return {"path":identity.path,"face_index":identity.face_index,"postscript_name":identity.postscript_name,"sha256":identity.sha256,"units_per_em":identity.units_per_em}


def _spec_payload(spec: ExactDocumentRunSpec) -> dict:
    identity = spec.font_identity
    return {"font_identity":_identity_payload(identity),"fallback_identities":[_identity_payload(item) for item in spec.fallback_identities],"anti_alias":spec.anti_alias,"font_size_pt":spec.font_size_pt,"dpi":spec.dpi,"text":spec.text,"width":spec.width,"height":spec.height,"anchor_x":spec.anchor_x,"baseline_y":spec.baseline_y,"phase_count":spec.phase_count}


def _spec_from_payload(data: object) -> ExactDocumentRunSpec:
    if not isinstance(data, dict) or not isinstance(data.get("font_identity"), dict):
        raise ValueError("exact document run catalog spec is invalid")
    font = data["font_identity"]
    identity = FontFaceIdentity(str(Path(font["path"]).resolve()),int(font["face_index"]),str(font["postscript_name"]),str(font["sha256"]),int(font["units_per_em"]))
    fallback_data = data.get("fallback_identities", [])
    if not isinstance(fallback_data, list) or any(not isinstance(item, dict) for item in fallback_data):
        raise ValueError("exact document fallback identities are invalid")
    fallbacks = tuple(FontFaceIdentity(str(Path(item["path"]).resolve()),int(item["face_index"]),str(item["postscript_name"]),str(item["sha256"]),int(item["units_per_em"])) for item in fallback_data)
    return ExactDocumentRunSpec(identity,str(data["anti_alias"]),float(data["font_size_pt"]),float(data["dpi"]),str(data["text"]),int(data["width"]),int(data["height"]),int(data["anchor_x"]),int(data["baseline_y"]),int(data["phase_count"]),fallbacks)


def build_manifest(spec: ExactDocumentRunSpec, phase_paths: dict[int, str | Path], output_path: str | Path) -> dict:
    """Validate and persist all full-canvas phase PNGs for one exact run."""
    spec.verify_current_fonts()
    resolved = {int(phase): Path(path).resolve() for phase, path in phase_paths.items()}
    ExactDocumentRunAtlas(spec, {
        phase: np.asarray(Image.open(path).convert("RGBA"))[:, :, 3]
        for phase, path in resolved.items()
    })
    output_path = Path(output_path)
    parent = output_path.parent.resolve()
    result = {
        "schema": "cooltype-exact-document-run-atlas-v1",
        "runtime_key": list(spec.runtime_key),
        "runtime_policy": "offline_png_only; full_phase_coverage_required; exact_text_and_canvas_required; no_renderer_fallback",
        "phases": [
            {"phase": phase, "image_file": str(path.relative_to(parent) if path.is_relative_to(parent) else path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for phase, path in sorted(resolved.items())
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def build_catalog_manifest(runs: tuple[tuple[ExactDocumentRunSpec, str | Path], ...], output_path: str | Path) -> dict:
    """Persist bounded run coverage; every source manifest is hash-bound."""
    if not runs:
        raise ValueError("exact document run catalog requires runs")
    output_path = Path(output_path); parent = output_path.parent.resolve(); entries = []
    for spec, source in runs:
        source = Path(source).resolve(); ExactDocumentRunAtlas.from_manifest(spec, source)
        entries.append({"spec":_spec_payload(spec),"runtime_key":list(spec.runtime_key),"manifest_file":str(source.relative_to(parent) if source.is_relative_to(parent) else source),"manifest_sha256":hashlib.sha256(source.read_bytes()).hexdigest()})
    result={"schema":"cooltype-exact-document-run-catalog-v1","runtime_policy":"offline_png_only; exact_run_key_required; unknown_run_is_error","runs":entries}
    output_path.parent.mkdir(parents=True,exist_ok=True);output_path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8");return result
