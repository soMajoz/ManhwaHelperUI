"""Checksum-bound logical collision masks for measured exact document runs.

The laboratory's established collision contract is deliberately narrow:
Photoshop rasterizes one point-text layer in a disposable transparent document,
exports it as PNG, and a pixel is collision ink iff its exported alpha is
non-zero.  This module freezes that *measured* policy into separate binary
PNG masks.  It does not extrapolate the policy to a different document run.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.exact_document_run_atlas import ExactDocumentRunAtlas, ExactDocumentRunSpec, _spec_from_payload, _spec_payload


POLICY_NAME = "photoshop_exported_alpha_nonzero_v1"
SCHEMA = "cooltype-exact-document-collision-policy-v1"


@dataclass(frozen=True)
class ExactDocumentCollisionPolicy:
    """Full, binary collision coverage for precisely one document run."""

    spec: ExactDocumentRunSpec
    phase_masks: dict[int, np.ndarray]

    def __post_init__(self) -> None:
        if set(self.phase_masks) != set(range(self.spec.phase_count)):
            raise LookupError("exact document collision policy must cover every phase")
        expected = (self.spec.height, self.spec.width)
        if any(mask.dtype != np.bool_ or mask.shape != expected for mask in self.phase_masks.values()):
            raise ValueError(f"exact document collision phase shape must be {expected} boolean mask")

    def mask_phase(self, phase: int) -> np.ndarray:
        try:
            return self.phase_masks[phase].copy()
        except KeyError as error:
            raise LookupError("exact document collision phase is not calibrated") from error

    @classmethod
    def from_manifest(cls, spec: ExactDocumentRunSpec, manifest_path: str | Path) -> "ExactDocumentCollisionPolicy":
        spec.font_identity.verify_current_file()
        manifest_path = Path(manifest_path)
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            data.get("schema") != SCHEMA
            or data.get("policy") != POLICY_NAME
            or data.get("runtime_key") != list(spec.runtime_key)
            or not isinstance(data.get("source_visual_manifest_sha256"), str)
        ):
            raise LookupError("exact document collision policy does not match the requested run")
        source_manifest = manifest_path.parent / str(data.get("source_visual_manifest_file", ""))
        if (
            not source_manifest.is_file()
            or hashlib.sha256(source_manifest.read_bytes()).hexdigest() != data["source_visual_manifest_sha256"]
        ):
            raise LookupError("exact document collision policy visual manifest checksum is invalid")
        source_data = json.loads(source_manifest.read_text(encoding="utf-8"))
        if source_data.get("schema") != "cooltype-exact-document-run-atlas-v1" or source_data.get("runtime_key") != list(spec.runtime_key):
            raise LookupError("exact document collision policy visual manifest is stale")
        # Validate every referenced Photoshop PNG before accepting derivative
        # masks.  The policy's own source hash only protects the manifest text.
        ExactDocumentRunAtlas.from_manifest(spec, source_manifest)
        source_entries = source_data.get("phases")
        if not isinstance(source_entries, list):
            raise LookupError("exact document collision policy visual manifest has no phase entries")
        source_sha_by_phase = {int(item.get("phase", -1)): item.get("sha256") for item in source_entries}
        masks: dict[int, np.ndarray] = {}
        entries = data.get("phases")
        if not isinstance(entries, list):
            raise ValueError("exact document collision policy has no phase entries")
        for item in entries:
            phase = int(item.get("phase", -1))
            path = manifest_path.parent / str(item.get("mask_file", ""))
            if (
                phase in masks
                or not path.is_file()
                or hashlib.sha256(path.read_bytes()).hexdigest() != item.get("sha256")
                or item.get("source_visual_png_sha256") != source_sha_by_phase.get(phase)
            ):
                raise LookupError("exact document collision mask checksum or phase is invalid")
            raw = np.asarray(Image.open(path).convert("L"))
            if not np.all((raw == 0) | (raw == 255)):
                raise LookupError("exact document collision mask is not binary")
            masks[phase] = raw == 255
        return cls(spec, masks)


class ExactDocumentCollisionPolicyCatalog:
    """Bounded collision-policy coverage; similar text is never substituted."""

    def __init__(self, policies: tuple[ExactDocumentCollisionPolicy, ...]) -> None:
        if not policies:
            raise ValueError("exact document collision catalog requires at least one policy")
        self._policies = {policy.spec.runtime_key: policy for policy in policies}
        if len(self._policies) != len(policies):
            raise ValueError("exact document collision catalog repeats a runtime key")

    def require(self, spec: ExactDocumentRunSpec) -> ExactDocumentCollisionPolicy:
        try:
            return self._policies[spec.runtime_key]
        except KeyError as error:
            raise LookupError("no exact-document collision policy for this text/canvas/anchor/profile") from error

    @classmethod
    def from_catalog_manifest(cls, path: str | Path) -> "ExactDocumentCollisionPolicyCatalog":
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("schema") != "cooltype-exact-document-collision-catalog-v1" or not isinstance(data.get("runs"), list):
            raise ValueError("unsupported exact document collision catalog manifest")
        policies = []
        for entry in data["runs"]:
            source = path.parent / str(entry.get("policy_file", ""))
            if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != entry.get("policy_sha256"):
                raise LookupError("exact document collision catalog source checksum does not match")
            spec = _spec_from_payload(entry.get("spec"))
            if entry.get("runtime_key") != list(spec.runtime_key):
                raise LookupError("exact document collision catalog source has a stale runtime key")
            policies.append(ExactDocumentCollisionPolicy.from_manifest(spec, source))
        return cls(tuple(policies))


def build_collision_policy(
    spec: ExactDocumentRunSpec,
    visual_manifest_path: str | Path,
    output_path: str | Path,
    *,
    mask_directory: str = "collision_masks",
) -> dict:
    """Freeze non-zero exported Photoshop alpha into checksum-bound masks.

    ``visual_manifest_path`` must be a complete exact-run manifest.  Every
    source PNG is checksum-verified before its binary mask is materialized, so
    a policy can never silently attach to altered visual data.
    """
    spec.font_identity.verify_current_file()
    visual_manifest_path = Path(visual_manifest_path).resolve()
    visual_data = json.loads(visual_manifest_path.read_text(encoding="utf-8"))
    if visual_data.get("schema") != "cooltype-exact-document-run-atlas-v1" or visual_data.get("runtime_key") != list(spec.runtime_key):
        raise LookupError("collision policy source is not the requested exact visual run")
    visual_entries = visual_data.get("phases")
    if not isinstance(visual_entries, list):
        raise ValueError("collision policy source has no visual phase entries")

    output_path = Path(output_path)
    parent = output_path.parent.resolve()
    mask_root = parent / mask_directory
    mask_root.mkdir(parents=True, exist_ok=True)
    phases = []
    seen: set[int] = set()
    for item in visual_entries:
        phase = int(item.get("phase", -1))
        source = visual_manifest_path.parent / str(item.get("image_file", ""))
        if phase in seen or not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != item.get("sha256"):
            raise LookupError("collision policy visual source checksum or phase is invalid")
        alpha = np.asarray(Image.open(source).convert("RGBA"))[:, :, 3]
        if alpha.shape != (spec.height, spec.width):
            raise LookupError("collision policy visual source has wrong canvas geometry")
        target = mask_root / f"phase_{phase:04d}.png"
        Image.fromarray(np.where(alpha > 0, 255, 0).astype(np.uint8), mode="L").save(target)
        phases.append({
            "phase": phase,
            "mask_file": str(target.relative_to(parent)),
            "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            "source_visual_png_sha256": item["sha256"],
        })
        seen.add(phase)
    if seen != set(range(spec.phase_count)):
        raise LookupError("collision policy source must cover every visual phase")

    result = {
        "schema": SCHEMA,
        "policy": POLICY_NAME,
        "runtime_key": list(spec.runtime_key),
        "measurement_contract": "Photoshop scratch point-text document; rasterize entire layer; transparent PNG export; collision ink iff exported alpha > 0",
        "source_visual_manifest_file": str(visual_manifest_path.relative_to(parent) if visual_manifest_path.is_relative_to(parent) else visual_manifest_path),
        "source_visual_manifest_sha256": hashlib.sha256(visual_manifest_path.read_bytes()).hexdigest(),
        "runtime_policy": "offline_binary_png_only; exact_run_key_required; full_phase_coverage_required; unknown_run_is_error",
        "phases": sorted(phases, key=lambda entry: entry["phase"]),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def build_collision_catalog_manifest(
    runs: tuple[tuple[ExactDocumentRunSpec, str | Path], ...], output_path: str | Path,
) -> dict:
    """Persist checksum-bound coverage for a bounded set of collision policies."""
    if not runs:
        raise ValueError("exact document collision catalog requires runs")
    output_path = Path(output_path)
    parent = output_path.parent.resolve()
    entries = []
    for spec, source in runs:
        source = Path(source).resolve()
        ExactDocumentCollisionPolicy.from_manifest(spec, source)
        entries.append({
            "spec": _spec_payload(spec),
            "runtime_key": list(spec.runtime_key),
            "policy_file": str(source.relative_to(parent) if source.is_relative_to(parent) else source),
            "policy_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        })
    result = {
        "schema": "cooltype-exact-document-collision-catalog-v1",
        "runtime_policy": "offline_binary_png_only; exact_run_key_required; unknown_run_is_error",
        "runs": entries,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
