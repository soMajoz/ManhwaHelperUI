"""Measured alpha-nonzero collision masks for horizontal exact phase strips."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.exact_document_horizontal_phase_atlas import ExactDocumentHorizontalPhaseAtlas
from experiments.exact_document_run_atlas import ExactDocumentRunSpec


SCHEMA = "cooltype-exact-document-horizontal-collision-policy-v1"
POLICY = "photoshop_exported_alpha_nonzero_v1"


class ExactDocumentHorizontalCollisionPolicy:
    def __init__(self, spec: ExactDocumentRunSpec, chunks: tuple[tuple[int, np.ndarray], ...]) -> None:
        self.spec = spec
        self._atlas = ExactDocumentHorizontalPhaseAtlas(spec, chunks)

    def mask_phase(self, phase: int) -> np.ndarray:
        return self._atlas.alpha_phase(phase) > 0

    @classmethod
    def from_manifest(cls, spec: ExactDocumentRunSpec, manifest_path: str | Path) -> "ExactDocumentHorizontalCollisionPolicy":
        spec.verify_current_fonts()
        manifest_path = Path(manifest_path); data = json.loads(manifest_path.read_text(encoding="utf-8"))
        visual_manifest = manifest_path.parent / str(data.get("source_visual_manifest_file", ""))
        if data.get("schema") != SCHEMA or data.get("policy") != POLICY or data.get("runtime_key") != list(spec.runtime_key) or not visual_manifest.is_file() or hashlib.sha256(visual_manifest.read_bytes()).hexdigest() != data.get("source_visual_manifest_sha256"):
            raise LookupError("horizontal collision policy does not match the requested exact run")
        ExactDocumentHorizontalPhaseAtlas.from_manifest(spec, visual_manifest)
        chunks = []
        for item in data.get("chunks", []):
            path = manifest_path.parent / str(item.get("mask_file", ""))
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != item.get("sha256"):
                raise LookupError("horizontal collision chunk checksum is invalid")
            raw = np.asarray(Image.open(path).convert("L"))
            if not np.all((raw == 0) | (raw == 255)) or item.get("expected_shape") != [int(raw.shape[0]), int(raw.shape[1])]:
                raise LookupError("horizontal collision chunk is not a valid binary strip")
            chunks.append((int(item.get("phase_start", -1)), raw))
        return cls(spec, tuple(chunks))


def build_collision_policy(spec: ExactDocumentRunSpec, visual_manifest_path: str | Path, output_path: str | Path) -> dict:
    spec.verify_current_fonts()
    visual_manifest_path = Path(visual_manifest_path).resolve()
    visual = ExactDocumentHorizontalPhaseAtlas.from_manifest(spec, visual_manifest_path)
    source = json.loads(visual_manifest_path.read_text(encoding="utf-8"))
    output_path = Path(output_path); parent = output_path.parent.resolve(); mask_root = parent / "collision_chunks"; mask_root.mkdir(parents=True, exist_ok=True)
    entries = []
    for item in source["chunks"]:
        start = int(item["phase_start"]); image_path = visual_manifest_path.parent / item["image_file"]
        alpha = np.asarray(Image.open(image_path).convert("RGBA"))[:, :, 3]
        target = mask_root / f"chunk_{start:04d}.png"
        Image.fromarray(np.where(alpha > 0, 255, 0).astype(np.uint8), mode="L").save(target)
        entries.append({"phase_start": start, "mask_file": str(target.relative_to(parent)), "expected_shape": [int(alpha.shape[0]), int(alpha.shape[1])], "sha256": hashlib.sha256(target.read_bytes()).hexdigest()})
    # Re-open the produced policy before persisting success.
    result = {"schema": SCHEMA, "policy": POLICY, "runtime_key": list(spec.runtime_key), "measurement_contract": "Photoshop exact document PNG; collision ink iff exported alpha > 0", "source_visual_manifest_file": str(visual_manifest_path.relative_to(parent) if visual_manifest_path.is_relative_to(parent) else visual_manifest_path), "source_visual_manifest_sha256": hashlib.sha256(visual_manifest_path.read_bytes()).hexdigest(), "runtime_policy": "offline_binary_png_only; original_document_height_required; exact_run_key_required; full_phase_coverage_required; unknown_run_is_error", "chunks": entries}
    output_path.parent.mkdir(parents=True, exist_ok=True); output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    ExactDocumentHorizontalCollisionPolicy.from_manifest(spec, output_path)
    return result
