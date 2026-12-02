"""Resumable offline Photoshop capture for exact-face glyph phase atlases.

Each small chunk is a separate, disposable Photoshop document. Runtime reads
only the saved PNGs and manifest; it never invokes Photoshop or substitutes a
different renderer for a missing chunk.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.cooltype_compat_lab import PHASE_COUNT, capture_glyph_phase_grid
from experiments.exact_phase_glyph_atlas import TILE_HEIGHT, TILE_WIDTH
from experiments.local_cooltype_api import FontFaceIdentity, phase_profile_runtime_key


DEFAULT_CHUNK_SIZE = 16


@dataclass(frozen=True)
class AtlasCaptureRequest:
    font_identity: FontFaceIdentity
    anti_alias: str
    font_size_pt: float
    dpi: float
    glyphs: str
    chunk_size: int = DEFAULT_CHUNK_SIZE

    def __post_init__(self) -> None:
        if not self.glyphs or len(set(self.glyphs)) != len(self.glyphs):
            raise ValueError("atlas request glyphs must be non-empty and unique")
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be positive")

    @property
    def runtime_key(self) -> tuple[str, ...]:
        return phase_profile_runtime_key(self.font_identity, self.anti_alias, self.font_size_pt, self.dpi)

    def chunks(self) -> tuple[str, ...]:
        return tuple(self.glyphs[index:index + self.chunk_size] for index in range(0, len(self.glyphs), self.chunk_size))


def _request_payload(request: AtlasCaptureRequest) -> dict:
    identity = request.font_identity
    return {
        "font_identity": {
            "path": identity.path,
            "face_index": identity.face_index,
            "postscript_name": identity.postscript_name,
            "sha256": identity.sha256,
            "units_per_em": identity.units_per_em,
        },
        "anti_alias": request.anti_alias,
        "font_size_pt": request.font_size_pt,
        "dpi": request.dpi,
        "glyphs": request.glyphs,
        "chunk_size": request.chunk_size,
        "runtime_profile_key_v2": list(request.runtime_key),
    }


def build_manifest(request: AtlasCaptureRequest) -> dict:
    chunks = []
    for index, glyphs in enumerate(request.chunks()):
        chunks.append({
            "index": index,
            "glyphs": glyphs,
            "image_file": f"chunk_{index:04d}.png",
            "expected_shape": [PHASE_COUNT * TILE_HEIGHT, len(glyphs) * TILE_WIDTH],
            "status": "pending",
        })
    return {
        "schema": "cooltype-chunked-glyph-atlas-capture-v1",
        "runtime_policy": "offline_capture_only; runtime_reads_png; missing_chunk_is_error",
        "request": _request_payload(request),
        "chunks": chunks,
    }


def validate_chunk(path: Path, expected_shape: list[int] | tuple[int, int]) -> bool:
    if not path.exists():
        return False
    try:
        alpha = np.asarray(Image.open(path).convert("RGBA"))[:, :, 3]
    except Exception:
        return False
    return list(alpha.shape) == list(expected_shape)


def _assert_matching_request(existing: dict, request: AtlasCaptureRequest) -> None:
    if existing.get("schema") != "cooltype-chunked-glyph-atlas-capture-v1":
        raise ValueError("unsupported atlas capture manifest schema")
    if existing.get("request") != _request_payload(request):
        raise ValueError("existing capture manifest belongs to a different exact raster request")


def capture_or_resume(request: AtlasCaptureRequest, root: Path) -> dict:
    """Capture only missing chunks; completed chunks are validated and reused."""
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else build_manifest(request)
    _assert_matching_request(manifest, request)
    for chunk in manifest["chunks"]:
        path = root / chunk["image_file"]
        if validate_chunk(path, chunk["expected_shape"]):
            chunk["status"] = "complete"
            continue
        capture_glyph_phase_grid(
            path, request.font_identity.postscript_name, request.font_size_pt,
            request.dpi, request.anti_alias, glyphs=chunk["glyphs"],
        )
        if not validate_chunk(path, chunk["expected_shape"]):
            raise RuntimeError(f"Photoshop produced invalid atlas chunk {chunk['index']}")
        chunk["status"] = "complete"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def complete(manifest: dict, root: Path) -> bool:
    return all(
        chunk.get("status") == "complete" and validate_chunk(root / chunk["image_file"], chunk["expected_shape"])
        for chunk in manifest.get("chunks", [])
    )


def ascii_printable_request(
    identity: FontFaceIdentity,
    *, anti_alias: str = "strong", font_size_pt: float = 30.0,
    dpi: float = 72.0, chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> AtlasCaptureRequest:
    # Space is shaped by advance and carries no collision ink tile.
    glyphs = "!\"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~"
    return AtlasCaptureRequest(identity, anti_alias, font_size_pt, dpi, glyphs, chunk_size)
