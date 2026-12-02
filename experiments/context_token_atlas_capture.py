"""Resumable offline Photoshop capture for fixed-anchor context-token atlases.

The capture artifact is intentionally separate from the runtime reader.  It
may use Photoshop as a laboratory instrument; the resulting manifest and PNGs
are the only inputs accepted by ``ContextTokenPhaseAtlas`` at runtime.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.context_token_atlas import (
    ContextTokenAtlasSpec,
    ContextTokenKey,
    build_context_token_manifest,
)
from experiments.offline_glyph_atlas_capture_worker import restart_photoshop
from experiments.context_token_effect_capture_lab import capture_context_token_phase_grid


@dataclass(frozen=True)
class ContextTokenCaptureRequest:
    spec: ContextTokenAtlasSpec
    tokens: tuple[ContextTokenKey, ...]
    phase_rows: int = 64

    def __post_init__(self) -> None:
        if not self.tokens or len(set(self.tokens)) != len(self.tokens):
            raise ValueError("context token capture requires unique non-empty keys")
        if self.phase_rows < 1 or self.spec.phase_count % self.phase_rows:
            raise ValueError("context token capture phase rows must evenly divide the full phase range")


def _identity_payload(request: ContextTokenCaptureRequest) -> dict:
    identity = request.spec.font_identity
    return {
        "path": identity.path,
        "face_index": identity.face_index,
        "postscript_name": identity.postscript_name,
        "sha256": identity.sha256,
        "units_per_em": identity.units_per_em,
    }


def _spec_payload(request: ContextTokenCaptureRequest) -> dict:
    spec = request.spec
    return {
        "font_identity": _identity_payload(request),
        "anti_alias": spec.anti_alias,
        "font_size_pt": spec.font_size_pt,
        "dpi": spec.dpi,
        "phase_count": spec.phase_count,
        "phase_tie_policy": spec.phase_tie_policy,
        "anchor_x": spec.anchor_x,
        "anchor_y": spec.anchor_y,
        "vertical_phase_y": spec.vertical_phase_y,
        "stroke_px": spec.stroke_px,
        "tile_width": spec.tile_width,
        "tile_height": spec.tile_height,
        "document_geometry_verified": spec.document_geometry_verified,
        "crop": {
            "left": spec.crop.left,
            "top": spec.crop.top,
            "width": spec.crop.width,
            "height": spec.crop.height,
        },
        "runtime_key": list(spec.runtime_key),
    }


def _key_payload(key: ContextTokenKey) -> dict:
    return {"left": key.left, "token": key.token, "right": key.right}


def build_capture_manifest(request: ContextTokenCaptureRequest) -> dict:
    return {
        "schema": "cooltype-context-token-atlas-capture-v1",
        "runtime_policy": "offline_photoshop_capture_only; runtime_reads_checksum_verified_pngs; incomplete_capture_is_error",
        "spec": _spec_payload(request),
        "capture_phase_rows": request.phase_rows,
        "tokens": [
            {
                "key": _key_payload(key),
                "ranges": [
                    {
                        "phase_start": start,
                        "image_file": f"token_{index:04d}_phase_{start:04d}.png",
                        "expected_shape": [request.phase_rows * request.spec.tile_height, request.spec.tile_width],
                        "status": "pending",
                    }
                    for start in range(0, request.spec.phase_count, request.phase_rows)
                ],
            }
            for index, key in enumerate(request.tokens)
        ],
    }


def validate_token_png(path: Path, expected_shape: list[int] | tuple[int, int]) -> bool:
    if not path.is_file():
        return False
    try:
        return list(np.asarray(Image.open(path).convert("RGBA"))[:, :, 3].shape) == list(expected_shape)
    except Exception:
        return False


def _matches_checksum(path: Path, recorded: object) -> bool:
    return isinstance(recorded, str) and hashlib.sha256(path.read_bytes()).hexdigest() == recorded


def _assert_matching_request(existing: dict, request: ContextTokenCaptureRequest) -> None:
    if existing.get("schema") != "cooltype-context-token-atlas-capture-v1":
        raise ValueError("unsupported context token capture manifest schema")
    if existing.get("spec") != _spec_payload(request):
        raise ValueError("existing context token capture belongs to a different exact raster request")
    if existing.get("capture_phase_rows") != request.phase_rows:
        raise ValueError("existing context token capture uses a different phase chunk geometry")
    expected = [_key_payload(key) for key in request.tokens]
    actual = [item.get("key") for item in existing.get("tokens", []) if isinstance(item, dict)]
    if actual != expected:
        raise ValueError("existing context token capture belongs to different context keys")


def capture_or_resume(request: ContextTokenCaptureRequest, root: Path) -> dict:
    """Capture only missing/corrupt context tokens and bind each PNG checksum."""
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else build_capture_manifest(request)
    _assert_matching_request(manifest, request)
    for item, key in zip(manifest["tokens"], request.tokens):
        ranges = item.get("ranges", [])
        if not isinstance(ranges, list) or not ranges:
            raise ValueError("context token capture manifest has no phase ranges")
        for phase_range in ranges:
            path = root / phase_range["image_file"]
            if validate_token_png(path, phase_range["expected_shape"]) and _matches_checksum(path, phase_range.get("sha256")):
                phase_range["status"] = "complete"
                continue
            for attempt in range(2):
                try:
                    capture_context_token_phase_grid(
                        path,
                        request.spec.font_identity.postscript_name,
                        request.spec.font_size_pt,
                        request.spec.dpi,
                        request.spec.anti_alias,
                        (key.left + key.token + key.right,),
                        phase_count=request.spec.phase_count,
                        phase_start=int(phase_range["phase_start"]),
                        phase_rows=request.phase_rows,
                        tile_width=request.spec.tile_width,
                        tile_height=request.spec.tile_height,
                        anchor_x=request.spec.anchor_x,
                        anchor_y=request.spec.anchor_y + request.spec.vertical_phase_y,
                        stroke_px=request.spec.stroke_px,
                    )
                    if not validate_token_png(path, phase_range["expected_shape"]):
                        raise RuntimeError(f"Photoshop produced invalid context token PNG for {key.serialized!r}")
                    break
                except Exception:
                    if attempt:
                        raise
                    restart_photoshop()
            phase_range["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            phase_range["status"] = "complete"
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def complete(manifest: dict, root: Path) -> bool:
    tokens = manifest.get("tokens", [])
    return isinstance(tokens, list) and bool(tokens) and all(
        isinstance(item.get("ranges"), list) and bool(item["ranges"])
        and all(
            phase_range.get("status") == "complete"
            and validate_token_png(root / str(phase_range.get("image_file", "")), phase_range.get("expected_shape", []))
            and _matches_checksum(root / str(phase_range.get("image_file", "")), phase_range.get("sha256"))
            for phase_range in item["ranges"]
        )
        for item in tokens
    )


def build_runtime_manifest(root: Path, output_path: Path) -> dict:
    """Convert a verified capture directory into the runtime-only manifest."""
    capture_manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if capture_manifest.get("schema") != "cooltype-context-token-atlas-capture-v1" or not complete(capture_manifest, root):
        raise LookupError("context token capture is incomplete or corrupted")
    spec_data = capture_manifest["spec"]
    identity_data = spec_data["font_identity"]
    from experiments.context_token_atlas import ContextTokenAtlasSpec, TokenCrop
    from experiments.local_cooltype_api import FontFaceIdentity
    identity = FontFaceIdentity(
        path=str(Path(identity_data["path"]).resolve()),
        face_index=int(identity_data["face_index"]),
        postscript_name=str(identity_data["postscript_name"]),
        sha256=str(identity_data["sha256"]),
        units_per_em=int(identity_data["units_per_em"]),
    )
    identity.verify_current_file()
    crop_data = spec_data["crop"]
    spec = ContextTokenAtlasSpec(
        identity, str(spec_data["anti_alias"]), float(spec_data["font_size_pt"]), float(spec_data["dpi"]),
        int(spec_data["phase_count"]), str(spec_data["phase_tie_policy"]),
            float(spec_data["anchor_x"]), float(spec_data["anchor_y"]), int(spec_data["tile_width"]), int(spec_data["tile_height"]),
            TokenCrop(int(crop_data["left"]), int(crop_data["top"]), int(crop_data["width"]), int(crop_data["height"])),
            bool(spec_data.get("document_geometry_verified", False)), float(spec_data.get("vertical_phase_y", 0.0)), float(spec_data.get("stroke_px", 0.0)),
        )
    if spec_data.get("runtime_key") != list(spec.runtime_key):
        raise ValueError("context token capture manifest raster key is stale")
    paths = {}
    for index, item in enumerate(capture_manifest["tokens"]):
        ranges = sorted(item["ranges"], key=lambda value: int(value["phase_start"]))
        expected_start = 0
        alpha_ranges = []
        for phase_range in ranges:
            if int(phase_range["phase_start"]) != expected_start:
                raise ValueError("context token phase ranges are not contiguous")
            alpha_ranges.append(np.asarray(Image.open(root / str(phase_range["image_file"])).convert("RGBA"))[:, :, 3])
            expected_start += alpha_ranges[-1].shape[0] // spec.tile_height
        if expected_start != spec.phase_count:
            raise LookupError("context token phase coverage is incomplete")
        alpha = np.concatenate(alpha_ranges, axis=0)
        runtime_png = root / f"runtime_token_{index:04d}.png"
        rgba = np.zeros((*alpha.shape, 4), dtype=np.uint8)
        rgba[:, :, 3] = alpha
        Image.fromarray(rgba).save(runtime_png)
        key = ContextTokenKey(str(item["key"]["left"]), str(item["key"]["token"]), str(item["key"]["right"]))
        paths[key] = runtime_png
    return build_context_token_manifest(spec, paths, output_path)
