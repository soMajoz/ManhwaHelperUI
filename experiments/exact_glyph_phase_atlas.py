"""Checksum-bound measured glyph atlas for one exact raster profile.

This is deliberately narrower than a font renderer: it can return pixels only
for glyph IDs that were measured for every subpixel phase.  A caller must use a
fallback route for every unknown glyph or raster-profile field.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.local_cooltype_api import FontFaceIdentity, phase_profile_runtime_key


SCHEMA = "cooltype-exact-glyph-phase-atlas-v1"


@dataclass(frozen=True)
class ExactGlyphPhaseAtlasSpec:
    font_identity: FontFaceIdentity
    anti_alias: str
    font_size_pt: float
    dpi: float
    horizontal_scale: float
    vertical_scale: float
    faux_bold: bool
    faux_italic: bool
    baseline_shift: float
    glyph_ids: tuple[int, ...]
    phase_count: int = 64
    tile_width: int = 80
    tile_height: int = 70
    tile_left: int = 20
    tile_baseline: int = 50

    def __post_init__(self) -> None:
        if not self.anti_alias or self.phase_count < 1 or self.tile_width < 1 or self.tile_height < 1:
            raise ValueError("glyph atlas profile and tile geometry must be positive")
        if not self.glyph_ids or len(set(self.glyph_ids)) != len(self.glyph_ids) or any(int(item) < 0 for item in self.glyph_ids):
            raise ValueError("glyph atlas requires unique non-negative glyph IDs")

    @property
    def compatibility_key(self) -> tuple[str, ...]:
        return phase_profile_runtime_key(
            self.font_identity, self.anti_alias, self.font_size_pt, self.dpi,
            self.horizontal_scale, self.vertical_scale, self.faux_bold,
            self.faux_italic, self.baseline_shift,
        ) + ("exact_glyph_phase_atlas", str(self.phase_count), str(self.tile_width), str(self.tile_height), str(self.tile_left), str(self.tile_baseline))


def _payload(spec: ExactGlyphPhaseAtlasSpec) -> dict:
    return {**asdict(spec), "glyph_ids": list(spec.glyph_ids)}


def _from_payload(data: object) -> ExactGlyphPhaseAtlasSpec:
    if not isinstance(data, dict) or not isinstance(data.get("font_identity"), dict):
        raise LookupError("glyph atlas spec payload is invalid")
    identity = FontFaceIdentity(**data["font_identity"])
    try:
        return ExactGlyphPhaseAtlasSpec(
            identity, str(data["anti_alias"]), float(data["font_size_pt"]), float(data["dpi"]),
            float(data["horizontal_scale"]), float(data["vertical_scale"]), bool(data["faux_bold"]),
            bool(data["faux_italic"]), float(data["baseline_shift"]), tuple(int(item) for item in data["glyph_ids"]),
            int(data.get("phase_count", 64)), int(data.get("tile_width", 80)), int(data.get("tile_height", 70)),
            int(data.get("tile_left", 20)), int(data.get("tile_baseline", 50)),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise LookupError("glyph atlas spec payload is invalid") from error


class ExactGlyphPhaseAtlas:
    def __init__(self, spec: ExactGlyphPhaseAtlasSpec, alpha: np.ndarray) -> None:
        expected = (spec.tile_height * spec.phase_count, spec.tile_width * len(spec.glyph_ids))
        if alpha.ndim != 2 or alpha.shape != expected:
            raise LookupError("glyph atlas PNG has invalid phase/tile geometry")
        self.spec = spec
        self._alpha = alpha.copy()
        self._glyph_columns = {glyph_id: index for index, glyph_id in enumerate(spec.glyph_ids)}

    def alpha_tile(self, glyph_id: int, phase: int) -> np.ndarray:
        if not 0 <= phase < self.spec.phase_count:
            raise LookupError("glyph phase is not calibrated")
        try:
            column = self._glyph_columns[int(glyph_id)]
        except KeyError as error:
            raise LookupError("glyph ID is not calibrated for this exact profile") from error
        y1 = phase * self.spec.tile_height; x1 = column * self.spec.tile_width
        return self._alpha[y1:y1 + self.spec.tile_height, x1:x1 + self.spec.tile_width].copy()

    def alpha_phase_grid(self, phase: int) -> np.ndarray:
        if not 0 <= phase < self.spec.phase_count:
            raise LookupError("glyph phase is not calibrated")
        top = phase * self.spec.tile_height
        return self._alpha[top:top + self.spec.tile_height].copy()

    def require_glyphs(self, glyph_ids: tuple[int, ...]) -> None:
        unknown = sorted(set(map(int, glyph_ids)).difference(self._glyph_columns))
        if unknown:
            raise LookupError(f"glyph atlas is incomplete for glyph IDs {unknown}")

    @classmethod
    def from_manifest(cls, spec: ExactGlyphPhaseAtlasSpec, path: str | Path) -> "ExactGlyphPhaseAtlas":
        spec.font_identity.verify_current_file()
        path = Path(path)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise LookupError("glyph atlas manifest is unreadable") from error
        stored = _from_payload(data.get("spec"))
        if data.get("schema") != SCHEMA or stored != spec or data.get("compatibility_key") != list(spec.compatibility_key):
            raise LookupError("glyph atlas manifest does not match the requested exact profile")
        image = path.parent / str(data.get("image_file", ""))
        if not image.is_file() or hashlib.sha256(image.read_bytes()).hexdigest() != data.get("image_sha256"):
            raise LookupError("glyph atlas PNG checksum is invalid")
        alpha = np.asarray(Image.open(image).convert("RGBA"))[:, :, 3]
        if data.get("expected_shape") != list(alpha.shape):
            raise LookupError("glyph atlas PNG shape is invalid")
        return cls(spec, alpha)


class ExactGlyphPhaseAtlasView:
    """One exact-profile view assembled from non-overlapping atlas parts."""

    def __init__(self, compatibility_key: tuple[str, ...], owners: dict[int, ExactGlyphPhaseAtlas]) -> None:
        self.compatibility_key, self._owners = compatibility_key, dict(owners)

    def alpha_tile(self, glyph_id: int, phase: int) -> np.ndarray:
        try:
            atlas = self._owners[int(glyph_id)]
        except KeyError as error:
            raise LookupError("glyph ID is not calibrated for this exact profile") from error
        return atlas.alpha_tile(int(glyph_id), phase)

    def require_glyphs(self, glyph_ids: tuple[int, ...]) -> None:
        unknown = sorted(set(map(int, glyph_ids)).difference(self._owners))
        if unknown:
            raise LookupError(f"glyph atlas is incomplete for glyph IDs {unknown}")


class ExactGlyphPhaseAtlasCatalog:
    def __init__(self, atlases: tuple[ExactGlyphPhaseAtlas, ...]) -> None:
        if not atlases:
            raise ValueError("glyph atlas catalog requires at least one atlas")
        grouped: dict[tuple[str, ...], dict[int, ExactGlyphPhaseAtlas]] = {}
        for atlas in atlases:
            owners = grouped.setdefault(atlas.spec.compatibility_key, {})
            for glyph_id in atlas.spec.glyph_ids:
                if glyph_id in owners:
                    raise ValueError("glyph atlas catalog repeats a measured glyph for one exact profile")
                owners[glyph_id] = atlas
        self._atlases = {key: ExactGlyphPhaseAtlasView(key, owners) for key, owners in grouped.items()}

    def require(self, spec: ExactGlyphPhaseAtlasSpec, glyph_ids: tuple[int, ...]) -> ExactGlyphPhaseAtlasView:
        spec.font_identity.verify_current_file()
        try:
            atlas = self._atlases[spec.compatibility_key]
        except KeyError as error:
            raise LookupError("no glyph atlas for this exact raster profile") from error
        atlas.require_glyphs(glyph_ids)
        return atlas


def build_manifest(spec: ExactGlyphPhaseAtlasSpec, image_path: str | Path, output_path: str | Path) -> dict:
    """Publish a complete all-phase measured grid, never a partial profile."""
    spec.font_identity.verify_current_file()
    image_path, output_path = Path(image_path).resolve(), Path(output_path)
    alpha = np.asarray(Image.open(image_path).convert("RGBA"))[:, :, 3]
    ExactGlyphPhaseAtlas(spec, alpha)
    parent = output_path.parent.resolve()
    result = {
        "schema": SCHEMA, "spec": _payload(spec), "compatibility_key": list(spec.compatibility_key),
        "runtime_policy": "offline_png_only; exact_profile_required; all_requested_glyph_ids_required; full_phase_coverage_required; unknown_glyph_or_profile_is_error",
        "image_file": str(image_path.relative_to(parent) if image_path.is_relative_to(parent) else image_path),
        "image_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(), "expected_shape": list(alpha.shape),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def compare_independent_phase_grid(reference_path: str | Path, atlas: ExactGlyphPhaseAtlas, phase: int) -> dict:
    """Compare a separately captured one-row glyph grid with one atlas phase."""
    reference_path = Path(reference_path)
    reference = np.asarray(Image.open(reference_path).convert("RGBA"))[:, :, 3]
    candidate = atlas.alpha_phase_grid(phase)
    if reference.shape != candidate.shape:
        raise LookupError("independent glyph phase has different tile geometry")
    return {
        "phase": phase,
        "reference_sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest(),
        "mismatches": int(np.count_nonzero(reference != candidate)),
        "exact_alpha_ratio": float(np.mean(reference == candidate)),
    }
