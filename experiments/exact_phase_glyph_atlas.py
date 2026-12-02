"""Strict local runtime for a Photoshop-measured 64-phase glyph atlas.

The atlas is an offline artifact: a PNG captured by the probe script plus a
manifest tied to an exact face/raster configuration.  Runtime only reads those
files; it never opens Photoshop and never substitutes another rasterizer when
a glyph, phase, or identity is missing.

This first artifact intentionally covers the measured glyph grid only.  It is
the safe building block for a full cmap atlas, not a claim of arbitrary-text
parity by itself.
"""

from __future__ import annotations

import json
import os
import math
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.cooltype_compat_lab import GLYPH_GRID_TEXT, PHASE_COUNT
from experiments.local_cooltype_api import FontFaceIdentity, phase_profile_runtime_key
from utils.font_registry import get_font_path


TILE_WIDTH = 80
TILE_HEIGHT = 70
TILE_LEFT = 20
TILE_BASELINE = 50
DEFAULT_ROOT = Path("tmp/cooltype_glyph_grid")
DEFAULT_MANIFEST = DEFAULT_ROOT / "exact_glyph_atlas_manifest.json"


def _phase_units(x: float, phase_count: int, tie_policy: str) -> int:
    value = float(x) * phase_count
    lower = math.floor(value)
    fraction = value - lower
    if abs(fraction - 0.5) <= 1e-7:
        if tie_policy == "half_up":
            return lower + 1
        if tie_policy == "half_down":
            return lower
        raise LookupError("exact phase tie policy is not calibrated for this raster profile")
    return math.floor(value + 0.5)


@dataclass(frozen=True)
class ExactGlyphAtlasSpec:
    font_identity: FontFaceIdentity
    anti_alias: str
    font_size_pt: float
    dpi: float
    image_file: str
    glyphs: str
    phase_count: int = PHASE_COUNT
    tile_width: int = TILE_WIDTH
    tile_height: int = TILE_HEIGHT
    phase_tie_policy: str = "unknown"

    @property
    def runtime_key(self) -> tuple[str, ...]:
        return phase_profile_runtime_key(
            self.font_identity, self.anti_alias, self.font_size_pt, self.dpi,
        )


class ExactPhaseGlyphAtlas:
    """Immutable phase/glyph masks with a fail-closed lookup contract."""

    def __init__(self, spec: ExactGlyphAtlasSpec, alpha: np.ndarray):
        expected_shape = (
            spec.phase_count * spec.tile_height,
            len(spec.glyphs) * spec.tile_width,
        )
        if alpha.shape != expected_shape:
            raise ValueError(f"atlas image shape {alpha.shape} does not match {expected_shape}")
        if len(set(spec.glyphs)) != len(spec.glyphs):
            raise ValueError("atlas glyph list must not contain duplicate characters")
        self.spec = spec
        self._alpha = alpha.copy()
        self._glyph_index = {glyph: index for index, glyph in enumerate(spec.glyphs)}

    @classmethod
    def from_png(cls, spec: ExactGlyphAtlasSpec, image_path: str | Path) -> "ExactPhaseGlyphAtlas":
        alpha = np.asarray(Image.open(image_path).convert("RGBA"))[:, :, 3]
        return cls(spec, alpha)

    def alpha_tile(self, glyph: str, phase: int) -> np.ndarray:
        if len(glyph) != 1:
            raise ValueError("glyph lookup expects exactly one Unicode character")
        if glyph not in self._glyph_index:
            raise LookupError(f"Glyph {glyph!r} is not calibrated in exact phase atlas")
        if not 0 <= int(phase) < self.spec.phase_count:
            raise LookupError(f"Phase {phase!r} is not calibrated in exact phase atlas")
        index = self._glyph_index[glyph]
        y1, y2 = int(phase) * self.spec.tile_height, (int(phase) + 1) * self.spec.tile_height
        x1, x2 = index * self.spec.tile_width, (index + 1) * self.spec.tile_width
        return self._alpha[y1:y2, x1:x2].copy()

    def binary_tile(self, glyph: str, phase: int) -> np.ndarray:
        return self.alpha_tile(glyph, phase) > 0

    def recompose_grid(self) -> np.ndarray:
        """Losslessly rebuild the source grid; validates tile addressability."""
        output = np.zeros_like(self._alpha)
        for phase in range(self.spec.phase_count):
            for glyph in self.spec.glyphs:
                index = self._glyph_index[glyph]
                y1, y2 = phase * self.spec.tile_height, (phase + 1) * self.spec.tile_height
                x1, x2 = index * self.spec.tile_width, (index + 1) * self.spec.tile_width
                output[y1:y2, x1:x2] = self.alpha_tile(glyph, phase)
        return output


class PhaseRangeGlyphAtlas:
    """Exact atlas assembled from contiguous horizontal-phase PNG ranges."""

    def __init__(
        self, spec: ExactGlyphAtlasSpec, ranges: tuple[tuple[int, np.ndarray], ...],
    ) -> None:
        if spec.phase_count < 1 or not ranges:
            raise ValueError("phase-range atlas requires phases and ranges")
        expected_start = 0
        owners: dict[int, tuple[np.ndarray, int]] = {}
        expected_width = len(spec.glyphs) * spec.tile_width
        for start, alpha in sorted(ranges, key=lambda item: item[0]):
            if start != expected_start or alpha.ndim != 2 or alpha.shape[1] != expected_width or alpha.shape[0] % spec.tile_height:
                raise ValueError("phase ranges must be contiguous compatible PNG strips")
            rows = alpha.shape[0] // spec.tile_height
            stored = alpha.copy()
            for phase in range(start, start + rows):
                owners[phase] = (stored, phase - start)
            expected_start += rows
        if expected_start != spec.phase_count:
            raise LookupError(f"phase-range atlas is incomplete: expected {spec.phase_count}, got {expected_start}")
        self.spec, self._owners = spec, owners
        self._glyph_index = {glyph: index for index, glyph in enumerate(spec.glyphs)}

    @property
    def runtime_key(self) -> tuple[str, ...]:
        """Exact raster identity including the horizontal phase resolution."""
        return self.spec.runtime_key + ("horizontal_phase_count", str(self.spec.phase_count), "phase_tie_policy", self.spec.phase_tie_policy)

    @classmethod
    def from_png_ranges(
        cls, spec: ExactGlyphAtlasSpec, ranges: tuple[tuple[int, str | Path], ...],
    ) -> "PhaseRangeGlyphAtlas":
        """Load only premeasured local PNG ranges; never invoke a renderer."""
        loaded = tuple(
            (start, np.asarray(Image.open(path).convert("RGBA"))[:, :, 3])
            for start, path in ranges
        )
        return cls(spec, loaded)

    @classmethod
    def from_manifest(cls, spec: ExactGlyphAtlasSpec, manifest_path: str | Path) -> "PhaseRangeGlyphAtlas":
        manifest_path = Path(manifest_path)
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected_key = spec.runtime_key + ("horizontal_phase_count", str(spec.phase_count), "phase_tie_policy", spec.phase_tie_policy)
        if data.get("schema") != "cooltype-phase-range-atlas-v1" or data.get("runtime_key") != list(expected_key) or data.get("glyphs") != spec.glyphs:
            raise LookupError("phase-range manifest does not match the requested exact atlas")
        ranges = []
        for item in data.get("ranges", []):
            path = manifest_path.parent / str(item.get("path", ""))
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != item.get("sha256"):
                raise LookupError("phase-range PNG checksum does not match manifest")
            ranges.append((int(item["phase_start"]), path))
        return cls.from_png_ranges(spec, tuple(ranges))

    def alpha_tile(self, glyph: str, phase: int) -> np.ndarray:
        if glyph not in self._glyph_index or phase not in self._owners:
            raise LookupError("glyph or horizontal phase is not calibrated")
        alpha, local_phase = self._owners[phase]
        x1 = self._glyph_index[glyph] * self.spec.tile_width
        y1 = local_phase * self.spec.tile_height
        return alpha[y1:y1 + self.spec.tile_height, x1:x1 + self.spec.tile_width].copy()

    def compose_point_glyphs(self, placements: list[tuple[str, float, float]], width: int, height: int) -> np.ndarray:
        """Compose fully covered range-atlas glyphs at their measured phase."""
        output = np.zeros((height, width), dtype=np.uint8)
        for glyph, x, baseline in placements:
            units = _phase_units(float(x), self.spec.phase_count, self.spec.phase_tie_policy)
            y = math.floor(float(baseline) + 0.5)
            if abs(float(baseline) - y) > 1e-6:
                raise LookupError("range atlas has no vertical phase")
            x_px, phase = divmod(int(units), self.spec.phase_count)
            tile = self.alpha_tile(glyph, phase)
            left, top = x_px - TILE_LEFT, y - TILE_BASELINE
            right, bottom = left + self.spec.tile_width, top + self.spec.tile_height
            sx1, sy1 = max(0, -left), max(0, -top)
            sx2, sy2 = self.spec.tile_width - max(0, right - width), self.spec.tile_height - max(0, bottom - height)
            if sx1 < sx2 and sy1 < sy2:
                output[max(top, 0):min(bottom, height), max(left, 0):min(right, width)] = np.maximum(
                    output[max(top, 0):min(bottom, height), max(left, 0):min(right, width)], tile[sy1:sy2, sx1:sx2]
                )
        return output


def compose_simple_shaped_text(
    text: str, atoms: list, atlases: dict[str, PhaseRangeGlyphAtlas],
    *, start_x: float, baseline_y: float, width: int, height: int,
) -> np.ndarray:
    """Local exact composition for one-codepoint shaped atoms only.

    Complex clusters deliberately fail until a token/glyph-ID atlas is
    calibrated; silently decomposing them would invalidate parity.
    """
    output = np.zeros((height, width), dtype=np.uint8)
    x = float(start_x)
    selected_key: tuple[str, ...] | None = None
    for atom in atoms:
        if atom.end_idx - atom.start_idx != 1 or len(atom.glyphs) != 1:
            raise LookupError("complex shaped cluster requires a token or glyph-ID atlas")
        shaped_glyph = atom.glyphs[0]
        if getattr(shaped_glyph, "x_offset", 0.0) or getattr(shaped_glyph, "y_offset", 0.0):
            raise LookupError("positioned shaped glyph requires a token or glyph-ID atlas")
        glyph = text[atom.start_idx:atom.end_idx]
        if glyph.isspace():
            x += atom.advance_px
            continue
        atlas = atlases.get(glyph)
        if atlas is None:
            raise LookupError(f"no exact phase atlas for glyph {glyph!r}")
        if selected_key is None:
            selected_key = atlas.runtime_key
        elif atlas.runtime_key != selected_key:
            raise LookupError("text run mixes incompatible exact raster atlases")
        output = np.maximum(output, atlas.compose_point_glyphs([(glyph, x, baseline_y)], width, height))
        x += atom.advance_px
    return output


def build_phase_range_manifest(
    spec: ExactGlyphAtlasSpec, ranges: tuple[tuple[int, str | Path], ...], output_path: str | Path,
) -> dict:
    """Persist an auditable local-only manifest after fail-closed range validation."""
    atlas = PhaseRangeGlyphAtlas.from_png_ranges(spec, ranges)
    output_path = Path(output_path)
    parent = output_path.parent.resolve()
    entries = []
    for start, path in ranges:
        path = Path(path).resolve()
        entries.append({"phase_start": start, "path": os.path.relpath(path, parent).replace("\\", "/"), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    result = {"schema": "cooltype-phase-range-atlas-v1", "runtime_key": list(atlas.runtime_key), "glyphs": spec.glyphs, "phase_count": spec.phase_count, "ranges": entries, "runtime_policy": "offline_png_only; full_contiguous_phase_coverage_required"}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


class ChunkedExactPhaseGlyphAtlas:
    """Read a complete chunked atlas directory with no renderer fallback."""

    def __init__(self, runtime_key: tuple[str, ...], chunks: tuple[ExactPhaseGlyphAtlas, ...]):
        if not chunks:
            raise ValueError("chunked atlas requires at least one chunk")
        glyph_owner: dict[str, ExactPhaseGlyphAtlas] = {}
        for chunk in chunks:
            if chunk.spec.runtime_key != runtime_key:
                raise ValueError("chunk uses a different exact raster key")
            for glyph in chunk.spec.glyphs:
                if glyph in glyph_owner:
                    raise ValueError(f"duplicate calibrated glyph across chunks: {glyph!r}")
                glyph_owner[glyph] = chunk
        self.runtime_key = runtime_key
        self._chunks = chunks
        self._glyph_owner = glyph_owner

    @classmethod
    def from_directory(cls, root: str | Path) -> "ChunkedExactPhaseGlyphAtlas":
        root = Path(root)
        manifest_path = root / "manifest.json"
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if data.get("schema") != "cooltype-chunked-glyph-atlas-capture-v1":
            raise ValueError("unsupported chunked atlas manifest schema")
        request = data.get("request")
        if not isinstance(request, dict):
            raise ValueError("chunked atlas manifest has no request")
        identity_data = request.get("font_identity")
        if not isinstance(identity_data, dict):
            raise ValueError("chunked atlas request has no exact font identity")
        identity = FontFaceIdentity(
            path=str(Path(identity_data["path"]).resolve()),
            face_index=int(identity_data["face_index"]),
            postscript_name=str(identity_data["postscript_name"]),
            sha256=str(identity_data["sha256"]),
            units_per_em=int(identity_data["units_per_em"]),
        )
        identity.verify_current_file()
        runtime_key = phase_profile_runtime_key(
            identity, str(request["anti_alias"]), float(request["font_size_pt"]), float(request["dpi"]),
        )
        if request.get("runtime_profile_key_v2") != list(runtime_key):
            raise ValueError("chunked atlas manifest raster key does not match its exact identity")
        chunks = []
        for item in data.get("chunks", []):
            if not isinstance(item, dict) or item.get("status") != "complete":
                raise LookupError("chunked atlas is incomplete")
            glyphs = str(item.get("glyphs", ""))
            expected = [PHASE_COUNT * TILE_HEIGHT, len(glyphs) * TILE_WIDTH]
            if item.get("expected_shape") != expected:
                raise ValueError("chunked atlas manifest has invalid expected tile shape")
            image_path = root / str(item.get("image_file", ""))
            alpha = np.asarray(Image.open(image_path).convert("RGBA"))[:, :, 3]
            spec = ExactGlyphAtlasSpec(
                identity, str(request["anti_alias"]), float(request["font_size_pt"]), float(request["dpi"]),
                image_path.name, glyphs,
            )
            chunks.append(ExactPhaseGlyphAtlas(spec, alpha))
        return cls(runtime_key, tuple(chunks))

    @property
    def glyphs(self) -> frozenset[str]:
        return frozenset(self._glyph_owner)

    def alpha_tile(self, glyph: str, phase: int) -> np.ndarray:
        try:
            return self._glyph_owner[glyph].alpha_tile(glyph, phase)
        except KeyError as exc:
            raise LookupError(f"Glyph {glyph!r} is not calibrated in chunked exact atlas") from exc


class ExactPhaseGlyphAtlasCatalog:
    """Incrementally compose multiple completed atlas sessions for one key."""

    def __init__(self, atlases: tuple[ChunkedExactPhaseGlyphAtlas, ...]):
        if not atlases:
            raise ValueError("atlas catalog requires at least one completed atlas")
        key = atlases[0].runtime_key
        owners: dict[str, ChunkedExactPhaseGlyphAtlas] = {}
        for atlas in atlases:
            if atlas.runtime_key != key:
                raise ValueError("atlas catalog cannot mix raster configurations")
            for glyph in atlas.glyphs:
                if glyph in owners:
                    raise ValueError(f"duplicate calibrated glyph across atlas sessions: {glyph!r}")
                owners[glyph] = atlas
        self.runtime_key = key
        self._atlases = atlases
        self._owners = owners

    @classmethod
    def from_directories(cls, roots: list[str | Path] | tuple[str | Path, ...]) -> "ExactPhaseGlyphAtlasCatalog":
        return cls(tuple(ChunkedExactPhaseGlyphAtlas.from_directory(root) for root in roots))

    @property
    def glyphs(self) -> frozenset[str]:
        return frozenset(self._owners)

    def alpha_tile(self, glyph: str, phase: int) -> np.ndarray:
        try:
            return self._owners[glyph].alpha_tile(glyph, phase)
        except KeyError as exc:
            raise LookupError(f"Glyph {glyph!r} is not calibrated in exact atlas catalog") from exc

    def require_text_coverage(self, text: str) -> None:
        """Fail closed before selecting this exact artifact for a text run."""
        missing = "".join(dict.fromkeys(glyph for glyph in text if glyph not in self._owners))
        if missing:
            raise LookupError(f"exact atlas catalog has no calibrated glyphs for: {missing!r}")

    def compose_point_glyphs(self, placements: list[tuple[str, float, float]], width: int, height: int) -> np.ndarray:
        """Compose measured point-text glyphs using the capture coordinate contract.

        Each placement is ``(glyph, x_baseline_origin, y_baseline)`` in pixels.
        Horizontal origins must lie on the measured 1/64-pixel phase grid; the
        capture has no vertical phase dimension, so vertical fractional origins
        deliberately fail rather than interpolate unknown CoolType data.
        """
        if width <= 0 or height <= 0:
            raise ValueError("composition canvas must be non-empty")
        output = np.zeros((height, width), dtype=np.uint8)
        for glyph, x, baseline in placements:
            phase_units = math.floor(float(x) * PHASE_COUNT + 0.5)
            baseline_px = math.floor(float(baseline) + 0.5)
            if abs(float(baseline) - baseline_px) > 1e-6:
                raise LookupError("exact atlas has no calibrated vertical phase")
            phase = int(phase_units) % PHASE_COUNT
            x_px = int(phase_units) // PHASE_COUNT
            tile = self.alpha_tile(glyph, phase)
            left, top = x_px - TILE_LEFT, baseline_px - TILE_BASELINE
            right, bottom = left + TILE_WIDTH, top + TILE_HEIGHT
            sx1, sy1 = max(0, -left), max(0, -top)
            sx2, sy2 = TILE_WIDTH - max(0, right - width), TILE_HEIGHT - max(0, bottom - height)
            if sx1 < sx2 and sy1 < sy2:
                output[max(0, top):min(height, bottom), max(0, left):min(width, right)] = np.maximum(
                    output[max(0, top):min(height, bottom), max(0, left):min(width, right)],
                    tile[sy1:sy2, sx1:sx2],
                )
        return output


def build_catalog_manifest(
    roots: list[str | Path] | tuple[str | Path, ...],
    output_path: str | Path,
    *,
    required_glyphs: str = "",
) -> dict:
    """Persist a runtime-only catalog and its explicit coverage gap."""
    catalog = ExactPhaseGlyphAtlasCatalog.from_directories(roots)
    glyphs = "".join(sorted(catalog.glyphs))
    missing = "".join(glyph for glyph in required_glyphs if glyph not in catalog.glyphs)
    output_path = Path(output_path)
    output_parent = output_path.parent.resolve()
    source_directories = [
        os.path.relpath(Path(root).resolve(), output_parent).replace("\\", "/")
        for root in roots
    ]
    result = {
        "schema": "cooltype-exact-phase-glyph-atlas-catalog-v1",
        "runtime_profile_key_v2": list(catalog.runtime_key),
        "source_directories": source_directories,
        "glyphs": glyphs,
        "glyph_count": len(glyphs),
        "required_glyphs": required_glyphs,
        "missing_required_glyphs": missing,
        "complete_for_required_glyphs": not missing,
        "runtime_policy": "offline_png_only; missing_glyph_is_error; no_renderer_fallback",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def require_complete_catalog(
    manifest_path: str | Path,
    *,
    expected_runtime_key: tuple[str, ...] | None = None,
) -> ExactPhaseGlyphAtlasCatalog:
    """Load a catalog only when its on-disk coverage contract still holds.

    The catalog JSON is a report, not an authority: this gate rebuilds the
    catalog from its source sessions.  That catches edited manifests, stale
    checksums/identity, incomplete chunks, and any glyph coverage regression
    before an atlas can be selected by a local runtime.
    """
    manifest_path = Path(manifest_path)
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if data.get("schema") != "cooltype-exact-phase-glyph-atlas-catalog-v1":
        raise ValueError("unsupported exact atlas catalog manifest schema")
    roots = data.get("source_directories")
    if not isinstance(roots, list) or not roots or not all(isinstance(root, str) and root for root in roots):
        raise ValueError("atlas catalog manifest has no source directories")
    manifest_parent = manifest_path.parent.resolve()
    source_roots = [
        root_path if root_path.is_absolute() else manifest_parent / root_path
        for root in roots
        for root_path in (Path(root),)
    ]
    catalog = ExactPhaseGlyphAtlasCatalog.from_directories(source_roots)
    if expected_runtime_key is not None and catalog.runtime_key != expected_runtime_key:
        raise LookupError("atlas catalog does not match the requested exact raster key")
    if data.get("runtime_profile_key_v2") != list(catalog.runtime_key):
        raise ValueError("atlas catalog manifest raster key does not match its source atlases")

    actual_glyphs = "".join(sorted(catalog.glyphs))
    if data.get("glyphs") != actual_glyphs or data.get("glyph_count") != len(actual_glyphs):
        raise ValueError("atlas catalog manifest glyph inventory does not match its source atlases")
    required = data.get("required_glyphs")
    if not isinstance(required, str) or len(set(required)) != len(required):
        raise ValueError("atlas catalog required glyph list is invalid")
    missing = "".join(glyph for glyph in required if glyph not in catalog.glyphs)
    if data.get("missing_required_glyphs") != missing:
        raise ValueError("atlas catalog manifest coverage report is stale")
    if data.get("complete_for_required_glyphs") is not (not missing):
        raise ValueError("atlas catalog manifest completion flag is stale")
    if missing:
        raise LookupError(f"exact atlas catalog is incomplete; missing glyphs: {missing!r}")
    return catalog


def build_default_manifest(root: Path = DEFAULT_ROOT) -> dict:
    """Describe the existing measured Arial Strong grid with an exact key."""
    identity = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    spec = ExactGlyphAtlasSpec(
        font_identity=identity,
        anti_alias="strong",
        font_size_pt=30.0,
        dpi=72.0,
        image_file="photoshop_arial_strong.png",
        glyphs=GLYPH_GRID_TEXT,
    )
    atlas = ExactPhaseGlyphAtlas.from_png(spec, root / spec.image_file)
    recomposed = atlas.recompose_grid()
    return {
        "schema": "cooltype-exact-phase-glyph-atlas-v1",
        "atlases": [{
            "image_file": spec.image_file,
            "glyphs": spec.glyphs,
            "phase_count": spec.phase_count,
            "tile_width": spec.tile_width,
            "tile_height": spec.tile_height,
            "anti_alias": spec.anti_alias,
            "font_size_pt": spec.font_size_pt,
            "dpi": spec.dpi,
            "font_identity": {
                "path": identity.path,
                "face_index": identity.face_index,
                "postscript_name": identity.postscript_name,
                "sha256": identity.sha256,
                "units_per_em": identity.units_per_em,
            },
            "runtime_profile_key_v2": list(spec.runtime_key),
            "runtime_policy": "offline_png_only; missing_glyph_or_phase_is_error",
            "source_grid_roundtrip_exact": bool(np.array_equal(atlas._alpha, recomposed)),
        }],
    }


def main() -> None:
    manifest = build_default_manifest()
    DEFAULT_MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
