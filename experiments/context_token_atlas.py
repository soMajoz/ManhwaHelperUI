"""Fail-closed planning primitives for context-sensitive CoolType tokens.

This module deliberately contains no Photoshop/runtime renderer.  It defines
the stable token identity needed by an offline capture tool after a glyph-only
atlas shows a context residual.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.local_cooltype_api import FontFaceIdentity, phase_profile_runtime_key


@dataclass(frozen=True)
class ContextTokenKey:
    left: str
    token: str
    right: str

    def __post_init__(self) -> None:
        if not self.token:
            raise ValueError("context token must be non-empty")

    @property
    def serialized(self) -> str:
        return f"{self.left}\u241f{self.token}\u241f{self.right}"


@dataclass(frozen=True)
class ContextWindowPolicy:
    """A frozen finite context radius for one separately validated route.

    A policy is not evidence that its radius is generally sufficient.  It may
    be selected only from discovery data and must be validated again on a
    truly-fresh holdout before an integration gate can accept it.
    """

    radius: int

    def __post_init__(self) -> None:
        if self.radius < 0:
            raise ValueError("context window radius must be non-negative")

    def required(self, text: str) -> tuple[ContextTokenKey, ...]:
        return required_context_tokens(text, radius=self.radius)

    def require_coverage(self, text: str, calibrated: set[ContextTokenKey] | frozenset[ContextTokenKey]) -> None:
        missing = tuple(key for key in self.required(text) if key not in calibrated)
        if missing:
            raise LookupError("context window has no calibrated tokens for the requested text")


def required_context_tokens(text: str, *, radius: int = 1) -> tuple[ContextTokenKey, ...]:
    """Return unique ordered per-codepoint context tokens for offline capture."""
    if radius < 0:
        raise ValueError("context radius must be non-negative")
    output: list[ContextTokenKey] = []
    seen: set[ContextTokenKey] = set()
    for index, token in enumerate(text):
        key = ContextTokenKey(text[max(0, index - radius):index], token, text[index + 1:index + 1 + radius])
        if key not in seen:
            output.append(key); seen.add(key)
    return tuple(output)


@dataclass(frozen=True)
class TokenCrop:
    """A fixed raster crop measured relative to a token's anchor point.

    A context atlas stores the raster of the whole ``left + token + right``
    sample, not an inferred centre-glyph tile.  The anchor and crop therefore
    are part of its identity: changing either requires a fresh offline
    capture.
    """

    left: int
    top: int
    width: int
    height: int

    def __post_init__(self) -> None:
        if self.width < 1 or self.height < 1:
            raise ValueError("token crop dimensions must be positive")


@dataclass(frozen=True)
class ContextTokenPlacement:
    """One shaped token with its measured fixed-anchor crop on a canvas."""

    key: ContextTokenKey
    anchor_x: float
    anchor_y: float
    crop: TokenCrop

    def contains(self, x: int, y: int) -> bool:
        """Whether an integer canvas pixel lies in this token's raster crop."""
        left = self.anchor_x + self.crop.left
        top = self.anchor_y + self.crop.top
        return left <= x < left + self.crop.width and top <= y < top + self.crop.height


@dataclass(frozen=True)
class ResidualPixel:
    """One exact-alpha mismatch and every calibrated token crop covering it."""

    x: int
    y: int
    reference_alpha: int
    candidate_alpha: int
    contexts: tuple[ContextTokenKey, ...]


@dataclass(frozen=True)
class ContextResidualReport:
    """Fail-closed result of mapping alpha residuals to token context."""

    residuals: tuple[ResidualPixel, ...]

    @property
    def required_tokens(self) -> tuple[ContextTokenKey, ...]:
        """Unique, stable-order context captures needed to investigate residuals."""
        output: list[ContextTokenKey] = []
        for residual in self.residuals:
            for key in residual.contexts:
                if key not in output:
                    output.append(key)
        return tuple(output)

    @property
    def unresolved_pixels(self) -> tuple[ResidualPixel, ...]:
        """Residuals outside every calibrated crop; they must not be guessed."""
        return tuple(item for item in self.residuals if not item.contexts)

    def require_resolved(self) -> "ContextResidualReport":
        if self.unresolved_pixels:
            raise LookupError("context residual lies outside every calibrated token crop")
        return self


@dataclass(frozen=True)
class ContextTokenAtlasSpec:
    """Immutable geometry and raster identity for a context-token atlas.

    ``anchor_*`` is the point-text origin of the complete
    ``left + token + right`` sample, *not* an inferred centre-glyph origin.
    Each tile preserves this anchor and the explicit crop so a later runtime
    cannot silently recrop an artifact captured under different geometry.
    """

    font_identity: FontFaceIdentity
    anti_alias: str
    font_size_pt: float
    dpi: float
    phase_count: int
    phase_tie_policy: str
    anchor_x: float
    anchor_y: float
    tile_width: int
    tile_height: int
    crop: TokenCrop
    document_geometry_verified: bool = False
    vertical_phase_y: float = 0.0
    stroke_px: float = 0.0

    def __post_init__(self) -> None:
        if self.phase_count < 1:
            raise ValueError("context atlas phase count must be positive")
        if self.phase_tie_policy not in {"unknown", "half_up", "half_down"}:
            raise ValueError("context atlas phase tie policy is invalid")
        if self.tile_width < 1 or self.tile_height < 1:
            raise ValueError("context atlas tile dimensions must be positive")
        if not float(self.anchor_x).is_integer() or not float(self.anchor_y).is_integer():
            raise ValueError("context atlas capture anchor must be integral; fractional origin belongs to the explicit phase")
        if not 0.0 <= float(self.vertical_phase_y) < 1.0:
            raise ValueError("context atlas vertical phase must lie in [0, 1)")
        if self.stroke_px < 0:
            raise ValueError("context atlas stroke must be non-negative")
        if (
            self.crop.left < 0 or self.crop.top < 0
            or self.crop.left + self.crop.width > self.tile_width
            or self.crop.top + self.crop.height > self.tile_height
        ):
            raise ValueError("context crop must lie entirely inside its captured tile")

    @property
    def runtime_key(self) -> tuple[str, ...]:
        return phase_profile_runtime_key(
            self.font_identity, self.anti_alias, self.font_size_pt, self.dpi,
        ) + (
            "horizontal_phase_count", str(self.phase_count),
            "phase_tie_policy", self.phase_tie_policy,
            "anchor_x", f"{self.anchor_x:.6f}",
            "anchor_y", f"{self.anchor_y:.6f}",
            "vertical_phase_y", f"{self.vertical_phase_y:.6f}",
            "stroke_px", f"{self.stroke_px:.6f}",
            "tile", f"{self.tile_width}x{self.tile_height}",
            "crop", f"{self.crop.left},{self.crop.top},{self.crop.width},{self.crop.height}",
            "document_geometry_verified", "1" if self.document_geometry_verified else "0",
        )


class ContextTokenPhaseAtlas:
    """Offline PNG context-token tiles with no fallback rasterizer.

    This is deliberately a data reader rather than a text renderer.  Context
    token rasters overlap by design; selecting a compositing strategy before a
    measured parity proof would hide the original CoolType residual.
    """

    def __init__(self, spec: ContextTokenAtlasSpec, tiles: dict[ContextTokenKey, np.ndarray]):
        if not tiles:
            raise ValueError("context token atlas requires at least one token tile")
        expected = (spec.phase_count * spec.tile_height, spec.tile_width)
        if any(tile.ndim != 2 or tile.shape != expected for tile in tiles.values()):
            raise ValueError(f"context token tile shape must be {expected}")
        self.spec = spec
        self._tiles = {key: tile.copy() for key, tile in tiles.items()}

    @property
    def tokens(self) -> frozenset[ContextTokenKey]:
        return frozenset(self._tiles)

    def alpha_tile(self, key: ContextTokenKey, phase: int) -> np.ndarray:
        if key not in self._tiles:
            raise LookupError(f"context token {key.serialized!r} is not calibrated")
        if not 0 <= int(phase) < self.spec.phase_count:
            raise LookupError(f"context token phase {phase!r} is not calibrated")
        top = int(phase) * self.spec.tile_height
        return self._tiles[key][top:top + self.spec.tile_height, :].copy()

    def crop_tile(self, key: ContextTokenKey, phase: int) -> np.ndarray:
        tile = self.alpha_tile(key, phase)
        crop = self.spec.crop
        return tile[crop.top:crop.top + crop.height, crop.left:crop.left + crop.width].copy()

    def compose_crops(
        self,
        placements: tuple["ContextTokenCropPlacement", ...],
        *,
        width: int,
        height: int,
    ) -> np.ndarray:
        """Blit explicitly phased context crops without guessing overlap alpha.

        A caller must already have selected an integer anchor and a measured
        phase.  This reader intentionally has no float-to-phase conversion:
        an ``unknown`` tie policy may not be bypassed by a convenient default.
        If two calibrated patches disagree on an opaque pixel, composition
        fails instead of using ``max`` or a blend that could conceal a parity
        error.
        """
        if width < 1 or height < 1:
            raise ValueError("context crop composition canvas must be non-empty")
        if not self.spec.document_geometry_verified:
            raise LookupError("context token atlas has no verified document-geometry parity")
        output = np.zeros((height, width), dtype=np.uint8)
        written = np.zeros((height, width), dtype=bool)
        crop = self.spec.crop
        for placement in placements:
            if not isinstance(placement.anchor_x, int) or not isinstance(placement.anchor_y, int):
                raise ValueError("context crop placement anchors must be explicit integer pixels")
            tile = self.crop_tile(placement.key, placement.phase)
            left = placement.anchor_x - int(self.spec.anchor_x) + crop.left
            top = placement.anchor_y - int(self.spec.anchor_y) + crop.top
            right, bottom = left + crop.width, top + crop.height
            sx1, sy1 = max(0, -left), max(0, -top)
            sx2 = crop.width - max(0, right - width)
            sy2 = crop.height - max(0, bottom - height)
            if sx1 >= sx2 or sy1 >= sy2:
                continue
            target = output[max(0, top):min(height, bottom), max(0, left):min(width, right)]
            target_written = written[max(0, top):min(height, bottom), max(0, left):min(width, right)]
            source = tile[sy1:sy2, sx1:sx2]
            conflict = target_written & (target != source)
            if np.any(conflict):
                raise LookupError("context token crops overlap with incompatible measured alpha")
            target[:, :] = np.where(target_written, target, source)
            target_written[:, :] = True
        return output

    @classmethod
    def from_manifest(cls, spec: ContextTokenAtlasSpec, manifest_path: str | Path) -> "ContextTokenPhaseAtlas":
        """Load only checksum-verified complete local PNGs for this exact key."""
        spec.font_identity.verify_current_file()
        manifest_path = Path(manifest_path)
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if data.get("schema") != "cooltype-context-token-atlas-v1":
            raise ValueError("unsupported context token atlas manifest schema")
        if data.get("runtime_key") != list(spec.runtime_key):
            raise LookupError("context token atlas manifest does not match the requested raster contract")
        entries = data.get("tokens")
        if not isinstance(entries, list) or not entries:
            raise LookupError("context token atlas manifest has no tokens")
        tiles: dict[ContextTokenKey, np.ndarray] = {}
        for item in entries:
            if not isinstance(item, dict):
                raise ValueError("invalid context token atlas entry")
            key_data = item.get("key")
            if not isinstance(key_data, dict):
                raise ValueError("context token atlas entry has no key")
            key = ContextTokenKey(str(key_data.get("left", "")), str(key_data.get("token", "")), str(key_data.get("right", "")))
            if key in tiles:
                raise ValueError("context token atlas manifest repeats a key")
            image_path = manifest_path.parent / str(item.get("image_file", ""))
            if not image_path.is_file() or hashlib.sha256(image_path.read_bytes()).hexdigest() != item.get("sha256"):
                raise LookupError("context token PNG checksum does not match manifest")
            tiles[key] = np.asarray(Image.open(image_path).convert("RGBA"))[:, :, 3]
        return cls(spec, tiles)


@dataclass(frozen=True)
class ContextTokenCropPlacement:
    """A token crop selected by an already calibrated horizontal phase."""

    key: ContextTokenKey
    phase: int
    anchor_x: int
    anchor_y: int


def build_context_token_manifest(
    spec: ContextTokenAtlasSpec,
    token_paths: dict[ContextTokenKey, str | Path],
    output_path: str | Path,
) -> dict:
    """Persist and validate a complete checksum-bound offline token atlas."""
    if not token_paths:
        raise ValueError("context token manifest requires token PNGs")
    spec.font_identity.verify_current_file()
    resolved = {key: Path(path).resolve() for key, path in token_paths.items()}
    ContextTokenPhaseAtlas(spec, {
        key: np.asarray(Image.open(path).convert("RGBA"))[:, :, 3]
        for key, path in resolved.items()
    })
    output_path = Path(output_path)
    parent = output_path.parent.resolve()
    result = {
        "schema": "cooltype-context-token-atlas-v1",
        "runtime_key": list(spec.runtime_key),
        "runtime_policy": "offline_png_only; checksum_verified; missing_token_or_phase_is_error; no_renderer_fallback",
        "tokens": [
            {
                "key": {"left": key.left, "token": key.token, "right": key.right},
                "image_file": str(path.relative_to(parent) if path.is_relative_to(parent) else path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            for key, path in sorted(resolved.items(), key=lambda item: item[0].serialized)
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def diagnose_context_residuals(
    text: str,
    reference_alpha: np.ndarray,
    candidate_alpha: np.ndarray,
    placements: tuple[ContextTokenPlacement, ...],
    *,
    radius: int = 1,
) -> ContextResidualReport:
    """Map exact-alpha residuals to fixed-anchor context-token crops.

    This intentionally performs no shaping or rasterization.  Callers provide
    the already measured token placements from the local shaper and the two
    alpha canvases.  Every required context key must have at least one crop;
    repeated keys are valid occurrences of the same measured token at distinct
    anchors, but an unknown key may never be substituted by a nearby one.
    """
    if reference_alpha.ndim != 2 or candidate_alpha.ndim != 2:
        raise ValueError("context residual diagnostics require 2D alpha canvases")
    if reference_alpha.shape != candidate_alpha.shape:
        raise ValueError("reference and candidate alpha canvases must have the same shape")

    required = required_context_tokens(text, radius=radius)
    supplied = tuple(item.key for item in placements)
    # A measured token tile may be used at several anchors in one run.  The
    # runtime manifest still stores it once by key; diagnostics need every
    # occurrence so an identical context at a later position is not lost.
    if set(supplied) != set(required):
        raise LookupError("context placements do not exactly cover the shaped text")

    ys, xs = np.nonzero(reference_alpha != candidate_alpha)
    residuals = []
    for y, x in zip(ys.tolist(), xs.tolist()):
        contexts = tuple(item.key for item in placements if item.contains(x, y))
        residuals.append(ResidualPixel(
            x=x,
            y=y,
            reference_alpha=int(reference_alpha[y, x]),
            candidate_alpha=int(candidate_alpha[y, x]),
            contexts=contexts,
        ))
    return ContextResidualReport(tuple(residuals))
