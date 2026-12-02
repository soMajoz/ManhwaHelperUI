# -*- coding: utf-8 -*-
"""Unified, Photoshop-free experimental API for frame and collision prediction."""
from __future__ import annotations

import math
import json
import hashlib
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from fontTools.ttLib import TTFont

from core.typesetting.layout import PlacedLine
from core.typesetting.style import TypesetTextStyle
from experiments.local_alt_frame_predictor import font_index, font_inset_ratio, predict_min_height
from experiments.local_photoshop_line_breaker import IndexedAdvancedTextShaper, greedy_wrap_atoms
from experiments.offline_photoshop_collision_engine import PhaseAwareOfflineGlyphRenderer, ProfiledPhaseAwareGlyphRenderer


class IndexedPhaseRenderer(PhaseAwareOfflineGlyphRenderer):
    def __init__(self, font_path, style, dpi, face_index=0):
        super().__init__(font_path, style, dpi=dpi)
        self.face_index = face_index

    def _ensure_face(self):
        import freetype

        if self._face is None:
            self._face = freetype.Face(self.font_path, index=self.face_index)
            size = int(self.style.font_size_pt * 64)
            self._face.set_char_size(size, size, int(self.dpi), int(self.dpi))
        return self._face

    def _blit_glyph_bitmap(self, bitmap, x0, y0, buffer, buf_w, buf_h, color_rgba):
        if buffer.ndim != 2:
            return super()._blit_glyph_bitmap(bitmap, x0, y0, buffer, buf_w, buf_h, color_rgba)
        x1, y1 = max(0, x0), max(0, y0)
        x2, y2 = min(buf_w, x0 + bitmap.width), min(buf_h, y0 + bitmap.rows)
        if x1 >= x2 or y1 >= y2:
            return
        source = np.asarray(bitmap.buffer, dtype=np.uint8).reshape(bitmap.rows, abs(bitmap.pitch))
        source = source[y1 - y0 : y2 - y0, x1 - x0 : x2 - x0]
        target = buffer[y1:y2, x1:x2]
        cv2.add(target, source, dst=target)


class IndexedProfiledRenderer(ProfiledPhaseAwareGlyphRenderer):
    def __init__(self, font_path, style, dpi, phase_filters, face_index=0):
        super().__init__(font_path, style, dpi, phase_filters)
        self.face_index = face_index

    def _ensure_face(self):
        import freetype
        if self._face is None:
            self._face = freetype.Face(self.font_path, index=self.face_index)
            size = int(self.style.font_size_pt * 64)
            self._face.set_char_size(size, size, int(self.dpi), int(self.dpi))
        return self._face


class IndexedGlyphProfiledRenderer(IndexedProfiledRenderer):
    """Use an optional 64-phase correction table for each trained glyph ID."""

    def __init__(self, font_path, style, dpi, phase_filters, glyph_phase_filters, glyph_shear_angles=None, face_index=0):
        super().__init__(font_path, style, dpi, phase_filters, face_index)
        self.glyph_phase_filters = {int(glyph_id): list(filters) for glyph_id, filters in glyph_phase_filters.items()}
        self.glyph_shear_angles = {int(glyph_id): float(angle) for glyph_id, angle in (glyph_shear_angles or {}).items()}
        if any(len(filters) != 64 for filters in self.glyph_phase_filters.values()):
            raise ValueError("every glyph phase profile must contain 64 filters")

    def render_line_to_buffer(self, line, buffer, buffer_width, buffer_height, origin_x, origin_y, color_rgba=(0, 0, 0, 255)):
        # This is intentionally a small specialization of the parent loop:
        # geometry remains common, only the measured alpha correction changes.
        import freetype
        face = self._ensure_face()
        matrix = self._transform_matrix()
        pen_x = float(origin_x + line.start_x)
        pen_y = float(origin_y + line.baseline_y)
        for atom in line.atoms:
            for glyph in atom.glyphs:
                angle = self.glyph_shear_angles.get(int(glyph.glyph_id))
                if angle is None:
                    glyph_matrix = matrix
                else:
                    h = self.style.horizontal_scale / 100.0
                    v = self.style.vertical_scale / 100.0
                    glyph_matrix = freetype.Matrix(int(h * 65536), int(math.tan(math.radians(angle)) * v * 65536), 0, int(v * 65536))
                glyph_x = pen_x + float(glyph.x_offset)
                glyph_y = pen_y + float(glyph.y_offset) + float(self.style.baseline_shift_px)
                base_x, base_y = math.floor(glyph_x), math.floor(glyph_y)
                fraction = glyph_x - base_x
                phase_index = int(round(fraction * 64.0)) % 64
                face.set_transform(glyph_matrix, freetype.Vector(int(round(fraction * 64.0)), int(round(-(glyph_y - base_y) * 64.0))))
                self._load_glyph_with_style(face, glyph.glyph_id)
                slot = face.glyph
                if slot.bitmap.width and slot.bitmap.rows:
                    glyph_mask = self._bitmap_array(slot.bitmap)
                    filters = self.glyph_phase_filters.get(int(glyph.glyph_id), self.phase_filters)
                    filtered, pad = self._filter_glyph(glyph_mask, filters[phase_index])
                    self._blit_array(filtered, int(base_x + slot.bitmap_left - pad), int(base_y - slot.bitmap_top - pad), buffer)
                pen_x += float(glyph.x_advance) + ((float(self.style.font_size_pt) * float(self.dpi) / 72.0 * 0.025) if self.style.faux_bold else 0.0)


@dataclass(frozen=True)
class EffectSpec:
    stroke_px: float = 0.0
    shadow_distance_px: float = 0.0
    shadow_angle_deg: float = 120.0
    shadow_size_px: float = 0.0
    shadow_spread: float = 0.0
    shadow_opacity: float = 0.0
    glow_size_px: float = 0.0
    glow_spread: float = 0.0
    glow_opacity: float = 0.0


@dataclass(frozen=True)
class FontFaceIdentity:
    """Immutable identity for the exact font face Photoshop measured.

    Family or PostScript names are not enough for 1:1 CoolType parity: TTC
    collections and style siblings can share family names while rasterizing very
    differently.  This identity is intentionally file/face/checksum based.
    """

    path: str
    face_index: int
    postscript_name: str
    sha256: str
    units_per_em: int
    font_revision: float | None = None

    @classmethod
    def from_file(cls, path: str | Path, face_index: int = 0) -> "FontFaceIdentity":
        resolved = Path(path).expanduser().resolve()
        digest = hashlib.sha256(resolved.read_bytes()).hexdigest()
        font = TTFont(resolved, fontNumber=face_index, lazy=True)
        try:
            postscript_name = ""
            for record in font["name"].names:
                if record.nameID == 6:
                    postscript_name = record.toUnicode()
                    break
            head = font["head"]
            return cls(
                path=str(resolved),
                face_index=int(face_index),
                postscript_name=postscript_name,
                sha256=digest,
                units_per_em=int(head.unitsPerEm),
                font_revision=float(getattr(head, "fontRevision", 0.0)),
            )
        finally:
            font.close()

    @property
    def cache_key(self) -> tuple[str, int, str]:
        return self.path, self.face_index, self.sha256

    def verify_current_file(self) -> None:
        _verify_font_identity_cached(self.path, self.face_index, self.sha256, self.postscript_name)


def phase_profile_runtime_key(
    identity: FontFaceIdentity,
    anti_alias: str,
    font_size_pt: float,
    dpi: float,
    horizontal_scale: float = 100.0,
    vertical_scale: float = 100.0,
    faux_bold: bool = False,
    faux_italic: bool = False,
    baseline_shift: float = 0.0,
) -> tuple[str, ...]:
    """Return the full local-raster identity for a measured phase profile.

    A 64-phase CoolType profile is invalid if any of these values change.  In
    particular, an exact face+AA key without size/DPI silently applied a 30pt
    coverage curve to other sizes.  Stable decimal strings keep JSON manifest
    keys deterministic across Python versions.
    """
    return (
        identity.sha256,
        str(identity.face_index),
        str(anti_alias),
        f"{float(font_size_pt):.6f}",
        f"{float(dpi):.6f}",
        f"{float(horizontal_scale):.6f}",
        f"{float(vertical_scale):.6f}",
        "1" if faux_bold else "0",
        "1" if faux_italic else "0",
        f"{float(baseline_shift):.6f}",
    )


@lru_cache(maxsize=256)
def _verify_font_identity_cached(path: str, face_index: int, sha256: str, postscript_name: str) -> None:
    current = FontFaceIdentity.from_file(path, face_index)
    if current.sha256 != sha256 or current.postscript_name != postscript_name:
        raise RuntimeError(f"Font face identity mismatch for {path}")


@dataclass(frozen=True)
class FontIdentityManifest:
    """Exact-face registry for calibrated CoolType data."""

    identities: dict[str, FontFaceIdentity]

    @classmethod
    def from_file(cls, path: str | Path, verify_files: bool = True) -> "FontIdentityManifest":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("schema") != "cooltype-font-identity-manifest-v1":
            raise ValueError("unsupported font identity manifest schema")
        identities: dict[str, FontFaceIdentity] = {}
        for item in data.get("fonts", []):
            identity = FontFaceIdentity(
                path=str(Path(item["path"]).expanduser().resolve()),
                face_index=int(item["face_index"]),
                postscript_name=str(item["postscript_name"]),
                sha256=str(item["sha256"]),
                units_per_em=int(item["units_per_em"]),
                font_revision=item.get("font_revision"),
            )
            if verify_files:
                identity.verify_current_file()
            keys = {str(item.get("label") or identity.postscript_name), identity.postscript_name}
            for key in keys:
                if key in identities and identities[key].cache_key != identity.cache_key:
                    raise ValueError(f"duplicate manifest key with different identity: {key}")
                identities[key] = identity
        if not identities:
            raise ValueError("font identity manifest contains no fonts")
        return cls(identities)

    def get(self, name: str) -> FontFaceIdentity:
        try:
            return self.identities[name]
        except KeyError as exc:
            raise LookupError(f"Font identity not found in manifest: {name}") from exc


@lru_cache(maxsize=8)
def load_font_identity_manifest(path: str = "tmp/cooltype_glyph_grid/font_identity_manifest.json", verify_files: bool = True) -> FontIdentityManifest:
    return FontIdentityManifest.from_file(path, verify_files=verify_files)


@dataclass(frozen=True)
class LocalTextSpec:
    text: str
    postscript_name: str
    font_size_pt: float
    width_px: float
    leading: float
    tracking: float = 0.0
    horizontal_scale: float = 100.0
    vertical_scale: float = 100.0
    faux_bold: bool = False
    faux_italic: bool = False
    baseline_shift: float = 0.0
    justification: str = "center"
    dpi: float = 72.0
    effects: EffectSpec = field(default_factory=EffectSpec)
    fallback_fonts: tuple[str, ...] = ()
    fallback_identities: tuple[FontFaceIdentity | None, ...] = ()
    anti_alias: str = "smooth"
    font_identity: FontFaceIdentity | None = None


@dataclass(frozen=True)
class TextRunSpec:
    text: str
    postscript_name: str
    font_size_pt: float
    tracking: float = 0.0
    horizontal_scale: float = 100.0
    vertical_scale: float = 100.0
    faux_bold: bool = False
    faux_italic: bool = False
    baseline_shift: float = 0.0
    anti_alias: str = "smooth"
    font_identity: FontFaceIdentity | None = None


@dataclass(frozen=True)
class MixedTextSpec:
    runs: tuple[TextRunSpec, ...]
    width_px: float
    leading: float
    justification: str = "center"
    dpi: float = 72.0
    effects: EffectSpec = field(default_factory=EffectSpec)


@dataclass(frozen=True)
class LocalCoolTypeResult:
    line_count: int
    frame_height: float
    visual_mask: np.ndarray
    logical_text_mask: np.ndarray
    effects_mask: np.ndarray
    collision_mask: np.ndarray
    visual_bounds: tuple[int, int, int, int] | None
    logical_bounds: tuple[int, int, int, int] | None


def _bounds(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask > 0)
    if not len(xs):
        return None
    return int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)


@lru_cache(maxsize=128)
def _font_codepoints(postscript_name: str) -> frozenset[int]:
    path, face_index = font_index()[postscript_name]
    font = TTFont(path, fontNumber=face_index, lazy=True)
    points = frozenset(font.getBestCmap())
    font.close()
    return points


@lru_cache(maxsize=128)
def _identity_codepoints(path: str, face_index: int, sha256: str) -> frozenset[int]:
    identity = FontFaceIdentity.from_file(path, face_index)
    if identity.sha256 != sha256:
        raise RuntimeError(f"Font face identity mismatch for {path}")
    font = TTFont(path, fontNumber=face_index, lazy=True)
    try:
        return frozenset(font.getBestCmap())
    finally:
        font.close()


def _codepoints_for(postscript_name: str, identity: FontFaceIdentity | None) -> frozenset[int]:
    if identity is None:
        return _font_codepoints(postscript_name)
    return _identity_codepoints(identity.path, identity.face_index, identity.sha256)


def _resolve_font_face(postscript_name: str, identity: FontFaceIdentity | None = None) -> tuple[Path, int, str]:
    if identity is None:
        path, face_index = font_index()[postscript_name]
        return Path(path), int(face_index), postscript_name
    identity.verify_current_file()
    if postscript_name and identity.postscript_name and postscript_name != identity.postscript_name:
        raise ValueError(
            f"Spec PostScript name {postscript_name!r} does not match identity {identity.postscript_name!r}"
        )
    return Path(identity.path), identity.face_index, identity.postscript_name or postscript_name


@lru_cache(maxsize=256)
def _identity_reference_cap_height_cached(path: str, face_index: int, sha256: str) -> float:
    _identity_codepoints(path, face_index, sha256)
    font = TTFont(path, fontNumber=face_index, lazy=True)
    try:
        units = float(font["head"].unitsPerEm)
        cmap = font.getBestCmap()
        if "glyf" not in font:
            os2 = font["OS/2"]
            return float(getattr(os2, "sCapHeight", 0) or getattr(os2, "sxHeight", 0) or units * 0.7) / units
        glyphs = font["glyf"]
        heights = []
        for char in "РЎРўР РћРљРђ":
            glyph_name = cmap.get(ord(char))
            if glyph_name is None:
                continue
            glyph = glyphs[glyph_name]
            glyph.recalcBounds(glyphs)
            heights.append(glyph.yMax - glyph.yMin)
        if not heights and ord("H") in cmap:
            glyph = glyphs[cmap[ord("H")]]
            glyph.recalcBounds(glyphs)
            heights = [glyph.yMax - glyph.yMin]
        return float(np.median(heights)) / units if heights else 0.7
    finally:
        font.close()



def _identity_reference_cap_height(identity: FontFaceIdentity) -> float:
    return _identity_reference_cap_height_cached(identity.path, identity.face_index, identity.sha256)


@lru_cache(maxsize=256)
def _identity_inset_ratio_cached(path: str, face_index: int, sha256: str, coefficients: tuple[float, ...]) -> float:
    font = TTFont(path, fontNumber=face_index, lazy=True)
    try:
        units = float(font["head"].unitsPerEm)
        hhea, os2 = font["hhea"], font["OS/2"]
        cap_height = _identity_reference_cap_height_cached(path, face_index, sha256)
        if getattr(os2, "sCapHeight", 0) <= 0:
            return cap_height
        features = [
            -hhea.descent / units,
            os2.sTypoAscender / units,
            os2.sTypoLineGap / units,
            cap_height,
            1.0,
        ]
        return float(np.dot(features, coefficients))
    finally:
        font.close()


def _identity_inset_ratio(identity: FontFaceIdentity, coefficients: list[float]) -> float:
    return _identity_inset_ratio_cached(identity.path, identity.face_index, identity.sha256, tuple(float(value) for value in coefficients))


def split_fallback_runs(spec: LocalTextSpec) -> tuple[TextRunSpec, ...]:
    if spec.fallback_identities and len(spec.fallback_identities) != len(spec.fallback_fonts):
        raise ValueError("fallback_identities must match fallback_fonts length")
    fallback_identities = spec.fallback_identities or (None,) * len(spec.fallback_fonts)
    fonts = ((spec.postscript_name, spec.font_identity), *zip(spec.fallback_fonts, fallback_identities))
    grouped: list[tuple[str, FontFaceIdentity | None, str]] = []
    for char in spec.text:
        selected = next(
            ((font, identity) for font, identity in fonts if ord(char) in _codepoints_for(font, identity)),
            (spec.postscript_name, spec.font_identity),
        )
        if grouped and grouped[-1][0] == selected[0] and grouped[-1][1] == selected[1]:
            grouped[-1] = (selected[0], selected[1], grouped[-1][2] + char)
        else:
            grouped.append((selected[0], selected[1], char))
    return tuple(
        TextRunSpec(
            text=text, postscript_name=font, font_size_pt=spec.font_size_pt,
            tracking=spec.tracking, horizontal_scale=spec.horizontal_scale,
            vertical_scale=spec.vertical_scale, faux_bold=spec.faux_bold,
            faux_italic=spec.faux_italic, baseline_shift=spec.baseline_shift,
            anti_alias=spec.anti_alias, font_identity=identity,
        )
        for font, identity, text in grouped
    )


def _kernel(radius: float) -> np.ndarray:
    r = max(1, int(math.ceil(radius)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _spread_blur(mask: np.ndarray, size: float, spread: float) -> np.ndarray:
    result = mask
    if spread > 0 and size > 0:
        result = cv2.dilate(result, _kernel(size * min(1.0, spread)))
    sigma = max(0.0, size * (1.0 - min(1.0, spread)) / 2.0)
    return cv2.GaussianBlur(result, (0, 0), sigma) if sigma > 0 else result.copy()


def _photoshop_effect_blur_size(size: float, *, effect: str, opacity: float = 1.0) -> float:
    """Map Photoshop's effect Size to the locally observed blur radius.

    Photoshop's thresholding is discrete rather than a single linear scale.
    The entries below are measured against all 12 trained profiles: shadow 2
    uses 0.40x, shadow 3 uses 0.50x; glow 1 uses 0.71x; glow 5 at 25% and
    50% opacity uses 0.71x and 0.78x respectively; sizes 8–10 use 0.74x;
    the remaining
    verified sizes use 0.70x. Other sizes require their own calibration.
    """
    value = float(size)
    if effect == "glow" and value == 5.0:
        if math.isclose(float(opacity), 0.25, abs_tol=1e-9):
            return value * 0.71
        if math.isclose(float(opacity), 0.50, abs_tol=1e-9):
            return value * 0.78
    if value >= 8.0:
        return value * 0.74
    if effect == "shadow" and value == 2.0:
        return value * 0.40
    if effect == "shadow" and value == 3.0:
        return value * 0.50
    if effect == "glow" and value <= 1.0:
        return value * 0.71
    return value * 0.70


def _effects(base: np.ndarray, spec: EffectSpec) -> np.ndarray:
    output = np.zeros_like(base)
    if spec.stroke_px > 0:
        output = np.maximum(output, cv2.dilate(base, _kernel(spec.stroke_px)))
    if spec.glow_opacity > 0 and spec.glow_size_px > 0:
        glow = _spread_blur(base, _photoshop_effect_blur_size(spec.glow_size_px, effect="glow", opacity=spec.glow_opacity), spec.glow_spread)
        output = np.maximum(output, np.rint(glow * min(1.0, spec.glow_opacity)).astype(np.uint8))
    if spec.shadow_opacity > 0:
        shadow = _spread_blur(base, _photoshop_effect_blur_size(spec.shadow_size_px, effect="shadow"), spec.shadow_spread)
        # Photoshop clips ``localLightingAngle`` to [-180, 180] rather than
        # treating it as a cyclic value.  A drop shadow travels opposite the
        # lighting vector (the previous implementation used the light-vector
        # direction itself).
        angle_deg = max(-180.0, min(180.0, float(spec.shadow_angle_deg)))
        angle = math.radians(angle_deg)
        dx = -spec.shadow_distance_px * math.cos(angle)
        dy = spec.shadow_distance_px * math.sin(angle)
        matrix = np.float32([[1, 0, dx], [0, 1, dy]])
        shadow = cv2.warpAffine(shadow, matrix, (base.shape[1], base.shape[0]), borderValue=0)
        output = np.maximum(output, np.rint(shadow * min(1.0, spec.shadow_opacity)).astype(np.uint8))
    return output


class LocalCoolTypeEngine:
    def __init__(
        self,
        coefficients: list[float],
        calibrated_ratios: dict[str, float] | None = None,
        phase_profiles: dict[tuple[str, str], list[dict]] | None = None,
        font_manifest: FontIdentityManifest | None = None,
        strict_phase_profiles: bool = False,
        glyph_phase_profiles: dict[tuple[str, ...], dict[int, list[dict]]] | None = None,
        glyph_shear_angles: dict[tuple[str, ...], dict[int, float]] | None = None,
    ):
        self.coefficients = list(coefficients)
        self.calibrated_ratios = dict(calibrated_ratios or {})
        self.phase_profiles = dict(phase_profiles or {})
        self.glyph_phase_profiles = dict(glyph_phase_profiles or {})
        self.glyph_shear_angles = dict(glyph_shear_angles or {})
        self.font_manifest = font_manifest
        self.strict_phase_profiles = bool(strict_phase_profiles)

    @classmethod
    def from_reports(cls, root="tmp/alt_frame_probe", *, strict_phase_profiles: bool = False):
        from pathlib import Path
        root = Path(root)
        model = json.loads((root / "predictor.json").read_text(encoding="utf-8"))
        ratios = {}
        transform = root / "transforms.json"
        if transform.exists():
            rows = json.loads(transform.read_text(encoding="utf-8"))
            grouped = {}
            for row in rows:
                if row.get("fauxBold") or row.get("fauxItalic") or row.get("verticalScale") != 100.0 or row.get("horizontalScale", 100.0) != 100.0 or not row["id"].endswith("normal"):
                    continue
                grouped.setdefault(row["font"], []).append((row["fontSize"], row["minH"]))
            for font, points in grouped.items():
                if len(points) >= 2:
                    numerator = sum(size * height for size, height in points)
                    denominator = sum(size * size for size, _ in points)
                    ratios[font] = numerator / denominator
        profiles = {}
        glyph_root = root.parent / "cooltype_glyph_grid"
        manifest_path = glyph_root / "font_identity_manifest.json"
        manifest = FontIdentityManifest.from_file(manifest_path) if manifest_path.exists() else None
        sidecar_path = glyph_root / "phase_profile_identity_manifest.json"
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8")) if sidecar_path.exists() else None
        if sidecar and sidecar.get("schema") in {
            "cooltype-phase-profile-identity-manifest-v1",
            "cooltype-phase-profile-identity-manifest-v2",
        }:
            for item in sidecar.get("profiles", []):
                path = glyph_root / item["profile_file"]
                if not path.exists():
                    continue
                data = json.loads(path.read_text(encoding="utf-8"))
                aa = item["photoshop_profile"]
                profiles[(data["font_name"], aa)] = data["phases"]
                key = item.get("runtime_profile_key")
                if isinstance(key, list) and len(key) == 3:
                    profiles[(str(key[0]), str(key[1]), str(key[2]))] = data["phases"]
                exact_key = item.get("runtime_profile_key_v2")
                if isinstance(exact_key, list) and len(exact_key) == 10:
                    profiles[tuple(str(value) for value in exact_key)] = data["phases"]
        else:
            for aa in ("smooth", "sharp", "crisp", "strong"):
                path = glyph_root / f"arial_{aa}_shape_profile.json"
                if path.exists():
                    data = json.loads(path.read_text(encoding="utf-8"))
                    profiles[(data["font_name"], aa)] = data["phases"]
                    if manifest is not None:
                        identity = manifest.get(data["font_name"])
                        profiles[(identity.sha256, str(identity.face_index), aa)] = data["phases"]
        return cls(model["coefficients"], ratios, profiles, manifest, strict_phase_profiles)

    def _inset_ratio(self, postscript_name: str) -> float:
        return self.calibrated_ratios.get(postscript_name, font_inset_ratio(postscript_name, self.coefficients))

    def _identity_for(self, postscript_name: str, identity: FontFaceIdentity | None) -> FontFaceIdentity | None:
        if identity is not None or self.font_manifest is None:
            return identity
        return self.font_manifest.get(postscript_name)

    def _phase_filters(
        self,
        postscript_name: str,
        anti_alias: str,
        identity: FontFaceIdentity | None,
        *,
        font_size_pt: float | None = None,
        dpi: float | None = None,
        horizontal_scale: float = 100.0,
        vertical_scale: float = 100.0,
        faux_bold: bool = False,
        faux_italic: bool = False,
        baseline_shift: float = 0.0,
    ) -> list[dict] | None:
        if identity is not None and font_size_pt is not None and dpi is not None:
            exact_key = phase_profile_runtime_key(
                identity, anti_alias, font_size_pt, dpi, horizontal_scale,
                vertical_scale, faux_bold, faux_italic, baseline_shift,
            )
            exact_v2 = self.phase_profiles.get(exact_key)
            if exact_v2 is not None:
                return exact_v2
            if self.strict_phase_profiles:
                raise LookupError(f"No exact CoolType phase profile for key {exact_key}")
        elif self.strict_phase_profiles:
            raise LookupError("Exact CoolType phase profile requires an identity, size, and DPI")
        if identity is not None:
            exact = self.phase_profiles.get((identity.sha256, str(identity.face_index), anti_alias))
            if exact is not None:
                return exact
        return self.phase_profiles.get((postscript_name, anti_alias))

    def _glyph_phase_filters(self, exact_key: tuple[str, ...]) -> dict[int, list[dict]] | None:
        return self.glyph_phase_profiles.get(exact_key)

    def evaluate(self, spec: LocalTextSpec) -> LocalCoolTypeResult:
        if spec.fallback_fonts:
            fallback_identities = spec.fallback_identities
            if self.font_manifest and not fallback_identities:
                fallback_identities = tuple(self.font_manifest.get(font) for font in spec.fallback_fonts)
            return self.evaluate_mixed(MixedTextSpec(
                runs=split_fallback_runs(LocalTextSpec(
                    text=spec.text,
                    postscript_name=spec.postscript_name,
                    font_size_pt=spec.font_size_pt,
                    width_px=spec.width_px,
                    leading=spec.leading,
                    tracking=spec.tracking,
                    horizontal_scale=spec.horizontal_scale,
                    vertical_scale=spec.vertical_scale,
                    faux_bold=spec.faux_bold,
                    faux_italic=spec.faux_italic,
                    baseline_shift=spec.baseline_shift,
                    justification=spec.justification,
                    dpi=spec.dpi,
                    effects=spec.effects,
                    fallback_fonts=spec.fallback_fonts,
                    fallback_identities=fallback_identities,
                    anti_alias=spec.anti_alias,
                    font_identity=self._identity_for(spec.postscript_name, spec.font_identity),
                )), width_px=spec.width_px,
                leading=spec.leading, justification=spec.justification,
                dpi=spec.dpi, effects=spec.effects,
            ))
        font_identity = self._identity_for(spec.postscript_name, spec.font_identity)
        path, face_index, resolved_postscript = _resolve_font_face(spec.postscript_name, font_identity)
        style = TypesetTextStyle(
            font_path=str(path), font_size_pt=spec.font_size_pt,
            leading_px=spec.leading * spec.dpi / 72.0,
            tracking=spec.tracking, horizontal_scale=spec.horizontal_scale,
            vertical_scale=spec.vertical_scale, faux_bold=spec.faux_bold,
            faux_italic=spec.faux_italic, baseline_shift_px=spec.baseline_shift,
            justification=spec.justification, hyphenation_enabled=False,
        )
        shaper = IndexedAdvancedTextShaper(str(path), style, dpi=spec.dpi, face_index=face_index)
        wrapped: list[list] = []
        for paragraph in spec.text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
            # Photoshop does not include terminal ASCII whitespace in a
            # paragraph's centered line metric.  Keeping it here shifts that
            # line by half a space, which is visible as a 4–5 px collision
            # miss after a natural wrap.  Preserve explicit empty paragraphs,
            # but discard only the terminal horizontal whitespace of each one.
            paragraph = paragraph.rstrip(" \t")
            if not paragraph:
                wrapped.append([])
                continue
            atoms, _, _, _ = shaper.shape_to_atoms(paragraph)
            wrapped.extend(greedy_wrap_atoms(atoms, spec.width_px))
        line_count = max(1, len(wrapped))
        inset_ratio = _identity_inset_ratio(font_identity, self.coefficients) if font_identity else self._inset_ratio(resolved_postscript)
        inset_text = spec.font_size_pt * inset_ratio
        if spec.faux_bold:
            inset_text += spec.font_size_pt * 5.0 / 384.0
        frame_height = math.ceil((inset_text + spec.leading * (line_count - 1)) * 64.0) / 64.0

        effect_pad = int(math.ceil(max(
            spec.effects.stroke_px,
            spec.effects.glow_size_px * 2,
            spec.effects.shadow_size_px * 2 + spec.effects.shadow_distance_px,
            4.0,
        ))) + 4
        scale = spec.dpi / 72.0
        inset_px = spec.font_size_pt * scale * inset_ratio
        leading_px = spec.leading * scale
        width = max(1, int(math.ceil(spec.width_px + effect_pad * 2)))
        height = max(1, int(math.ceil(inset_px + leading_px * (line_count - 1) + spec.font_size_pt * scale + effect_pad * 2)))
        base = np.zeros((height, width), dtype=np.uint8)
        placed = []
        for index, atoms in enumerate(wrapped):
            line_width = sum(atom.advance_px for atom in atoms)
            if spec.justification == "left":
                start_x = 0.0
            elif spec.justification == "right":
                start_x = spec.width_px - line_width
            else:
                start_x = (spec.width_px - line_width) / 2.0
            placed.append(PlacedLine(inset_px + index * leading_px, start_x, atoms, line_width))
        filters = self._phase_filters(
            resolved_postscript, spec.anti_alias, font_identity,
            font_size_pt=spec.font_size_pt, dpi=spec.dpi,
            horizontal_scale=spec.horizontal_scale, vertical_scale=spec.vertical_scale,
            faux_bold=spec.faux_bold, faux_italic=spec.faux_italic,
            baseline_shift=spec.baseline_shift,
        )
        exact_key = phase_profile_runtime_key(
            font_identity, spec.anti_alias, spec.font_size_pt, spec.dpi, spec.horizontal_scale,
            spec.vertical_scale, spec.faux_bold, spec.faux_italic, spec.baseline_shift,
        ) if font_identity is not None else None
        glyph_filters = self._glyph_phase_filters(exact_key) if exact_key is not None else None
        renderer = (
            IndexedGlyphProfiledRenderer(str(path), style, spec.dpi, filters, glyph_filters, self.glyph_shear_angles.get(exact_key), face_index)
            if filters and glyph_filters else
            IndexedProfiledRenderer(str(path), style, spec.dpi, filters, face_index)
            if filters else IndexedPhaseRenderer(str(path), style, dpi=spec.dpi, face_index=face_index)
        )
        try:
            for line in placed:
                renderer.render_line_to_buffer(line, base, width, height, effect_pad, effect_pad)
        finally:
            renderer.close()

        logical = base.copy()
        keep = np.zeros_like(base)
        for index in range(line_count):
            baseline = effect_pad + inset_px + index * leading_px
            top = max(0, int(math.floor(baseline - inset_px)))
            bottom = min(height, int(math.ceil(baseline + 1.0)))
            keep[top:bottom, :] = 255
        logical = cv2.bitwise_and(logical, keep)
        effects = _effects(base, spec.effects)
        visual = np.maximum(base, effects)
        collision = np.maximum(logical, effects)
        return LocalCoolTypeResult(
            line_count, frame_height, visual, logical, effects, collision,
            _bounds(visual), _bounds(collision),
        )

    def evaluate_mixed(self, spec: MixedTextSpec) -> LocalCoolTypeResult:
        if not spec.runs:
            raise ValueError("mixed text requires at least one run")
        scale = spec.dpi / 72.0
        run_data = []
        all_atoms = []
        maximum_inset = 0.0
        for run_index, run in enumerate(spec.runs):
            font_identity = self._identity_for(run.postscript_name, run.font_identity)
            path, face_index, resolved_postscript = _resolve_font_face(run.postscript_name, font_identity)
            inset_ratio = _identity_inset_ratio(font_identity, self.coefficients) if font_identity else self._inset_ratio(resolved_postscript)
            style = TypesetTextStyle(
                font_path=str(path), font_size_pt=run.font_size_pt,
                leading_px=spec.leading * scale, tracking=run.tracking,
                horizontal_scale=run.horizontal_scale, vertical_scale=run.vertical_scale,
                faux_bold=run.faux_bold, faux_italic=run.faux_italic,
                baseline_shift_px=run.baseline_shift, justification=spec.justification,
                hyphenation_enabled=False,
            )
            shaper = IndexedAdvancedTextShaper(str(path), style, dpi=spec.dpi, face_index=face_index)
            atoms, _, _, _ = shaper.shape_to_atoms(run.text)
            for atom in atoms:
                atom._cooltype_run_index = run_index
            all_atoms.extend(atoms)
            inset = run.font_size_pt * scale * inset_ratio
            if run.faux_bold:
                inset += run.font_size_pt * scale * 5.0 / 384.0
            maximum_inset = max(maximum_inset, inset)
            run_data.append((run, path, face_index, style, resolved_postscript))
        wrapped = greedy_wrap_atoms(all_atoms, spec.width_px)
        line_count = max(1, len(wrapped))
        frame_height = math.ceil((maximum_inset / scale + spec.leading * (line_count - 1)) * 64.0) / 64.0
        effect_pad = int(math.ceil(max(spec.effects.stroke_px, spec.effects.glow_size_px * 2, spec.effects.shadow_size_px * 2 + spec.effects.shadow_distance_px, 4.0))) + 4
        leading_px = spec.leading * scale
        width = max(1, int(math.ceil(spec.width_px + effect_pad * 2)))
        max_size = max(run.font_size_pt for run in spec.runs) * scale
        height = max(1, int(math.ceil(maximum_inset + leading_px * (line_count - 1) + max_size + effect_pad * 2)))
        base = np.zeros((height, width), dtype=np.uint8)
        renderers = []
        for run, path, face_index, style, resolved_postscript in run_data:
            filters = self._phase_filters(
                resolved_postscript, run.anti_alias, font_identity,
                font_size_pt=run.font_size_pt, dpi=spec.dpi,
                horizontal_scale=run.horizontal_scale, vertical_scale=run.vertical_scale,
                faux_bold=run.faux_bold, faux_italic=run.faux_italic,
                baseline_shift=run.baseline_shift,
            )
            renderers.append(IndexedProfiledRenderer(str(path), style, spec.dpi, filters, face_index) if filters else IndexedPhaseRenderer(str(path), style, spec.dpi, face_index))
        try:
            for line_index, atoms in enumerate(wrapped):
                line_width = sum(atom.advance_px for atom in atoms)
                if spec.justification == "left": start_x = 0.0
                elif spec.justification == "right": start_x = spec.width_px - line_width
                else: start_x = (spec.width_px - line_width) / 2.0
                cursor, group_start = 0.0, 0
                while group_start < len(atoms):
                    run_index = atoms[group_start]._cooltype_run_index
                    group_end = group_start + 1
                    while group_end < len(atoms) and atoms[group_end]._cooltype_run_index == run_index:
                        group_end += 1
                    group = atoms[group_start:group_end]
                    group_width = sum(atom.advance_px for atom in group)
                    line = PlacedLine(maximum_inset + line_index * leading_px, start_x + cursor, group, group_width)
                    renderers[run_index].render_line_to_buffer(line, base, width, height, effect_pad, effect_pad)
                    cursor += group_width
                    group_start = group_end
        finally:
            for renderer in renderers:
                renderer.close()
        keep = np.zeros_like(base)
        for index in range(line_count):
            baseline = effect_pad + maximum_inset + index * leading_px
            keep[max(0, int(math.floor(baseline - maximum_inset))):min(height, int(math.ceil(baseline + 1))), :] = 255
        logical = cv2.bitwise_and(base, keep)
        effects = _effects(base, spec.effects)
        visual, collision = np.maximum(base, effects), np.maximum(logical, effects)
        return LocalCoolTypeResult(line_count, frame_height, visual, logical, effects, collision, _bounds(visual), _bounds(collision))
