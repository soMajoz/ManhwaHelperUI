# -*- coding: utf-8 -*-
"""Offline text/polygon collision engine calibrated against Photoshop.

This module never imports, starts, or calls Photoshop. Photoshop measurements
are accepted only as ordinary JSON records by ``fit_calibration``.
"""

from __future__ import annotations

import json
import math
import ctypes
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median
from typing import Any, Iterable, Sequence

import cv2
import numpy as np
import freetype

from core.typesetting.renderer import GlyphRenderer
from core.typesetting.style import TypesetTextStyle
from experiments.cooltype_optical_compensation import adjust_high_resolution_bitmap_directional


@dataclass(frozen=True)
class PhotoshopCalibration:
    """Empirical correction from FreeType raster space to Photoshop space."""

    offset_x_px: float = 0.0
    offset_y_px: float = 0.0
    scale_x: float = 1.0
    scale_y: float = 1.0
    dilation_px: float = 0.0
    alpha_threshold: int = 1
    sample_count: int = 0

    @classmethod
    def load(cls, path: str | Path) -> "PhotoshopCalibration":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")


@dataclass(frozen=True)
class OfflineCollisionResult:
    collides: bool
    outside_pixels: int
    ink_pixels: int
    outside_ratio: float
    ink_bounds: tuple[int, int, int, int] | None


def fit_calibration(records: Iterable[dict[str, Any]]) -> PhotoshopCalibration:
    """Fit robust bounds corrections from previously captured PS measurements.

    Record format: ``{"local_bounds":[l,t,r,b], "photoshop_bounds":[l,t,r,b]}``.
    The collector is intentionally separate; this function only reads numbers.
    """
    offsets_x: list[float] = []
    offsets_y: list[float] = []
    scales_x: list[float] = []
    scales_y: list[float] = []
    count = 0
    for record in records:
        local = tuple(float(v) for v in record["local_bounds"])
        ps = tuple(float(v) for v in record["photoshop_bounds"])
        if len(local) != 4 or len(ps) != 4:
            continue
        local_w, local_h = local[2] - local[0], local[3] - local[1]
        ps_w, ps_h = ps[2] - ps[0], ps[3] - ps[1]
        if local_w <= 0 or local_h <= 0 or ps_w <= 0 or ps_h <= 0:
            continue
        scale_x, scale_y = ps_w / local_w, ps_h / local_h
        scales_x.append(scale_x)
        scales_y.append(scale_y)
        offsets_x.append(((ps[0] + ps[2]) - (local[0] + local[2]) * scale_x) / 2.0)
        offsets_y.append(((ps[1] + ps[3]) - (local[1] + local[3]) * scale_y) / 2.0)
        count += 1
    if not count:
        return PhotoshopCalibration()
    return PhotoshopCalibration(
        offset_x_px=median(offsets_x),
        offset_y_px=median(offsets_y),
        scale_x=median(scales_x),
        scale_y=median(scales_y),
        sample_count=count,
    )


class OfflinePhotoshopCollisionEngine:
    """Raster collision evaluator with no Photoshop runtime dependency."""

    def __init__(self, calibration: PhotoshopCalibration | None = None, safety_padding: int = 8):
        self.calibration = calibration or PhotoshopCalibration()
        self.safety_padding = max(2, int(safety_padding))

    def evaluate(
        self,
        placed_lines: Sequence[Any],
        polygon: Sequence[Sequence[float]],
        font_path: str,
        style: TypesetTextStyle,
        dpi: float,
    ) -> OfflineCollisionResult:
        if len(polygon) < 3:
            raise ValueError("polygon must contain at least three points")
        points = np.asarray(polygon, dtype=np.float64)
        min_x = math.floor(float(points[:, 0].min())) - self.safety_padding
        min_y = math.floor(float(points[:, 1].min())) - self.safety_padding
        max_x = math.ceil(float(points[:, 0].max())) + self.safety_padding
        max_y = math.ceil(float(points[:, 1].max())) + self.safety_padding
        width, height = max(1, max_x - min_x + 1), max(1, max_y - min_y + 1)

        ink = np.zeros((height, width), dtype=np.uint8)
        renderer = PhaseAwareOfflineGlyphRenderer(font_path, style, dpi=int(round(dpi)))
        try:
            for line in placed_lines:
                renderer.render_line_to_buffer(line, ink, width, height, -min_x, -min_y)
        finally:
            renderer.close()

        ink = self._apply_calibration(ink)
        usable = np.zeros_like(ink)
        local_polygon = np.rint(points - np.array([min_x, min_y])).astype(np.int32)
        cv2.fillPoly(usable, [local_polygon], 255)

        threshold = max(0, min(255, int(self.calibration.alpha_threshold)))
        ink_binary = ink >= threshold if threshold else ink > 0
        outside = ink_binary & (usable == 0)
        ink_pixels = int(np.count_nonzero(ink_binary))
        outside_pixels = int(np.count_nonzero(outside))
        return OfflineCollisionResult(
            collides=outside_pixels > 0,
            outside_pixels=outside_pixels,
            ink_pixels=ink_pixels,
            outside_ratio=(outside_pixels / ink_pixels) if ink_pixels else 0.0,
            ink_bounds=_mask_bounds(ink_binary),
        )

    def _apply_calibration(self, ink: np.ndarray) -> np.ndarray:
        c = self.calibration
        matrix = np.array([[c.scale_x, 0.0, c.offset_x_px], [0.0, c.scale_y, c.offset_y_px]], dtype=np.float32)
        corrected = cv2.warpAffine(ink, matrix, (ink.shape[1], ink.shape[0]), flags=cv2.INTER_LINEAR, borderValue=0)
        radius = max(0, int(math.ceil(c.dilation_px)))
        if radius:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
            corrected = cv2.dilate(corrected, kernel)
        return corrected


class OfflineGlyphRenderer(GlyphRenderer):
    """Experimental renderer with ctypes objects required by freetype-py."""

    def _set_transform(self, face: Any) -> None:
        face.set_transform(self._transform_matrix(), freetype.Vector(0, 0))

    def _transform_matrix(self):
        h = self.style.horizontal_scale / 100.0
        v = self.style.vertical_scale / 100.0
        shear = math.tan(math.radians(12.0)) if self.style.faux_italic else 0.0
        return freetype.Matrix(
            int(h * 65536),
            int(shear * v * 65536),
            0,
            int(v * 65536),
        )

    def _load_glyph_with_style(self, face: Any, glyph_id: int) -> None:
        # Photoshop "Smooth" uses fractional outline positioning; disabling
        # FreeType grid hinting is substantially closer than TARGET_NORMAL.
        flags = freetype.FT_LOAD_DEFAULT | freetype.FT_LOAD_NO_HINTING | freetype.FT_LOAD_NO_BITMAP
        face.load_glyph(glyph_id, flags)
        if self.style.faux_bold and face.glyph.format == freetype.FT_GLYPH_FORMAT_OUTLINE:
            try:
                size_px = float(self.style.font_size_pt) * float(self.dpi) / 72.0
                freetype.FT_Outline_Embolden(ctypes.byref(face.glyph.outline._FT_Outline), int(round(size_px * 64.0 * 0.04)))
            except Exception:
                pass
        face.glyph.render(freetype.FT_RENDER_MODE_NORMAL)

    def _blit_glyph_bitmap(self, bitmap, x0, y0, buffer, buf_w, buf_h, color_rgba) -> None:
        if buffer.ndim != 2:
            return super()._blit_glyph_bitmap(bitmap, x0, y0, buffer, buf_w, buf_h, color_rgba)
        x1, y1 = max(0, x0), max(0, y0)
        x2, y2 = min(buf_w, x0 + bitmap.width), min(buf_h, y0 + bitmap.rows)
        for by in range(y1, y2):
            sy = by - y0
            for bx in range(x1, x2):
                sx = bx - x0
                value = int(bitmap.buffer[sy * bitmap.pitch + sx])
                if value:
                    buffer[by, bx] = min(255, int(buffer[by, bx]) + value)


class PhaseAwareOfflineGlyphRenderer(OfflineGlyphRenderer):
    """Preserve the 1/64 px glyph phase that CoolType visibly reacts to."""

    def render_line_to_buffer(self, line, buffer, buffer_width, buffer_height, origin_x, origin_y, color_rgba=(0, 0, 0, 255)) -> None:
        face = self._ensure_face()
        matrix = self._transform_matrix()
        pen_x = float(origin_x + line.start_x)
        pen_y = float(origin_y + line.baseline_y)
        baseline_shift = float(self.style.baseline_shift_px)
        for atom in line.atoms:
            for glyph in atom.glyphs:
                glyph_x = pen_x + float(glyph.x_offset)
                glyph_y = pen_y + float(glyph.y_offset) + baseline_shift
                base_x = math.floor(glyph_x)
                base_y = math.floor(glyph_y)
                phase_x = int(round((glyph_x - base_x) * 64.0))
                phase_y = int(round(-(glyph_y - base_y) * 64.0))
                face.set_transform(matrix, freetype.Vector(phase_x, phase_y))
                self._load_glyph_with_style(face, glyph.glyph_id)
                slot = face.glyph
                if slot.bitmap.width and slot.bitmap.rows:
                    self._blit_glyph_bitmap(slot.bitmap, int(base_x + slot.bitmap_left), int(base_y - slot.bitmap_top), buffer, buffer_width, buffer_height, color_rgba)
                faux_bold_advance = (float(self.style.font_size_pt) * float(self.dpi) / 72.0 * 0.025) if self.style.faux_bold else 0.0
                pen_x += float(glyph.x_advance) + faux_bold_advance


class ProfiledPhaseAwareGlyphRenderer(PhaseAwareOfflineGlyphRenderer):
    """Apply a measured CoolType correction to each glyph's own 1/64 phase."""

    def __init__(self, font_path: str, style: TypesetTextStyle, dpi: float, phase_filters: Sequence[dict[str, Any]]):
        super().__init__(font_path, style, dpi=dpi)
        if len(phase_filters) != 64:
            raise ValueError("phase profile must contain exactly 64 filters")
        self.phase_filters = list(phase_filters)

    def render_line_to_buffer(self, line, buffer, buffer_width, buffer_height, origin_x, origin_y, color_rgba=(0, 0, 0, 255)) -> None:
        face = self._ensure_face()
        matrix = self._transform_matrix()
        pen_x = float(origin_x + line.start_x)
        pen_y = float(origin_y + line.baseline_y)
        for atom in line.atoms:
            for glyph in atom.glyphs:
                glyph_x = pen_x + float(glyph.x_offset)
                glyph_y = pen_y + float(glyph.y_offset) + float(self.style.baseline_shift_px)
                base_x, base_y = math.floor(glyph_x), math.floor(glyph_y)
                fraction = glyph_x - base_x
                phase_index = int(round(fraction * 64.0)) % 64
                phase_x = int(round(fraction * 64.0))
                phase_y = int(round(-(glyph_y - base_y) * 64.0))
                face.set_transform(matrix, freetype.Vector(phase_x, phase_y))
                self._load_glyph_with_style(face, glyph.glyph_id)
                slot = face.glyph
                if slot.bitmap.width and slot.bitmap.rows:
                    glyph_mask = self._bitmap_array(slot.bitmap)
                    filtered, pad = self._filter_glyph(glyph_mask, self.phase_filters[phase_index])
                    self._blit_array(filtered, int(base_x + slot.bitmap_left - pad), int(base_y - slot.bitmap_top - pad), buffer)
                faux_bold_advance = (float(self.style.font_size_pt) * float(self.dpi) / 72.0 * 0.025) if self.style.faux_bold else 0.0
                pen_x += float(glyph.x_advance) + faux_bold_advance

    @staticmethod
    def _bitmap_array(bitmap) -> np.ndarray:
        rows, width, pitch = int(bitmap.rows), int(bitmap.width), int(bitmap.pitch)
        raw = np.frombuffer(bytes(bitmap.buffer), dtype=np.uint8)
        stride = abs(pitch)
        shaped = raw[:rows * stride].reshape(rows, stride)[:, :width]
        return shaped[::-1].copy() if pitch < 0 else shaped.copy()

    @staticmethod
    def _filter_glyph(mask: np.ndarray, phase: dict[str, Any]) -> tuple[np.ndarray, int]:
        pad = 2
        padded = np.pad(mask, pad, mode="constant")
        gamma = float(phase.get("gamma", 1.0)); gain = float(phase.get("gain", 1.0))
        corrected = np.clip(np.rint(np.power(padded.astype(np.float32) / 255.0, gamma) * 255.0 * gain), 0, 255).astype(np.uint8)
        morph = int(phase.get("morphology_px", 0))
        if morph:
            kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
            corrected = cv2.dilate(corrected, kernel) if morph > 0 else cv2.erode(corrected, kernel)
        dx, dy = int(phase.get("offset_x_px", 0)), int(phase.get("offset_y_px", 0))
        matrix = np.asarray([[1, 0, dx], [0, 1, dy]], dtype=np.float32)
        corrected = cv2.warpAffine(corrected, matrix, (corrected.shape[1], corrected.shape[0]), flags=cv2.INTER_NEAREST, borderValue=0)
        threshold = int(phase.get("alpha_threshold", 1))
        corrected[corrected < threshold] = 0
        return corrected, pad

    @staticmethod
    def _blit_array(source: np.ndarray, x0: int, y0: int, destination: np.ndarray) -> None:
        x1, y1 = max(0, x0), max(0, y0)
        x2, y2 = min(destination.shape[1], x0 + source.shape[1]), min(destination.shape[0], y0 + source.shape[0])
        if x1 >= x2 or y1 >= y2:
            return
        src = source[y1-y0:y2-y0, x1-x0:x2-x0]
        destination[y1:y2, x1:x2] = np.maximum(destination[y1:y2, x1:x2], src)


class SupersampledPhaseGlyphRenderer(OfflineGlyphRenderer):
    """Font-agnostic outline coverage at high resolution, then area resolve."""

    def __init__(
        self,
        font_path: str,
        style: TypesetTextStyle,
        dpi: float,
        supersample: int = 8,
        resolve_offset_x_px: float = 0.0,
        resolve_offset_y_px: float = 0.0,
        resolve_interpolation: int = cv2.INTER_AREA,
        resolve_blur_sigma_px: float = 0.0,
        optical_adjustments_px: tuple[float, float, float, float] | None = None,
        binarize_fine_grid: bool = False,
        horizontal_dither_phase: int = 0,
        vertical_dither_phase: int = 0,
    ):
        super().__init__(font_path, style, dpi=dpi)
        self.supersample = max(2, int(supersample))
        self.resolve_offset_x_px = float(resolve_offset_x_px)
        self.resolve_offset_y_px = float(resolve_offset_y_px)
        self.resolve_interpolation = int(resolve_interpolation)
        self.resolve_blur_sigma_px = max(0.0, float(resolve_blur_sigma_px))
        self.optical_adjustments_px = optical_adjustments_px
        self.binarize_fine_grid = bool(binarize_fine_grid)
        self.horizontal_dither_phase = int(horizontal_dither_phase)
        self.vertical_dither_phase = int(vertical_dither_phase)

    def _ensure_face(self) -> Any:
        if self._face is None:
            self._face = freetype.Face(self.font_path)
            size_26_6 = int(self.style.font_size_pt * self.supersample * 64)
            self._face.set_char_size(size_26_6, size_26_6, int(self.dpi), int(self.dpi))
        return self._face

    def render_line_to_buffer(self, line, buffer, buffer_width, buffer_height, origin_x, origin_y, color_rgba=(0, 0, 0, 255)) -> None:
        face = self._ensure_face()
        ss = self.supersample
        matrix = self._transform_matrix()
        pen_x = float(origin_x + line.start_x)
        pen_y = float(origin_y + line.baseline_y)
        for atom in line.atoms:
            for glyph in atom.glyphs:
                glyph_x = pen_x + float(glyph.x_offset)
                glyph_y = pen_y + float(glyph.y_offset) + float(self.style.baseline_shift_px)
                origin_x_hi = glyph_x * ss
                origin_y_hi = glyph_y * ss
                base_x_hi, base_y_hi = math.floor(origin_x_hi), math.floor(origin_y_hi)
                face.set_transform(matrix, freetype.Vector(int(round((origin_x_hi-base_x_hi)*64)), int(round(-(origin_y_hi-base_y_hi)*64))))
                self._load_glyph_with_style(face, glyph.glyph_id)
                slot = face.glyph
                if slot.bitmap.width and slot.bitmap.rows:
                    high = ProfiledPhaseAwareGlyphRenderer._bitmap_array(slot.bitmap)
                    x0_hi = int(round(base_x_hi + slot.bitmap_left + self.resolve_offset_x_px * ss))
                    y0_hi = int(round(base_y_hi - slot.bitmap_top + self.resolve_offset_y_px * ss))
                    x1, y1 = math.floor(x0_hi / ss), math.floor(y0_hi / ss)
                    x2 = math.ceil((x0_hi + high.shape[1]) / ss)
                    y2 = math.ceil((y0_hi + high.shape[0]) / ss)
                    patch_hi = np.zeros(((y2-y1)*ss, (x2-x1)*ss), dtype=np.uint8)
                    ox, oy = x0_hi - x1*ss, y0_hi - y1*ss
                    patch_hi[oy:oy+high.shape[0], ox:ox+high.shape[1]] = high
                    if self.binarize_fine_grid or self.optical_adjustments_px:
                        left, right, up, down = self.optical_adjustments_px or (0.0, 0.0, 0.0, 0.0)
                        patch_hi = adjust_high_resolution_bitmap_directional(
                            patch_hi,
                            left_total=int(round(left * ss * ss)),
                            right_total=int(round(right * ss * ss)),
                            up_total=int(round(up * ss * ss)),
                            down_total=int(round(down * ss * ss)),
                            grid_ratio=ss,
                            horizontal_phase=self.horizontal_dither_phase,
                            vertical_phase=self.vertical_dither_phase,
                        )
                    if self.resolve_blur_sigma_px:
                        sigma_hi = self.resolve_blur_sigma_px * ss
                        patch_hi = cv2.GaussianBlur(
                            patch_hi,
                            (0, 0),
                            sigmaX=sigma_hi,
                            sigmaY=sigma_hi,
                            borderType=cv2.BORDER_CONSTANT,
                        )
                    patch = cv2.resize(
                        patch_hi,
                        (x2-x1, y2-y1),
                        interpolation=self.resolve_interpolation,
                    )
                    ProfiledPhaseAwareGlyphRenderer._blit_array(patch, x1, y1, buffer)
                faux_bold_advance = (float(self.style.font_size_pt) * float(self.dpi) / 72.0 * 0.025) if self.style.faux_bold else 0.0
                pen_x += float(glyph.x_advance) + faux_bold_advance


class HintedPhaseGlyphRenderer(PhaseAwareOfflineGlyphRenderer):
    def __init__(self, font_path: str, style: TypesetTextStyle, dpi: float, hint_mode: str):
        super().__init__(font_path, style, dpi=dpi)
        self.hint_mode = hint_mode

    def _load_glyph_with_style(self, face: Any, glyph_id: int) -> None:
        target = freetype.FT_LOAD_TARGET_LIGHT if self.hint_mode == "light" else freetype.FT_LOAD_TARGET_NORMAL
        flags = freetype.FT_LOAD_DEFAULT | target
        if self.hint_mode == "none":
            flags |= freetype.FT_LOAD_NO_HINTING | freetype.FT_LOAD_NO_BITMAP
        face.load_glyph(glyph_id, flags)
        face.glyph.render(freetype.FT_RENDER_MODE_NORMAL)


def _mask_bounds(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    return int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)
