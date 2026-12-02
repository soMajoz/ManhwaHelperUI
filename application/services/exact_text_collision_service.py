"""Production adapter for local, calibrated Alt-drag frame shrink.

The adapter is intentionally fail-closed: missing or invalid calibration never
asks Photoshop to measure text.  It returns a queue request and lets the
existing non-Photoshop layout fallback keep the current frame until an offline
calibration has been promoted.
"""
from __future__ import annotations

import math
from pathlib import Path
import shutil
from functools import lru_cache

import numpy as np

from experiments.exact_paragraph_run_atlas import ExactParagraphRunSpec
from experiments.exact_text_constraint_runtime import ExactTextConstraintRuntime
from experiments.text_collision_calibration_router import TextCollisionCalibrationRouter
from experiments.text_collision_profile_catalog import load_runtime


# The PSD-folder workflow already owns this directory for its session and tile
# cache.  Keeping collision profiles below it prevents a second, nearly
# identical hidden folder from appearing next to every chapter.
COLLISION_WORKSPACE_DIR = ".manhwahelper"
_LEGACY_COLLISION_WORKSPACE_DIR = ".manhwa_helper"


def collision_storage_root(folder: str | Path) -> Path:
    """Return the canonical profile directory and migrate our old typo safely.

    Only the collision subtree is moved.  Existing canonical files win, while
    a non-identical legacy file is retained under ``migration_conflicts`` so a
    profile or a queued request can never be silently lost.
    """
    folder = Path(folder).resolve()
    canonical = folder / COLLISION_WORKSPACE_DIR / "text_collision"
    legacy = folder / _LEGACY_COLLISION_WORKSPACE_DIR / "text_collision"
    if not legacy.is_dir():
        return canonical
    try:
        for source in sorted((path for path in legacy.rglob("*") if path.is_file()), key=lambda path: str(path)):
            relative = source.relative_to(legacy)
            target = canonical / relative
            if target.exists() and target.read_bytes() != source.read_bytes():
                target = canonical / "migration_conflicts" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                source.unlink()
            else:
                shutil.move(str(source), str(target))
        for directory in sorted((path for path in legacy.rglob("*") if path.is_dir()), key=lambda path: len(path.parts), reverse=True):
            directory.rmdir()
        legacy.rmdir()
        legacy.parent.rmdir()
    except OSError:
        # The canonical path remains usable even if a locked legacy artifact
        # cannot be migrated during this launch.
        pass
    return canonical


class ExactTextCollisionService:
    """Load local collision profiles and shrink a known text frame without PS."""

    def __init__(
        self,
        catalog_path: str | Path | None,
        request_root: str | Path,
        *,
        runtime: ExactTextConstraintRuntime | None = None,
    ) -> None:
        if runtime is None:
            candidate = Path(catalog_path) if catalog_path else None
            # A damaged or stale catalog must never prevent Form Text or export
            # from completing.  Treat it exactly as an absent calibration: the
            # router will create immutable offline requests and no Photoshop
            # measurement is attempted at runtime.
            try:
                runtime = (
                    load_runtime(candidate)
                    if candidate and candidate.is_file()
                    else ExactTextConstraintRuntime((), eligible_request_keys=())
                )
            except Exception:
                runtime = ExactTextConstraintRuntime((), eligible_request_keys=())
        self._runtime = runtime
        self._router = TextCollisionCalibrationRouter(runtime, request_root)

    def route_and_shrink(self, spec: ExactParagraphRunSpec, *, y: float, h: float, margin_px: float = 2.0) -> dict:
        """Return an exact local Alt-drag shrink or queue calibration.

        The current production fast-Alt behavior preserves the frame centre and
        shrinks its height to the measured ink height plus a small margin.  This
        keeps that geometry, replacing only the Photoshop scratch measurement
        with the checksum-bound base-text mask.
        """
        route = self._router.route(spec)
        if route["action"] != "use_exact_text_mask":
            return {**route, "applied": False, "reason": "exact_mask_not_promoted"}
        try:
            mask = self._runtime.collision_mask(spec, 0)
            rows = self._collision_rows_for_spec(mask, spec)
            if not len(rows):
                return {**route, "applied": False, "reason": "empty_exact_text_mask"}
            ink_height = float(rows[-1] - rows[0] + 1)
            original_y, original_h = float(y), max(1.0, float(h))
            target_h = float(math.ceil(ink_height + max(0.0, float(margin_px))))
            if target_h >= original_h:
                return {**route, "applied": False, "reason": "exact_mask_does_not_shrink_frame", "ink_height": ink_height}
            center = original_y + original_h / 2.0
            return {
                **route,
                "applied": True,
                "mode": "exact_text_collision_frame",
                "y": center - target_h / 2.0,
                "h": target_h,
                "ink_height": ink_height,
            }
        except LookupError:
            return {**route, "applied": False, "reason": "exact_mask_unavailable"}

    @staticmethod
    def _logical_collision_rows(mask: np.ndarray) -> np.ndarray:
        """Return the body rows used by Photoshop-like frame collision.

        A text layer's visual alpha contains thin descenders and decorative
        feet (for example Cyrillic ``д`` / ``у``).  They are visible, but they
        must not make the fast Alt-drag frame taller.  Retain rows that carry a
        meaningful fraction of the widest text body row; an all-thin glyph
        keeps every row because its peak is one pixel.
        """
        coverage = np.count_nonzero(mask, axis=1)
        peak = int(coverage.max(initial=0))
        if peak <= 0:
            return np.empty(0, dtype=np.intp)
        minimum_body_coverage = max(1, int(math.ceil(peak * 0.20)))
        rows = np.flatnonzero(coverage >= minimum_body_coverage)
        return rows if len(rows) else np.flatnonzero(coverage)

    @staticmethod
    @lru_cache(maxsize=256)
    def _outline_descender_units(font_path: str, face_index: int, text: str) -> tuple[int, int]:
        """Return (units-per-em, largest lower outline extension) for a run."""
        try:
            from fontTools.pens.boundsPen import BoundsPen
            from fontTools.ttLib import TTFont

            font = TTFont(font_path, fontNumber=face_index, lazy=True)
            try:
                cmap = font.getBestCmap() or {}
                glyph_set = font.getGlyphSet()
                minimum_y = 0
                for char in text:
                    glyph_name = cmap.get(ord(char))
                    if not glyph_name:
                        continue
                    pen = BoundsPen(glyph_set)
                    glyph_set[glyph_name].draw(pen)
                    if pen.bounds is not None:
                        minimum_y = min(minimum_y, int(math.floor(pen.bounds[1])))
                return int(font["head"].unitsPerEm), max(0, -minimum_y)
            finally:
                font.close()
        except Exception:
            return 0, 0

    def _collision_rows_for_spec(self, mask: np.ndarray, spec: ExactParagraphRunSpec) -> np.ndarray:
        """Apply body support plus the font's logical descender exclusion."""
        rows = self._logical_collision_rows(mask)
        if not len(rows):
            return rows
        units_per_em, descender_units = self._outline_descender_units(
            spec.font_identity.path,
            int(spec.font_identity.face_index),
            spec.text,
        )
        if units_per_em <= 0 or descender_units <= 0:
            return rows
        trim_px = int(round(
            descender_units * float(spec.font_size_pt) * float(spec.dpi) / (72.0 * units_per_em)
        ))
        if trim_px <= 0:
            return rows
        # Never discard most of a line if a malformed font reports absurd
        # metrics.  Normal descenders are far below this safety ceiling.
        trim_px = min(trim_px, max(0, (int(rows[-1]) - int(rows[0]) + 1) // 2))
        if trim_px <= 0:
            return rows
        trimmed = rows[rows <= int(rows[-1]) - trim_px]
        return trimmed if len(trimmed) else rows

    def route_and_center_detection(self, spec: ExactParagraphRunSpec, *, y: float, h: float) -> dict:
        """Center special punctuation by its exact visual mask without shrink.

        This preserves the distinct ellipsis rule: the dots' actual raster
        centre, rather than the paragraph frame or logical collision body, is
        placed at the detection centre.
        """
        route = self._router.route(spec)
        if route["action"] != "use_exact_text_mask":
            return {**route, "applied": False, "reason": "exact_mask_not_promoted"}
        try:
            mask = self._runtime.collision_mask(spec, 0)
            rows = np.flatnonzero(np.any(mask, axis=1))
            if not len(rows):
                return {**route, "applied": False, "reason": "empty_exact_text_mask"}
            visual_center_relative = ((float(rows[0]) + float(rows[-1]) + 1.0) / 2.0) - float(spec.y)
            original_y, original_h = float(y), max(1.0, float(h))
            return {
                **route,
                "applied": True,
                "mode": "exact_detection_center",
                "y": original_y + original_h / 2.0 - visual_center_relative,
                "h": original_h,
                "center_rel_px": visual_center_relative,
            }
        except LookupError:
            return {**route, "applied": False, "reason": "exact_mask_unavailable"}

    def route_and_validate_frame(self, spec: ExactParagraphRunSpec) -> dict:
        """Validate that a known exact text mask stays inside its text frame."""
        route = self._router.route(spec)
        if route["action"] != "use_exact_text_mask":
            return {**route, "validated": False, "reason": "exact_mask_not_promoted"}
        try:
            mask = self._runtime.collision_mask(spec, 0)
            yy, xx = np.nonzero(mask)
            left, top = int(spec.x), int(spec.y)
            right, bottom = left + int(spec.text_width), top + int(spec.text_height)
            outside = (xx < left) | (xx >= right) | (yy < top) | (yy >= bottom)
            return {**route, "validated": not bool(np.any(outside)), "outside_pixels": int(np.count_nonzero(outside))}
        except Exception as error:
            return {
                **route,
                "validated": False,
                "reason": f"exact_mask_validation_failed:{type(error).__name__}",
            }

    def route_and_validate_safe_polygon(
        self,
        spec: ExactParagraphRunSpec,
        local_polygon_points,
        *,
        origin_x: float,
        origin_y: float,
    ) -> dict:
        """Validate a known text mask against a bubble's actual safe polygon.

        ``local_polygon_points`` are bubble-local coordinates.  Only the
        measured ink bounding box is rasterised, keeping this check cheap even
        for a long tiled chapter canvas.  Unknown runs still only create an
        offline request and are never approximated.
        """
        route = self._router.route(spec)
        if route["action"] != "use_exact_text_mask":
            return {**route, "validated": False, "reason": "exact_mask_not_promoted"}
        try:
            import cv2

            mask = self._runtime.collision_mask(spec, 0)
            yy, xx = np.nonzero(mask)
            if not len(xx):
                return {**route, "validated": True, "outside_pixels": 0}
            points = np.asarray(list(local_polygon_points), dtype=np.float64)
            if points.ndim != 2 or points.shape[0] < 3 or points.shape[1] < 2:
                raise ValueError("safe polygon must contain at least three points")

            left, top = int(xx.min()), int(yy.min())
            right, bottom = int(xx.max()) + 1, int(yy.max()) + 1
            crop_points = np.rint(
                points[:, :2] + np.array([float(origin_x) - left, float(origin_y) - top])
            ).astype(np.int32)
            allowed = np.zeros((bottom - top, right - left), dtype=np.uint8)
            cv2.fillPoly(allowed, [crop_points.reshape((-1, 1, 2))], 1)
            ink = mask[top:bottom, left:right] != 0
            outside = ink & (allowed == 0)
            return {
                **route,
                "validated": not bool(np.any(outside)),
                "outside_pixels": int(np.count_nonzero(outside)),
            }
        except Exception as error:
            return {
                **route,
                "validated": False,
                "reason": f"safe_polygon_validation_failed:{type(error).__name__}",
            }
