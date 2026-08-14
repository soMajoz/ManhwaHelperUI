"""Reuse the application's SAM bubble masks for PSD dataset layout."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class SafeArea:
    frame: tuple[float, float, float, float]
    polygon: tuple[tuple[float, float], ...]
    source: str
    confidence: float


def largest_inscribed_rectangle(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """Return the largest axis-aligned rectangle fully contained in a mask."""
    binary = np.asarray(mask, dtype=bool)
    if binary.ndim != 2 or not binary.any():
        return None
    heights = np.zeros(binary.shape[1], dtype=np.int32)
    best_area = 0
    best: tuple[int, int, int, int] | None = None
    for row in range(binary.shape[0]):
        heights = np.where(binary[row], heights + 1, 0)
        stack: list[tuple[int, int]] = []
        for column in range(binary.shape[1] + 1):
            height = int(heights[column]) if column < binary.shape[1] else 0
            start = column
            while stack and stack[-1][1] > height:
                start_index, previous_height = stack.pop()
                area = previous_height * (column - start_index)
                if area > best_area:
                    best_area = area
                    best = (start_index, row - previous_height + 1, column - start_index, previous_height)
                start = start_index
            if not stack or stack[-1][1] < height:
                stack.append((start, height))
    return best


def polygon_mask(shape: tuple[int, int], polygon: list[list[float]] | tuple[tuple[float, float], ...]) -> np.ndarray:
    result = np.zeros(shape, dtype=np.uint8)
    points = np.rint(np.asarray(polygon, dtype=np.float64)).astype(np.int32)
    if points.ndim == 2 and len(points) >= 3:
        cv2.fillPoly(result, [points.reshape((-1, 1, 2))], 1)
    return result


class SamSafeAreaBuilder:
    """Build text-safe rectangles from the same SAM2 service as the UI."""

    def __init__(self, settings_path: Path | None = None, service: Any = None) -> None:
        from application.services.bubble_mask_service import BubbleMaskService

        self.service = service or BubbleMaskService()
        settings_path = settings_path or Path("config/app_settings.json")
        payload = json.loads(settings_path.read_text(encoding="utf-8")) if settings_path.exists() else {}
        defaults = {
            "mask_use_class_defaults": True,
            "mask_text_inset_percent": 10,
            "mask_speech_inset_percent": 8,
            "mask_thought_inset_percent": 8,
            "mask_screams_inset_percent": 5,
            "mask_radio_inset_percent": 8,
            "mask_square_inset_percent": 12,
        }
        defaults.update(payload)
        self.settings = SimpleNamespace(**defaults)

    def build(
        self,
        background_bgr: np.ndarray,
        frame: tuple[float, float, float, float],
        crop_origin: tuple[int, int],
        class_name: str,
        bubble_id: int,
    ) -> SafeArea | None:
        origin_x, origin_y = crop_origin
        x, y, width, height = frame
        bubble = SimpleNamespace(
            id=bubble_id,
            class_name=class_name or "speech",
            x=x - origin_x,
            y=y - origin_y,
            w=width,
            h=height,
        )
        result = self.service.build_mask_for_bubble(
            image_path=None,
            bubble=bubble,
            settings=self.settings,
            image_bgr=background_bgr,
        )
        polygon = result.get("text_safe_polygon") or []
        allowed = polygon_mask(background_bgr.shape[:2], polygon)
        rectangle = largest_inscribed_rectangle(allowed)
        if rectangle is None:
            return None
        left, top, rect_width, rect_height = rectangle
        # Leave room for glyph bearings and anti-aliasing. Accepted samples
        # are verified against the full polygon once Photoshop rerenders them.
        inset = 2
        left += inset
        top += inset
        rect_width -= inset * 2
        rect_height -= inset * 2
        if rect_width < 12 or rect_height < 12:
            return None
        return SafeArea(
            frame=(float(left + origin_x), float(top + origin_y), float(rect_width), float(rect_height)),
            polygon=tuple((float(point[0]), float(point[1])) for point in polygon),
            source=str(result.get("source", "")),
            confidence=float(result.get("confidence", 0.0)),
        )
