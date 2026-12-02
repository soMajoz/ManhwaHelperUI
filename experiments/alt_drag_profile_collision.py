"""One-render Alt-drag geometry from checksum-bound local collision profiles.

Unlike the Photoshop measurement worker, this route does not probe candidate
heights and does not run a binary search.  It renders one local collision mask
through a strict phase-profile engine, then derives the tight frame directly.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from experiments.local_cooltype_api import LocalCoolTypeEngine, LocalTextSpec


@dataclass(frozen=True)
class AltDragCollisionPrediction:
    y: float
    height: float
    collision_bounds: tuple[int, int, int, int] | None
    collision_pixels: int
    clipped_by_original_frame: bool


def tighten_from_collision_bounds(y: float, height: float, bounds: tuple[int, int, int, int] | None, *, margin_px: float = 2.0) -> AltDragCollisionPrediction:
    """Preserve bubble centre and shrink once to the local collision support."""
    original_y, original_height = float(y), max(1.0, float(height))
    if bounds is None:
        return AltDragCollisionPrediction(original_y, original_height, None, 0, False)
    _left, top, _right, bottom = bounds
    ink_height = max(1.0, float(bottom - top))
    required = math.ceil(ink_height + max(0.0, float(margin_px)))
    if required >= original_height:
        return AltDragCollisionPrediction(original_y, original_height, bounds, 0, required > original_height)
    centre = original_y + original_height / 2.0
    return AltDragCollisionPrediction(centre - required / 2.0, float(required), bounds, 0, False)


def predict_alt_drag(engine: LocalCoolTypeEngine, spec: LocalTextSpec, bubble_y: float, bubble_height: float, *, margin_px: float = 2.0) -> AltDragCollisionPrediction:
    """Render once with a strict local profile and derive Alt-drag geometry."""
    result = engine.evaluate(spec)
    prediction = tighten_from_collision_bounds(bubble_y, bubble_height, result.logical_bounds, margin_px=margin_px)
    return AltDragCollisionPrediction(
        prediction.y, prediction.height, prediction.collision_bounds,
        int((result.collision_mask > 0).sum()), prediction.clipped_by_original_frame,
    )
