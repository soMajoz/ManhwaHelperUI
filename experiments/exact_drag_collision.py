"""Offline exact collision checks for dragging checksum-bound alpha atlases."""
from __future__ import annotations

import numpy as np

from experiments.exact_paragraph_run_atlas import ExactParagraphRunAtlas


def translate_mask(mask: np.ndarray, *, dx: int, dy: int) -> np.ndarray:
    """Integer-only canvas translation; subpixel drags require another atlas phase."""
    if mask.ndim != 2:
        raise ValueError("collision mask must be two-dimensional")
    if int(dx) != dx or int(dy) != dy:
        raise LookupError("subpixel drag requires a separately calibrated atlas phase")
    dx, dy = int(dx), int(dy)
    output = np.zeros_like(mask, dtype=bool)
    sx1, sy1 = max(0, -dx), max(0, -dy)
    sx2, sy2 = min(mask.shape[1], mask.shape[1] - dx), min(mask.shape[0], mask.shape[0] - dy)
    if sx1 < sx2 and sy1 < sy2:
        output[sy1 + dy:sy2 + dy, sx1 + dx:sx2 + dx] = mask[sy1:sy2, sx1:sx2]
    return output


def drag_collision(atlas: ExactParagraphRunAtlas, *, phase: int, dx: int, dy: int) -> dict:
    """Compare one exact run against its integer-translated drag position."""
    fixed = atlas.collision_phase(phase)
    moved = translate_mask(fixed, dx=dx, dy=dy)
    overlap = fixed & moved
    return {"phase": phase, "dx": dx, "dy": dy, "overlap_pixels": int(np.count_nonzero(overlap)), "collides": bool(np.any(overlap))}


def drag_pair_collision(fixed: ExactParagraphRunAtlas, moving: ExactParagraphRunAtlas, *, phase: int, dx: int, dy: int) -> dict:
    """Exact collision of two checksum-bound runs on one equal-sized canvas."""
    first, second = fixed.collision_phase(phase), moving.collision_phase(phase)
    if first.shape != second.shape:
        raise LookupError("pair collision requires equal exact canvases")
    moved = translate_mask(second, dx=dx, dy=dy); overlap = first & moved
    return {"phase": phase, "dx": dx, "dy": dy, "overlap_pixels": int(np.count_nonzero(overlap)), "collides": bool(np.any(overlap))}


def phase_aware_drag_collision(atlas: ExactParagraphRunAtlas, *, phase: int, dx: float, dy: int) -> dict:
    """Exact self-drag on the calibrated 1/phase_count horizontal lattice."""
    if int(dy) != dy:
        raise LookupError("vertical subpixel drag requires a separately calibrated vertical phase")
    units = float(dx) * atlas.spec.phase_count; rounded = round(units)
    if abs(units - rounded) > 1e-9:
        raise LookupError("horizontal drag lies outside the calibrated phase lattice")
    fixed = atlas.collision_phase(phase); total = int(phase) + int(rounded)
    moved_phase, integer_dx = total % atlas.spec.phase_count, total // atlas.spec.phase_count
    moved = translate_mask(atlas.collision_phase(moved_phase), dx=integer_dx, dy=int(dy)); overlap = fixed & moved
    return {"phase": phase, "moving_phase": moved_phase, "dx": dx, "dy": dy, "integer_dx": integer_dx, "overlap_pixels": int(np.count_nonzero(overlap)), "collides": bool(np.any(overlap))}
