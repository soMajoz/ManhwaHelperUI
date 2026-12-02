"""Fail-closed local constraints for Alt-drag of measured text masks.

This is deliberately a small adapter between the exact paragraph atlas and a
future UI.  It never starts Photoshop, asks a platform text renderer for an
estimate, or substitutes a visually similar run.  A caller receives a clear
runtime decision instead: use the measured mask, queue offline calibration,
or reject a move that cannot be represented exactly.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable

import numpy as np

from experiments.exact_drag_collision import translate_mask
from experiments.exact_paragraph_run_atlas import ExactParagraphRunAtlas, ExactParagraphRunSpec
from experiments.exact_paragraph_run_capture_worker import _spec_from_payload
from experiments.offline_exact_paragraph_run_calibration_queue import (
    promotion_status,
    request_key,
)


@dataclass(frozen=True)
class TextBounds:
    """Inclusive-left/top, exclusive-right/bottom allowed pixel rectangle."""

    left: int
    top: int
    width: int
    height: int

    def __post_init__(self) -> None:
        if min(self.left, self.top) < 0 or min(self.width, self.height) <= 0:
            raise ValueError("text bounds must be a non-empty non-negative rectangle")

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height


def text_collision_spec(spec: ExactParagraphRunSpec) -> ExactParagraphRunSpec:
    """Normalize a visual run to its Photoshop logical-text collision basis.

    Photoshop stroke does not participate in the requested collision rule, so
    it must never alter the key nor expand a collision mask.  Other geometry
    remains exact: text, font identity, canvas, position, line box and phase
    coverage are still part of the normalized run.
    """
    return replace(spec, stroke_px=0.0)


def collision_key(spec: ExactParagraphRunSpec) -> str:
    return request_key(text_collision_spec(spec))


class ExactTextConstraintRuntime:
    """Validated exact text masks plus local collision/bounds decisions."""

    def __init__(self, atlases: Iterable[ExactParagraphRunAtlas], *, eligible_request_keys: Iterable[str]) -> None:
        eligible = frozenset(eligible_request_keys)
        loaded: dict[str, ExactParagraphRunAtlas] = {}
        for atlas in atlases:
            if atlas.spec.stroke_px != 0:
                raise LookupError("collision sources must be calibrated without Photoshop stroke")
            key = collision_key(atlas.spec)
            if key not in eligible:
                raise LookupError("atlas lacks a currently eligible offline calibration promotion")
            if key in loaded:
                raise ValueError("exact text constraint runtime repeats a request key")
            loaded[key] = atlas
        self._atlases = loaded
        self._eligible = eligible

    @classmethod
    def from_promotions(cls, promotion_paths: Iterable[str | Path]) -> "ExactTextConstraintRuntime":
        """Load only intact, currently eligible offline promotion artifacts."""
        atlases: list[ExactParagraphRunAtlas] = []
        eligible: list[str] = []
        for raw_path in promotion_paths:
            status = promotion_status(raw_path)
            if not status.get("eligible"):
                continue
            promotion = json.loads(Path(raw_path).read_text(encoding="utf-8"))
            request = json.loads(Path(promotion["request_file"]).read_text(encoding="utf-8"))
            spec = _spec_from_payload(request["spec"])
            # A decorated visual capture is useful for visual preview, but its
            # alpha cannot stand in for Photoshop's logical text collision.
            # Only a separately measured zero-stroke capture is admitted.
            if spec.stroke_px == 0:
                atlases.append(ExactParagraphRunAtlas.from_manifest(spec, promotion["atlas_file"]))
                eligible.append(collision_key(spec))
        return cls(atlases, eligible_request_keys=eligible)

    def action_for(self, spec: ExactParagraphRunSpec) -> str:
        """Return a runtime-safe route without writing a request or using Photoshop."""
        return "use_exact_text_mask" if collision_key(spec) in self._atlases else "queue_offline_exact_paragraph_run_calibration"

    def collision_mask(self, spec: ExactParagraphRunSpec, phase: int) -> np.ndarray:
        """Return a copy of the measured text-ink mask, or fail closed."""
        atlas = self._atlases.get(collision_key(spec))
        if atlas is None:
            raise LookupError("exact text collision mask is not calibrated for this run")
        if int(phase) != phase or not 0 <= int(phase) < atlas.spec.phase_count:
            raise LookupError("exact text collision horizontal phase is not calibrated")
        return atlas.collision_phase(int(phase))

    def constrain_alt_drag(
        self,
        spec: ExactParagraphRunSpec,
        *,
        phase: int,
        dx: float,
        dy: float,
        bounds: TextBounds,
        blockers: Iterable[tuple[ExactParagraphRunSpec, int]] = (),
    ) -> dict:
        """Check one proposed Alt-drag against bounds and existing text masks.

        Horizontal movement is exact only on the run's calibrated phase lattice.
        Vertical fractional movement is intentionally unrepresentable: it needs
        an independently calibrated exact run rather than interpolation.
        """
        key = collision_key(spec)
        atlas = self._atlases.get(key)
        if atlas is None:
            return {"decision": "queue_offline_exact_paragraph_run_calibration", "request_key": key}
        if int(phase) != phase or not 0 <= int(phase) < atlas.spec.phase_count:
            return {"decision": "rejected_unrepresentable_drag", "reason": "horizontal_phase_is_not_calibrated"}
        if int(dy) != dy:
            return {"decision": "rejected_unrepresentable_drag", "reason": "vertical_subpixel_requires_another_exact_profile"}
        units = float(dx) * atlas.spec.phase_count
        lattice_units = round(units)
        if abs(units - lattice_units) > 1e-9:
            return {"decision": "rejected_unrepresentable_drag", "reason": "horizontal_drag_outside_phase_lattice"}
        moving_phase_total = int(phase) + int(lattice_units)
        moving_phase = moving_phase_total % atlas.spec.phase_count
        integer_dx = moving_phase_total // atlas.spec.phase_count
        integer_dy = int(dy)
        original = atlas.collision_phase(moving_phase)
        height, width = original.shape
        if bounds.right > width or bounds.bottom > height:
            raise ValueError("text bounds exceed the exact atlas canvas")

        yy, xx = np.nonzero(original)
        projected_x, projected_y = xx + integer_dx, yy + integer_dy
        outside = (
            (projected_x < bounds.left) | (projected_x >= bounds.right)
            | (projected_y < bounds.top) | (projected_y >= bounds.bottom)
        )
        if np.any(outside):
            return {
                "decision": "blocked_by_bounds", "outside_pixels": int(np.count_nonzero(outside)),
                "moving_phase": moving_phase, "integer_dx": integer_dx, "integer_dy": integer_dy,
            }
        moved = translate_mask(original, dx=integer_dx, dy=integer_dy)
        overlap_pixels = 0
        for blocker_spec, blocker_phase in blockers:
            blocker_key = collision_key(blocker_spec)
            blocker = self._atlases.get(blocker_key)
            if blocker is None:
                return {"decision": "queue_offline_exact_paragraph_run_calibration", "request_key": blocker_key}
            if blocker.collision_phase(blocker_phase).shape != moved.shape:
                return {"decision": "rejected_unrepresentable_drag", "reason": "blocker_canvas_differs"}
            overlap_pixels += int(np.count_nonzero(moved & blocker.collision_phase(blocker_phase)))
        if overlap_pixels:
            return {
                "decision": "blocked_by_collision", "overlap_pixels": overlap_pixels,
                "moving_phase": moving_phase, "integer_dx": integer_dx, "integer_dy": integer_dy,
            }
        return {
            "decision": "accepted", "overlap_pixels": 0, "outside_pixels": 0,
            "moving_phase": moving_phase, "integer_dx": integer_dx, "integer_dy": integer_dy,
        }
