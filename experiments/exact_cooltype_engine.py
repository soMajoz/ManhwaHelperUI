"""A fully local, fail-closed assembly of measured exact CoolType artifacts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from experiments.exact_alt_frame_atlas import ExactAltFrameAtlas, ExactAltFrameSpec
from experiments.exact_document_run_atlas import ExactDocumentRunSpec
from experiments.exact_document_run_backend import ExactDocumentRunBackend
from experiments.exact_typography_contract import require_matching_typography


@dataclass(frozen=True)
class ExactCoolTypeResult:
    frame_height_px: float
    visual_alpha: np.ndarray
    logical_collision_mask: np.ndarray


class ExactCoolTypeEngine:
    """Render only a complete, checksum-verified measured configuration.

    This intentionally has no heuristic or platform-rasterizer fallback.  It
    is a correct local engine for catalogued artifacts, not a claim that an
    unmeasured run can be inferred.
    """

    def __init__(self, visual_collision_backend: ExactDocumentRunBackend, frame_atlas: ExactAltFrameAtlas) -> None:
        self._backend = visual_collision_backend
        self._frame_atlas = frame_atlas

    def evaluate(self, run: ExactDocumentRunSpec, phase: int, frame: ExactAltFrameSpec) -> ExactCoolTypeResult:
        require_matching_typography(run, frame)
        return ExactCoolTypeResult(
            frame_height_px=self._frame_atlas.require(frame),
            visual_alpha=self._backend.visual_alpha(run, phase),
            logical_collision_mask=self._backend.collision_mask(run, phase),
        )
