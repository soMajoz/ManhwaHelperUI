"""Exact-alpha probe for one explicitly phased context-token crop.

This is intentionally narrower than a text renderer: it proves or disproves a
particular measured token crop against a supplied immutable reference.  A
passing result must not be presented as whole-string or universal parity.
"""

from __future__ import annotations

import numpy as np

from experiments.context_token_atlas import ContextTokenCropPlacement, ContextTokenPhaseAtlas


def compare_context_crop(
    reference_alpha: np.ndarray,
    atlas: ContextTokenPhaseAtlas,
    placement: ContextTokenCropPlacement,
) -> dict:
    """Compare exactly one full measured crop; reject clipping as inconclusive."""
    if reference_alpha.ndim != 2:
        raise ValueError("reference alpha must be a 2D canvas")
    candidate = atlas.compose_crops((placement,), width=reference_alpha.shape[1], height=reference_alpha.shape[0])
    crop = atlas.spec.crop
    left = placement.anchor_x - int(atlas.spec.anchor_x) + crop.left
    top = placement.anchor_y - int(atlas.spec.anchor_y) + crop.top
    right, bottom = left + crop.width, top + crop.height
    if left < 0 or top < 0 or right > reference_alpha.shape[1] or bottom > reference_alpha.shape[0]:
        raise LookupError("context crop lies outside immutable reference canvas")
    reference_crop = reference_alpha[top:bottom, left:right]
    candidate_crop = candidate[top:bottom, left:right]
    mismatches = int(np.count_nonzero(reference_crop != candidate_crop))
    return {
        "schema": "cooltype-context-token-reference-probe-v1",
        "token": {
            "left": placement.key.left,
            "token": placement.key.token,
            "right": placement.key.right,
        },
        "phase": placement.phase,
        "anchor_x": placement.anchor_x,
        "anchor_y": placement.anchor_y,
        "crop": {"left": left, "top": top, "width": crop.width, "height": crop.height},
        "pixels": int(reference_crop.size),
        "mismatches": mismatches,
        "exact_alpha_ratio": float(np.mean(reference_crop == candidate_crop)),
        "reference_nonzero": int(np.count_nonzero(reference_crop)),
        "candidate_nonzero": int(np.count_nonzero(candidate_crop)),
        "scope": "single measured context-token crop only; not whole-string or universal parity",
    }
