"""Apply one measured context crop to a fixed baseline and score whole alpha.

This module is an experiment helper, not a general renderer.  It replaces the
entire calibrated crop (including zero alpha) so that a context patch can
correct either a missing or an extra baseline pixel without blending rules.
"""

from __future__ import annotations

import numpy as np

from experiments.context_token_atlas import ContextTokenCropPlacement, ContextTokenPhaseAtlas


def patch_baseline_with_context_crop(
    baseline_alpha: np.ndarray,
    atlas: ContextTokenPhaseAtlas,
    placement: ContextTokenCropPlacement,
) -> tuple[np.ndarray, dict]:
    """Replace exactly one full in-bounds measured crop in a baseline canvas."""
    if baseline_alpha.ndim != 2:
        raise ValueError("baseline alpha must be a 2D canvas")
    patch = atlas.compose_crops((placement,), width=baseline_alpha.shape[1], height=baseline_alpha.shape[0])
    crop = atlas.spec.crop
    left = placement.anchor_x - int(atlas.spec.anchor_x) + crop.left
    top = placement.anchor_y - int(atlas.spec.anchor_y) + crop.top
    right, bottom = left + crop.width, top + crop.height
    if left < 0 or top < 0 or right > baseline_alpha.shape[1] or bottom > baseline_alpha.shape[0]:
        raise LookupError("context crop lies outside baseline canvas")
    output = baseline_alpha.copy()
    output[top:bottom, left:right] = patch[top:bottom, left:right]
    return output, {"left": left, "top": top, "width": crop.width, "height": crop.height}


def compare_whole_reference(
    reference_alpha: np.ndarray,
    baseline_alpha: np.ndarray,
    atlas: ContextTokenPhaseAtlas,
    placement: ContextTokenCropPlacement,
) -> dict:
    """Report exact full-canvas parity before and after one context replacement."""
    if reference_alpha.ndim != 2 or reference_alpha.shape != baseline_alpha.shape:
        raise ValueError("reference and baseline alpha canvases must be matching 2D arrays")
    candidate, crop = patch_baseline_with_context_crop(baseline_alpha, atlas, placement)
    baseline_mismatches = int(np.count_nonzero(reference_alpha != baseline_alpha))
    mismatches = int(np.count_nonzero(reference_alpha != candidate))
    return {
        "schema": "cooltype-context-token-whole-reference-probe-v1",
        "baseline_mismatches": baseline_mismatches,
        "context_patch": {
            "key": {"left": placement.key.left, "token": placement.key.token, "right": placement.key.right},
            "phase": placement.phase,
            "anchor_x": placement.anchor_x,
            "anchor_y": placement.anchor_y,
            "crop": crop,
        },
        "mismatches_after_patch": mismatches,
        "exact_alpha_ratio_after_patch": float(np.mean(reference_alpha == candidate)),
        "scope": "one measured context crop over a supplied fixed baseline; not universal parity",
    }
