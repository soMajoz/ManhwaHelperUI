import numpy as np
import pytest

from experiments.exact_paragraph_run_atlas import ExactParagraphRunAtlas, ExactParagraphRunSpec
from experiments.exact_text_constraint_runtime import ExactTextConstraintRuntime, TextBounds, collision_key
from experiments.local_cooltype_api import FontFaceIdentity
from experiments.offline_exact_paragraph_run_calibration_queue import request_key
from utils.font_registry import get_font_path


def _spec(text="A", *, stroke=0.0):
    return ExactParagraphRunSpec(
        FontFaceIdentity.from_file(get_font_path("ArialMT")), "smooth", 20, 72, text,
        8, 6, 1, 1, 6, 4, 24, "left", stroke_px=stroke, phase_count=4,
    )


def _atlas(spec, pixels_by_phase):
    phases = {phase: np.zeros((6, 8), dtype=np.uint8) for phase in range(4)}
    for phase, pixels in pixels_by_phase.items():
        for y, x in pixels:
            phases[phase][y, x] = 255
    return ExactParagraphRunAtlas(spec, phases)


def _runtime(*atlases):
    return ExactTextConstraintRuntime(atlases, eligible_request_keys=[collision_key(atlas.spec) for atlas in atlases])


def test_unknown_text_never_falls_back_to_a_similar_mask():
    known = _atlas(_spec("A"), {0: [(2, 2)]})
    runtime = _runtime(known)
    result = runtime.constrain_alt_drag(_spec("B"), phase=0, dx=0, dy=0, bounds=TextBounds(0, 0, 8, 6))
    assert result["decision"] == "queue_offline_exact_paragraph_run_calibration"
    assert runtime.collision_mask(_spec("A"), 0)[2, 2]
    with pytest.raises(LookupError, match="not calibrated"):
        runtime.collision_mask(_spec("B"), 0)


def test_alt_drag_rejects_boundary_escape_and_accepts_inside_move():
    spec = _spec(); atlas = _atlas(spec, {0: [(2, 2)], 1: [(2, 2)], 2: [(2, 2)], 3: [(2, 2)]})
    runtime = _runtime(atlas)
    assert runtime.constrain_alt_drag(spec, phase=0, dx=1, dy=0, bounds=TextBounds(0, 0, 4, 6))["decision"] == "accepted"
    result = runtime.constrain_alt_drag(spec, phase=0, dx=2, dy=0, bounds=TextBounds(0, 0, 4, 6))
    assert result["decision"] == "blocked_by_bounds" and result["outside_pixels"] == 1


def test_alt_drag_uses_phase_lattice_for_collision_and_rejects_gaps():
    moving_spec, blocker_spec = _spec("A"), _spec("B")
    moving = _atlas(moving_spec, {0: [(2, 1)], 1: [(2, 2)], 2: [(2, 3)], 3: [(2, 4)]})
    blocker = _atlas(blocker_spec, {0: [(2, 2)], 1: [(2, 2)], 2: [(2, 2)], 3: [(2, 2)]})
    runtime = _runtime(moving, blocker)
    result = runtime.constrain_alt_drag(moving_spec, phase=0, dx=0.25, dy=0, bounds=TextBounds(0, 0, 8, 6), blockers=[(blocker_spec, 0)])
    assert result["decision"] == "blocked_by_collision" and result["moving_phase"] == 1
    assert runtime.constrain_alt_drag(moving_spec, phase=0, dx=0.125, dy=0, bounds=TextBounds(0, 0, 8, 6))["reason"] == "horizontal_drag_outside_phase_lattice"
    assert runtime.constrain_alt_drag(moving_spec, phase=0, dx=0, dy=0.5, bounds=TextBounds(0, 0, 8, 6))["reason"] == "vertical_subpixel_requires_another_exact_profile"
    assert runtime.constrain_alt_drag(moving_spec, phase=4, dx=0, dy=0, bounds=TextBounds(0, 0, 8, 6))["reason"] == "horizontal_phase_is_not_calibrated"


def test_stroked_visual_uses_the_same_zero_stroke_collision_profile():
    base = _atlas(_spec(stroke=0), {0: [(2, 2)], 1: [(2, 2)], 2: [(2, 2)], 3: [(2, 2)]})
    styled = _spec(stroke=1)
    runtime = _runtime(base)
    assert runtime.action_for(styled) == "use_exact_text_mask"
    assert runtime.collision_mask(styled, 0)[2, 2]
    assert runtime.constrain_alt_drag(styled, phase=0, dx=0, dy=0, bounds=TextBounds(0, 0, 8, 6))["decision"] == "accepted"


def test_runtime_rejects_stroked_visual_alpha_as_a_collision_source():
    with pytest.raises(LookupError, match="without Photoshop stroke"):
        _runtime(_atlas(_spec(stroke=1), {0: [], 1: [], 2: [], 3: []}))
