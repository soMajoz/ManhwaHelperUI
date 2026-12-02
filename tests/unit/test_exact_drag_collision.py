import numpy as np
import pytest

from experiments.exact_drag_collision import phase_aware_drag_collision, translate_mask
from experiments.exact_paragraph_run_atlas import ExactParagraphRunAtlas, ExactParagraphRunSpec
from experiments.local_cooltype_api import FontFaceIdentity
from utils.font_registry import get_font_path


def test_integer_drag_collision_mask_translation_clips_at_canvas_edges():
    mask = np.zeros((4, 5), dtype=bool); mask[1, 1] = True; mask[2, 4] = True
    moved = translate_mask(mask, dx=2, dy=1)
    assert moved[2, 3]
    assert not moved[3, 4]  # original right-edge pixel is clipped
    assert int(moved.sum()) == 1


def test_subpixel_drag_is_fail_closed():
    with pytest.raises(LookupError, match="Subpixel|subpixel"):
        translate_mask(np.zeros((2, 2), dtype=bool), dx=0.5, dy=0)


def test_phase_aware_drag_uses_another_calibrated_phase_and_rejects_gaps():
    spec = ExactParagraphRunSpec(FontFaceIdentity.from_file(get_font_path("ArialMT")), "smooth", 20, 72, "A", 4, 4, 0, 0, 4, 4, 24, "left", phase_count=4)
    phases = {index: np.zeros((4, 4), dtype=np.uint8) for index in range(4)}
    phases[1][1, 1] = 255; phases[2][1, 1] = 255
    atlas = ExactParagraphRunAtlas(spec, phases)
    result = phase_aware_drag_collision(atlas, phase=1, dx=0.25, dy=0)
    assert result["moving_phase"] == 2 and result["integer_dx"] == 0 and result["collides"]
    phases[3][1, 2] = 255; phases[0][1, 1] = 255
    carry_atlas = ExactParagraphRunAtlas(spec, phases)
    carry = phase_aware_drag_collision(carry_atlas, phase=3, dx=0.25, dy=0)
    assert carry["moving_phase"] == 0 and carry["integer_dx"] == 1 and carry["collides"]
    with pytest.raises(LookupError, match="phase lattice"):
        phase_aware_drag_collision(atlas, phase=1, dx=0.1, dy=0)
    with pytest.raises(LookupError, match="vertical subpixel"):
        phase_aware_drag_collision(atlas, phase=1, dx=0, dy=0.5)
