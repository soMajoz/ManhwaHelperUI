from experiments.alt_drag_profile_collision import tighten_from_collision_bounds


def test_collision_bounds_tighten_alt_frame_in_one_direct_calculation():
    result = tighten_from_collision_bounds(10, 100, (5, 31, 80, 51), margin_px=2)
    assert result.height == 22
    assert result.y == 49
    assert result.clipped_by_original_frame is False


def test_collision_bounds_never_expand_original_frame():
    result = tighten_from_collision_bounds(10, 20, (5, 0, 80, 30), margin_px=2)
    assert result.y == 10
    assert result.height == 20
    assert result.clipped_by_original_frame is True
