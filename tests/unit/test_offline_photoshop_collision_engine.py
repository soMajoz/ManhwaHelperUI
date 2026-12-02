import numpy as np

from experiments.offline_photoshop_collision_engine import (
    OfflinePhotoshopCollisionEngine,
    ProfiledPhaseAwareGlyphRenderer,
    PhotoshopCalibration,
    _mask_bounds,
    fit_calibration,
)
from core.typesetting.style import TypesetTextStyle


def test_profile_fit_uses_robust_medians():
    profile = fit_calibration([
        {"local_bounds": [0, 0, 100, 50], "photoshop_bounds": [2, 3, 102, 53]},
        {"local_bounds": [10, 10, 110, 60], "photoshop_bounds": [12, 13, 112, 63]},
        {"local_bounds": [0, 0, 100, 50], "photoshop_bounds": [80, 90, 180, 140]},
    ])
    assert profile.offset_x_px == 2
    assert profile.offset_y_px == 3
    assert profile.sample_count == 3


def test_mask_bounds_are_exclusive():
    mask = np.zeros((8, 9), dtype=bool)
    mask[2:5, 3:7] = True
    assert _mask_bounds(mask) == (3, 2, 7, 5)


def test_engine_has_no_photoshop_connection_api():
    engine = OfflinePhotoshopCollisionEngine(PhotoshopCalibration())
    assert not hasattr(engine, "run_in_photoshop")
    assert not hasattr(engine, "connect")


def test_profiled_renderer_requires_all_64_phases():
    import pytest

    with pytest.raises(ValueError, match="64"):
        ProfiledPhaseAwareGlyphRenderer("unused.ttf", TypesetTextStyle(), 72, phase_filters=[])
