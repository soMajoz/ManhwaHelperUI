import numpy as np

from experiments.cooltype_compat_lab import (
    collision_probe_agreement,
    tiled_collision_probe_agreement,
)


def test_tiled_collision_metric_evaluates_every_glyph_independently():
    reference = np.zeros((20, 40), dtype=bool)
    for tile in range(4):
        reference[5:15, tile * 10 + 2:tile * 10 + 8] = True
    candidate = reference.copy()
    candidate[5:15, 12] = False

    matches, tests = tiled_collision_probe_agreement(reference, candidate, 10)
    perfect_matches, per_tile_tests = collision_probe_agreement(reference[:, :10], reference[:, :10])

    assert perfect_matches == per_tile_tests
    assert tests == per_tile_tests * 4
    assert matches < tests


def test_tiled_collision_metric_rejects_invalid_geometry():
    mask = np.zeros((2, 2), dtype=bool)
    try:
        tiled_collision_probe_agreement(mask, mask, 0)
    except ValueError:
        pass
    else:
        raise AssertionError("zero tile width must be rejected")
