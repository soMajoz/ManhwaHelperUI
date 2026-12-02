import numpy as np

from experiments.collision_global_topology_ablation import topology_features


def test_topology_features_are_runtime_mask_only_and_stable_for_multiple_components() -> None:
    mask = np.zeros((9, 11), dtype=bool)
    mask[2:5, 1:4] = True
    mask[5:7, 7:9] = True
    coords = np.asarray([[0, 0], [2, 1], [3, 2], [6, 8], [8, 10]], dtype=np.int32)

    first = topology_features(mask, coords)
    second = topology_features(mask.copy(), coords.copy())

    assert first.shape == (len(coords), 17)
    assert np.array_equal(first, second)
    assert np.isfinite(first).all()
    # The two ink coordinates belong to different full-mask components.
    assert first[1, 10] != first[3, 10]


def test_topology_features_fail_closed_to_zero_for_empty_runtime_mask() -> None:
    features = topology_features(np.zeros((4, 5), dtype=bool), np.asarray([[0, 0], [3, 4]], dtype=np.int32))

    assert features.shape == (2, 17)
    assert not features.any()
