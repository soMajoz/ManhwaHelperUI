import numpy as np

from experiments.collision_dual_filter_ablation import apply_dual_filter_to_tile, residual_labels


def test_residual_labels_separate_add_and_remove_pixels():
    target = np.zeros((3, 3), dtype=bool)
    target[1, 1] = True
    base = np.zeros((3, 3), dtype=bool)
    base[0, 0] = True
    coords = np.array([[0, 0], [1, 1], [2, 2]])

    add, remove = residual_labels(target, base, coords)

    assert add.tolist() == [False, True, False]
    assert remove.tolist() == [True, False, False]


def test_apply_dual_filter_to_tile_adds_and_removes_by_probability():
    base = np.zeros((3, 3), dtype=bool)
    base[0, 0] = True
    coords = np.array([[0, 0], [1, 1], [2, 2]])
    add_probability = np.array([0.1, 0.9, 0.2])
    remove_probability = np.array([0.8, 0.1, 0.1])

    candidate = apply_dual_filter_to_tile(
        base,
        coords,
        add_probability,
        remove_probability,
        add_threshold=0.5,
        remove_threshold=0.5,
    )

    assert candidate[1, 1]
    assert not candidate[0, 0]
    assert not candidate[2, 2]
