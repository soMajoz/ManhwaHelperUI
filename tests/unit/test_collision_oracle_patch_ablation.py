import numpy as np

from experiments.collision_oracle_patch_ablation import patch_missing_pixels, patch_residual_pixels


def test_patch_missing_pixels_adds_only_allowed_missing_pixels():
    target = np.zeros((5, 5), dtype=bool)
    target[2, 2] = True
    prediction = np.zeros((5, 5), dtype=bool)
    baseline = np.zeros((5, 5), dtype=bool)

    patched = patch_missing_pixels([(target, prediction, baseline)])

    assert patched[0][1][2, 2]


def test_patch_missing_pixels_respects_allowed_classes():
    target = np.zeros((5, 5), dtype=bool)
    target[2, 2] = True
    prediction = np.zeros((5, 5), dtype=bool)
    baseline = np.zeros((5, 5), dtype=bool)

    patched = patch_missing_pixels(
        [(target, prediction, baseline)],
        allowed_classes={"mixed_edge_filter"},
    )

    assert not patched[0][1][2, 2]


def test_patch_residual_pixels_can_remove_extra_pixels():
    target = np.zeros((5, 5), dtype=bool)
    prediction = np.zeros((5, 5), dtype=bool)
    prediction[1, 1] = True
    baseline = np.zeros((5, 5), dtype=bool)

    patched = patch_residual_pixels(
        [(target, prediction, baseline)],
        add_missing=False,
        remove_extra=True,
    )

    assert not patched[0][1][1, 1]


def test_patch_residual_pixels_can_apply_full_oracle_patch():
    target = np.zeros((5, 5), dtype=bool)
    target[2, 2] = True
    prediction = np.zeros((5, 5), dtype=bool)
    prediction[1, 1] = True
    baseline = np.zeros((5, 5), dtype=bool)

    patched = patch_residual_pixels(
        [(target, prediction, baseline)],
        add_missing=True,
        remove_extra=True,
    )

    assert patched[0][1][2, 2]
    assert not patched[0][1][1, 1]
