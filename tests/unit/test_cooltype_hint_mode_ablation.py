import numpy as np

from experiments.cooltype_hint_mode_ablation import _score


def test_hint_ablation_score_detects_a_missing_pixel():
    reference = np.zeros((8, 80), dtype=np.uint8)
    reference[2:6, 20:24] = 255
    candidate = reference.copy()
    candidate[2, 20] = 0
    assert _score(reference, candidate)["binary_iou"] < 1.0
