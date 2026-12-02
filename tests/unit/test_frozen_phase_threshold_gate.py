import numpy as np
import pytest

from experiments.frozen_phase_threshold_gate import evaluate_frozen


def test_frozen_gate_requires_all_64_thresholds():
    mask = np.zeros((70 * 64, 80), dtype=np.uint8)
    with pytest.raises(ValueError):
        evaluate_frozen(mask, mask, [1] * 63)


def test_frozen_gate_is_exact_for_identical_masks():
    mask = np.zeros((70 * 64, 80), dtype=np.uint8)
    mask[:, 20:30] = 255
    result = evaluate_frozen(mask, mask, [1] * 64)
    assert result["collision_agreement"] == 1.0
    assert result["probe_mismatches"] == 0
