import numpy as np

from experiments.collision_boundary_filter_ablation import action_domain, apply_boundary_filter, correction_features


def test_action_domain_only_allows_probabilities_near_boundary():
    probability = np.array([0.8, 0.91, 0.94, 0.99])

    assert action_domain(probability, 0.94, 0.03).tolist() == [False, True, True, False]


def test_correction_features_include_base_confidence_and_distance():
    features = np.array([[1.0, 2.0], [3.0, 4.0]])
    result = correction_features(features, np.array([0.8, 0.95]), 0.9)

    assert result.shape == (2, 5)
    assert result[:, -2].tolist() == [-0.09999999999999998, 0.04999999999999993]
    assert result[:, -1].tolist() == [0.09999999999999998, 0.04999999999999993]


def test_boundary_filter_never_changes_pixels_outside_action_band():
    item = {
        "candidate": np.array([[False, True], [False, False]]),
        "coords": np.array([[0, 0], [0, 1], [1, 0], [1, 1]]),
        "base_probability": np.array([0.2, 0.95, 0.9, 0.99]),
        "target": np.zeros((2, 2), dtype=bool),
        "baseline": np.zeros((2, 2), dtype=bool),
    }
    target, candidate, _ = apply_boundary_filter(
        item,
        np.array([1.0, 0.0, 1.0, 1.0]),
        np.array([0.0, 1.0, 0.0, 1.0]),
        base_threshold=0.94,
        margin=0.02,
        add_threshold=0.5,
        remove_threshold=0.5,
    )

    assert not target.any()
    assert not candidate.any()  # only in-band existing candidate was removed
