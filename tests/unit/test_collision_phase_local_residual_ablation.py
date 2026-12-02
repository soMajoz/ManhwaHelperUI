import numpy as np

from experiments.collision_phase_local_residual_ablation import (
    apply_phase_local_filter,
    candidate_distance_features,
    route_band,
    runtime_route_features,
)


def test_candidate_distance_features_are_derived_from_candidate_only():
    candidate = np.array([[False, True, False]], dtype=bool)
    coords = np.array([[0, 0], [0, 1], [0, 2]])
    geometry = candidate_distance_features(candidate, coords)
    assert geometry[:, 0].tolist() == [0.0, 1.0, 0.0]
    assert geometry[1, 1] > 0
    assert geometry[0, 2] > 0


def test_runtime_features_extend_base_features_without_target_mask():
    features = np.array([[1.0, 2.0]], dtype=np.float32)
    probability = np.array([0.9], dtype=np.float32)
    candidate = np.array([[True]], dtype=bool)
    coords = np.array([[0, 0]])
    result = runtime_route_features(features, probability, 0.8, candidate, coords)
    assert result.shape == (1, 9)
    assert np.isclose(result[0, 2], 0.9)
    assert np.isclose(result[0, 3], 0.1)


def test_phase_local_filter_does_not_edit_outside_runtime_band():
    candidate = np.array([[False, True, False, False]], dtype=bool)
    coords = np.array([[0, 0], [0, 1], [0, 2], [0, 3]])
    item = {
        "candidate": candidate,
        "coords": coords,
        "target": candidate.copy(),
        "baseline": candidate.copy(),
    }
    assert route_band(candidate, coords, 1.05).tolist() == [True, True, True, False]
    _, corrected, _ = apply_phase_local_filter(
        item,
        add_probability=np.array([1.0, 0.0, 1.0, 1.0]),
        remove_probability=np.zeros(4),
        width=1.05,
        add_threshold=0.9,
        remove_threshold=1.01,
    )
    assert corrected.tolist() == [[True, True, True, False]]
