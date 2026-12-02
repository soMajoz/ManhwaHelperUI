import numpy as np

from experiments.per_preset_nonlinear_refit import _adapter_features


def test_adapter_features_prefix_each_pixel_with_base_probability():
    rows = [(np.asarray([[1.0, 2.0], [3.0, 4.0]]), None, None, None, None)]
    features = _adapter_features(rows, [np.asarray([0.25, 0.75])])
    assert features.tolist() == [[0.25, 1.0, 2.0], [0.75, 3.0, 4.0]]
