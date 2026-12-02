import numpy as np

from experiments.collision_outline_feature_ablation import FEATURE_SCHEMA, _polygon_area, _polygon_perimeter


def test_outline_polygon_helpers_are_geometry_sensitive():
    triangle = np.asarray([[0, 0], [4, 0], [0, 3]], dtype=np.int16)
    assert _polygon_area(triangle) == 6.0
    assert _polygon_area(triangle[::-1]) == -6.0
    assert _polygon_perimeter(triangle) == 12.0
    assert len(FEATURE_SCHEMA) == 16
