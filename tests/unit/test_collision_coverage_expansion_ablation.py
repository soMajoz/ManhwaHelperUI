import numpy as np

from experiments.collision_coverage_expansion_ablation import apply_expansion_route, expand_mask, glyph_for_tile
from experiments.cooltype_compat_lab import GLYPH_GRID_TEXT, SPARSE_GLYPH_GRID_TEXT


def test_expand_mask_adds_requested_neighbors_only():
    mask = np.zeros((5, 5), dtype=bool)
    mask[2, 2] = True

    expanded = expand_mask(mask, left=1, bottom=1)

    assert expanded[2, 1]
    assert expanded[3, 2]
    assert expanded[2, 2]
    assert not expanded[1, 2]
    assert not expanded[2, 3]


def test_glyph_for_tile_respects_sparse_atlas():
    assert glyph_for_tile(0, sparse=False) == GLYPH_GRID_TEXT[0]
    assert glyph_for_tile(4, sparse=True) == SPARSE_GLYPH_GRID_TEXT[4]


def test_apply_expansion_route_changes_only_matching_glyph_tiles():
    target = np.zeros((5, 5), dtype=bool)
    prediction = np.zeros((5, 5), dtype=bool)
    prediction[2, 2] = True
    baseline = np.zeros((5, 5), dtype=bool)
    rows = [(target, prediction, baseline), (target, prediction, baseline)]
    route = {GLYPH_GRID_TEXT[0]: {"left": 1}}

    expanded = apply_expansion_route(rows, route, sparse=False)

    assert expanded[0][1][2, 1]
    assert not expanded[1][1][2, 1]
