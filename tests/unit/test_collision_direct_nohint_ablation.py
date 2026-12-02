import numpy as np

from experiments.collision_direct_nohint_ablation import _rows


def test_rows_splits_a_grid_into_independent_glyph_tiles():
    reference = np.zeros((140, 160), dtype=np.uint8)
    local = reference.copy()
    reference[1, 1] = 255
    assert len(_rows(reference, local)) == 4
    assert _rows(reference, local)[0][0].shape == (70, 80)
