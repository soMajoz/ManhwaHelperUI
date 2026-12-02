import numpy as np
import pytest

from experiments.cooltype_compat_lab import GLYPH_GRID_TEXT
from experiments.gdi_glyph_coverage_probe import unique_phase_tiles


def test_unique_phase_tiles_counts_distinct_tiles_and_rejects_wrong_geometry():
    grid = np.zeros((70 * 2, 80 * len(GLYPH_GRID_TEXT)), dtype=np.uint8)
    grid[70:, :80] = 1
    counts = unique_phase_tiles(grid, phase_count=2)
    assert counts[GLYPH_GRID_TEXT[0]] == 2
    assert all(counts[char] == 1 for char in GLYPH_GRID_TEXT[1:])
    with pytest.raises(ValueError, match="shape"):
        unique_phase_tiles(grid[:-1], phase_count=2)
