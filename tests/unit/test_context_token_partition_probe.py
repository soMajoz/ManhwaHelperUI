import pytest

from experiments.context_token_partition_probe import partition_bounds


def test_partition_bounds_are_non_overlapping_and_cover_the_canvas():
    assert partition_bounds((20.0, 31.0, 43.0), 100) == (0, 26, 37, 100)
    with pytest.raises(ValueError, match="at least one"):
        partition_bounds((), 100)
