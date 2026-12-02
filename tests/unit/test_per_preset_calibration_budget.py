from experiments.per_preset_calibration_budget import _partition_75
from experiments.per_preset_refit_hypothesis import Case


def test_75_percent_partition_keeps_every_fourth_phase_as_holdout():
    sparse_calibration, sparse_holdout = _partition_75(list(range(16 * 8)), Case("x", "x", "x", "sparse", "strong"))
    assert len(sparse_calibration) == 96
    assert len(sparse_holdout) == 32
    full_calibration, full_holdout = _partition_75(list(range(64 * 4)), Case("x", "x", "x", "full", "smooth"))
    assert len(full_calibration) == 192
    assert len(full_holdout) == 64
    assert set(full_calibration).isdisjoint(full_holdout)
