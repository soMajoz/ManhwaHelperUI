from experiments.per_preset_refit_hypothesis import CASES, Case, _partition


def test_protocol_has_fifteen_cases_across_distinct_font_faces():
    assert len(CASES) >= 15
    assert len({case.font_name for case in CASES}) >= 14


def test_phase_partitions_are_disjoint_and_nonempty():
    sparse_rows = list(range(16 * 8))
    sparse_calibration, sparse_holdout = _partition(sparse_rows, Case("x", "x", "x", "sparse", "strong"))
    assert len(sparse_calibration) == len(sparse_holdout) == 64
    assert set(sparse_calibration).isdisjoint(sparse_holdout)
    full_rows = list(range(64 * 4))
    full_calibration, full_holdout = _partition(full_rows, Case("x", "x", "x", "full", "smooth"))
    assert len(full_calibration) == 64
    assert len(full_holdout) == 192
    assert set(full_calibration).isdisjoint(full_holdout)
