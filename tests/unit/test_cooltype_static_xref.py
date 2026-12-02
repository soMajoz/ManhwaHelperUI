from experiments.cooltype_static_xref import find_ascii_occurrences


def test_find_ascii_occurrences_reports_overlapping_offsets():
    assert find_ascii_occurrences(b"aaaa", "aa") == [0, 1, 2]
