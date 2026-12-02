import pytest

from experiments.paragraph_line_composition_probe import isolated_lines, run_against_atlas, run_anchored_line_reuse


def test_isolated_lines_preserve_hard_return_geometry():
    assert isolated_lines("AB\rCD\rEF") == ("AB\r\r", "\rCD\r", "\r\rEF")
    assert isolated_lines("AB\nCD") == ("AB\r", "\rCD")


def test_multiphase_probe_requires_fifteen_distinct_phases(tmp_path):
    with pytest.raises(ValueError, match="15 distinct"):
        run_against_atlas(tmp_path / "spec.json", tmp_path / "atlas.json", tmp_path, phases=tuple(range(14)))
    with pytest.raises(ValueError, match="15 distinct"):
        run_anchored_line_reuse(tmp_path / "spec.json", tmp_path, tmp_path, source_line_index=0, phases=tuple(range(14)))
