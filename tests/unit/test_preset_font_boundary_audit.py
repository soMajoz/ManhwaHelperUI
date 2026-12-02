import numpy as np

from experiments.preset_font_boundary_audit import _write_visual_comparison, classify_binary_difference


def test_boundary_audit_separates_edge_and_interior_differences():
    reference = np.zeros((9, 9), dtype=bool)
    reference[2:7, 2:7] = True
    local = reference.copy()
    local[1, 4] = True  # one pixel outside the glyph edge
    local[4, 4] = False  # an interior hole

    result = classify_binary_difference(reference, local)

    assert result["mismatch_pixels"] == 2
    assert result["edge_mismatch_pixels"] == 1
    assert result["core_mismatch_pixels"] == 1
    assert result["mutual_support_within_1px"] is True


def test_boundary_audit_rejects_a_two_pixel_support_gap():
    reference = np.zeros((9, 9), dtype=bool)
    local = np.zeros((9, 9), dtype=bool)
    reference[4, 1] = True
    local[4, 4] = True

    result = classify_binary_difference(reference, local)

    assert result["mutual_support_within_1px"] is False
    assert result["reference_outside_local_1px_pixels"] == 1
    assert result["local_outside_reference_1px_pixels"] == 1


def test_visual_comparison_has_three_same_sized_panes(tmp_path):
    reference = np.array([[False, True], [True, True]])
    local = np.array([[True, True], [True, False]])
    output = tmp_path / "comparison.png"

    _write_visual_comparison(reference, local, output)

    from PIL import Image
    assert Image.open(output).size == (6, 2)
