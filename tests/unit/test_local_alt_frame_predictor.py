import pytest

from experiments.local_alt_frame_predictor import (
    features,
    font_inset_ratio,
    font_metrics,
    predict_min_height,
    reference_cap_height,
    require_parity,
    split_case_id,
)
from experiments.photoshop_alt_frame_custom_leading_probe import analyze
from experiments.photoshop_alt_frame_transform_probe import analyze as analyze_transforms
from experiments.photoshop_alt_frame_multiline_probe import analyze as analyze_multiline
from experiments.photoshop_alt_frame_aa_probe import analyze as analyze_aa
from experiments.photoshop_alt_frame_baseline_probe import analyze as analyze_baseline
from experiments.photoshop_alt_frame_effects_probe import analyze as analyze_effects
from experiments.photoshop_alt_frame_dpi_probe import analyze as analyze_dpi
from experiments.local_photoshop_line_breaker import greedy_line_count_from_atoms, local_line_count, predict_wrapped_frame
from core.typesetting.shaper import Atom


def test_case_id_preserves_postscript_name_with_underscores():
    assert split_case_id("2v_CCWildWordsRoman_30_2") == ("2v_CCWildWordsRoman", 30.0, 2)


def test_descender_content_does_not_change_frame_features():
    # Cases 1 and 2 have the same two-line layout; case 2 contains descenders.
    assert features("ArialMT_30_1") == features("ArialMT_30_2")


def test_reads_normalized_opentype_metrics_locally():
    metrics = font_metrics("ArialMT")
    assert len(metrics) == 12
    assert all(0.0 <= value < 2.0 for value in metrics)


def test_runtime_prediction_uses_leading_for_each_additional_line():
    coefficients = [0.0, 0.0, 0.0, 0.0, 0.75]
    one = predict_min_height("ArialMT", 30.0, 36.0, 1, coefficients)
    two = predict_min_height("ArialMT", 30.0, 36.0, 2, coefficients)
    assert two - one == 36.0


def test_failed_holdout_gate_blocks_integration():
    with pytest.raises(RuntimeError, match="parity gate failed"):
        require_parity({"parity_gate": {"passed": False, "required_max_error_px": 1.0}})


def test_custom_leading_analysis_removes_each_interline_step():
    rows = [
        {"font": "Test", "minH": 34.0, "leading": 12.0, "lineCount": 2},
        {"font": "Test", "minH": 46.0, "leading": 24.0, "lineCount": 2},
    ]
    assert analyze(rows)["passed"] is True


def test_legacy_font_without_cap_height_uses_outline_fallback():
    assert font_metrics("FranklinGothic-Book")[9] == 0
    assert font_inset_ratio("FranklinGothic-Book", [99, 99, 99, 99, 99]) == reference_cap_height(
        "FranklinGothic-Book"
    )


def test_transform_rules_ignore_scale_and_italic_and_measure_bold():
    rows = [
        {"id": "Test_normal", "font": "Test", "fontSize": 30.0, "minH": 20.0, "verticalScale": 100.0, "fauxBold": False, "fauxItalic": False},
        {"id": "Test_v80", "font": "Test", "fontSize": 30.0, "minH": 20.0, "verticalScale": 80.0, "fauxBold": False, "fauxItalic": False},
        {"id": "Test_fauxItalic", "font": "Test", "fontSize": 30.0, "minH": 20.0, "verticalScale": 100.0, "fauxBold": False, "fauxItalic": True},
        {"id": "Test_fauxBold", "font": "Test", "fontSize": 30.0, "minH": 20.390625, "verticalScale": 100.0, "fauxBold": True, "fauxItalic": False},
    ]
    assert analyze_transforms(rows)["passed"] is True


def test_multiline_height_does_not_accumulate_error():
    rows = [
        {"font": "Test", "minH": 20.0, "leading": 12.5, "lineCount": 1},
        {"font": "Test", "minH": 45.0, "leading": 12.5, "lineCount": 3},
        {"font": "Test", "minH": 70.0, "leading": 12.5, "lineCount": 5},
    ]
    assert analyze_multiline(rows)["passed"] is True


def test_greedy_line_breaker_wraps_at_last_space():
    atoms = [
        Atom(advance_px=6), Atom(advance_px=2, is_space=True),
        Atom(advance_px=6), Atom(advance_px=2, is_space=True), Atom(advance_px=6),
    ]
    assert greedy_line_count_from_atoms(atoms, 10) == 3


def test_local_line_count_preserves_empty_hard_break_lines():
    # Exercise paragraph splitting without requiring another Photoshop call.
    from experiments.local_alt_frame_predictor import font_index
    from core.typesetting.style import TypesetTextStyle
    path, _ = font_index()["ArialMT"]
    style = TypesetTextStyle(font_path=str(path), font_size_pt=12, hyphenation_enabled=False)
    assert local_line_count("A\r\rB", str(path), style, 1000, dpi=72) == 3


def test_combined_wrapped_frame_api_returns_height_for_its_line_count():
    result = predict_wrapped_frame(
        "A A A", "ArialMT", 30.0, 36.0, 30.0,
        coefficients=[0.0, 0.0, 0.0, 0.0, 0.75],
    )
    assert result.line_count >= 2
    assert result.height_px == 22.5 + 36.0 * (result.line_count - 1)


def test_aa_profiles_do_not_change_logical_frame():
    rows = [
        {"font": "Test", "profile": profile, "minH": 20.0}
        for profile in ("smooth", "sharp", "crisp", "strong")
    ]
    assert analyze_aa(rows)["passed"] is True


def test_baseline_shift_does_not_change_logical_frame():
    rows = [
        {"font": "Test", "baselineShift": shift, "minH": 20.0}
        for shift in (-10.0, 0.0, 10.0)
    ]
    assert analyze_baseline(rows)["passed"] is True


def test_layer_stroke_does_not_change_logical_frame():
    rows = [{"font": "Test", "strokePx": 8.0, "minH": 20.0}]
    assert analyze_effects(rows, {"Test": 20.0})["passed"] is True


def test_dpi_scales_ink_but_not_text_space_frame_geometry():
    rows = [
        {"dpi": dpi, "lineCount": lines, "minH": 20.0 + 22.0 * (lines - 1), "leadingPt": 22.0}
        for dpi in (72.0, 144.0) for lines in (1, 2)
    ]
    assert analyze_dpi(rows)["passed"] is True
