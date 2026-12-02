from application.services.text_form_service import _build_sample_sizes, _calibrate_high_ppi_font_size


def test_auto_form_samples_only_whole_point_sizes():
    sizes = _build_sample_sizes(33.12, 6.0, 80.0)

    assert 33.0 in sizes
    assert all(size.is_integer() for size in sizes)


def test_auto_form_high_ppi_calibration_returns_a_whole_point_size():
    size = _calibrate_high_ppi_font_size(
        "speech", 33.12, None, "text", 72.0, 6.0, 80.0
    )

    assert size == 33.0
