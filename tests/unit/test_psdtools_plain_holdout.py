from __future__ import annotations

import numpy as np
from PIL import Image

from training.text_effect_segmentation import prepare_psdtools_plain_holdout
from training.text_effect_segmentation.labels import IGNORE, TEXT


def test_plain_holdout_mask_keeps_core_text_and_ignores_uncertain_antialiasing() -> None:
    alpha = np.zeros((32, 32), np.uint8)
    alpha[15, 15] = 255
    alpha[15, 16] = 10
    record = {"bbox": [96, 96, 128, 128], "frame": None}

    mask = prepare_psdtools_plain_holdout.plain_layer_mask(
        alpha, record, threshold=20, local_radius=3,
    )

    assert mask[15, 15] == TEXT
    assert mask[15, 16] == IGNORE
    assert mask[15, 14] == 0
    assert mask[0, 0] == IGNORE


def test_layer_alpha_is_placed_in_page_crop_coordinates() -> None:
    source = np.array([[20, 40], [60, 80]], np.uint8)

    placed = prepare_psdtools_plain_holdout.place_alpha(
        source,
        layer_bbox=(10, 20, 12, 22),
        viewport=(9, 19, 13, 23),
    )

    expected = np.zeros((4, 4), np.uint8)
    expected[1:3, 1:3] = source
    assert np.array_equal(placed, expected)


def test_console_safe_escapes_korean_filename_for_cp1251_terminal() -> None:
    value = prepare_psdtools_plain_holdout.console_safe("던견.psd", "cp1251")

    value.encode("cp1251")
    assert "\\u" in value


def test_full_canvas_preview_is_cropped_to_requested_page_viewport() -> None:
    full = np.arange(8 * 10, dtype=np.uint8).reshape(8, 10)
    preview = Image.fromarray(full)

    cropped = prepare_psdtools_plain_holdout.crop_composite_to_viewport(
        preview,
        viewport=(2, 3, 6, 7),
        canvas_size=(10, 8),
    )

    assert cropped.size == (4, 4)
    assert np.array_equal(np.asarray(cropped), full[3:7, 2:6])
