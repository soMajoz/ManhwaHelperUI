import numpy as np

from tests.experimental_sam_text_segmentation_preview import (
    collect_allowed_components,
    normalize_hisam_mask,
    recover_small_punctuation,
    restrict_mask_to_box,
    split_style_ring,
)


def test_collect_allowed_components_rejects_roi_border_strokes():
    mask = np.zeros((24, 24), dtype=np.uint8)
    mask[8:14, 8:14] = 255
    mask[:, 21:23] = 255

    text_seed = np.zeros_like(mask)
    text_seed[8:14, 8:14] = 255

    filtered = collect_allowed_components(mask, text_seed, reject_border=True)

    assert filtered[10, 10] == 255
    assert np.count_nonzero(filtered[:, 21:23]) == 0


def test_recover_small_punctuation_adds_nearby_tiny_text_colored_marks_only():
    image = np.full((32, 32, 3), 245, dtype=np.uint8)
    image[12:20, 10:18] = (20, 20, 20)
    image[23:25, 18:20] = (20, 20, 20)
    image[2:4, 2:4] = (20, 20, 20)

    text_mask = np.zeros((32, 32), dtype=np.uint8)
    text_mask[12:20, 10:18] = 255

    bubble_mask = np.full((32, 32), 255, dtype=np.uint8)
    recovered = recover_small_punctuation(image, text_mask, bubble_mask)

    assert recovered[23, 18] == 255
    assert recovered[2, 2] == 0


def test_split_style_ring_keeps_close_outline_but_not_far_background():
    image = np.zeros((40, 40, 3), dtype=np.uint8)
    image[:, :] = (20, 20, 20)
    image[15:25, 15:25] = (230, 230, 230)
    image[13:27, 13:27] = (240, 240, 120)
    image[15:25, 15:25] = (230, 230, 230)

    text_mask = np.zeros((40, 40), dtype=np.uint8)
    text_mask[15:25, 15:25] = 255
    bubble_mask = np.full((40, 40), 255, dtype=np.uint8)

    stroke_mask, glow_mask = split_style_ring(image, text_mask, bubble_mask)

    assert stroke_mask[14, 20] == 255 or glow_mask[14, 20] == 255
    assert stroke_mask[3, 3] == 0
    assert glow_mask[3, 3] == 0


def test_normalize_hisam_mask_thresholds_logits_and_binary_masks():
    logits = np.array([[-1.0, 0.2], [0.0, 3.0]], dtype=np.float32)
    mask = normalize_hisam_mask(logits, threshold=0.0)

    assert mask.dtype == np.uint8
    assert mask.tolist() == [[0, 255], [0, 255]]

    binary = normalize_hisam_mask(np.array([[False, True]], dtype=bool))
    assert binary.tolist() == [[0, 255]]


def test_restrict_mask_to_box_clears_outside_area_with_padding():
    mask = np.ones((8, 8), dtype=np.uint8) * 255
    restricted = restrict_mask_to_box(mask, (2, 2, 3, 3), pad=1)

    assert restricted[0, 0] == 0
    assert restricted[1, 1] == 255
    assert restricted[5, 5] == 255
    assert restricted[6, 6] == 0
