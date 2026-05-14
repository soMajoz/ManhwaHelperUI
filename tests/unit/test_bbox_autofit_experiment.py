from __future__ import annotations

import numpy as np
import cv2

import tests.experimental_psd_txt_bbox_autofit as bbox_autofit
from tests.experimental_psd_txt_bbox_autofit import (
    bbox_from_local_mask,
    bbox_growth_limits_for_class,
    choose_refined_bbox,
    limit_bbox_growth,
    refine_bbox_in_roi,
    select_mask_for_bbox,
)


def test_bbox_from_local_mask_converts_roi_coordinates_to_absolute() -> None:
    mask = np.zeros((40, 50), dtype=np.uint8)
    mask[7:22, 9:31] = 255

    bbox = bbox_from_local_mask(mask, roi_rect=(100, 200, 50, 40))

    assert bbox == (109, 207, 22, 15)


def test_limit_bbox_growth_clamps_runaway_candidate_expansion() -> None:
    original_bbox = (120, 80, 100, 60)
    candidate_bbox = (40, 10, 260, 190)

    clamped = limit_bbox_growth(
        original_bbox=original_bbox,
        candidate_bbox=candidate_bbox,
        image_size=(600, 800),
        max_side_growth_ratio=0.20,
        min_side_growth_px=12,
        max_side_shrink_ratio=0.10,
    )

    assert clamped == (100, 68, 140, 84)


def test_bbox_growth_limits_for_thought_disallow_outward_growth() -> None:
    limits = bbox_growth_limits_for_class(
        class_name="thought",
        max_side_growth_ratio=0.14,
        min_side_growth_px=8,
        max_side_shrink_ratio=0.08,
    )

    assert limits == (0.0, 0, 0.08)


def test_choose_refined_bbox_falls_back_to_original_when_score_is_too_low() -> None:
    original_bbox = (80, 120, 140, 90)
    candidate_bbox = (70, 110, 165, 112)

    chosen = choose_refined_bbox(
        original_bbox=original_bbox,
        candidate_bbox=candidate_bbox,
        fit_score=0.31,
        min_fit_score=0.45,
    )

    assert chosen == original_bbox


def test_choose_refined_bbox_keeps_clamped_candidate_when_score_is_good() -> None:
    original_bbox = (80, 120, 140, 90)
    candidate_bbox = (65, 108, 172, 118)

    chosen = choose_refined_bbox(
        original_bbox=original_bbox,
        candidate_bbox=candidate_bbox,
        fit_score=0.79,
        min_fit_score=0.45,
        image_size=(500, 500),
        max_side_growth_ratio=0.20,
        min_side_growth_px=10,
        max_side_shrink_ratio=0.08,
    )

    assert chosen == candidate_bbox


def test_choose_refined_bbox_ignores_tiny_one_pixel_adjustments() -> None:
    original_bbox = (48, 17839, 360, 328)
    candidate_bbox = (48, 17839, 361, 329)

    chosen = choose_refined_bbox(
        original_bbox=original_bbox,
        candidate_bbox=candidate_bbox,
        fit_score=0.96,
        min_fit_score=0.45,
        image_size=(20000, 1200),
    )

    assert chosen == original_bbox


def test_select_mask_for_bbox_prefers_inner_fill_for_thought(monkeypatch) -> None:
    outer_mask = np.zeros((80, 80), dtype=np.uint8)
    outer_mask[10:70, 5:75] = 255
    fit_mask = outer_mask.copy()

    inner_mask = np.zeros((80, 80), dtype=np.uint8)
    inner_mask[18:62, 14:66] = 255

    monkeypatch.setattr(
        bbox_autofit,
        "build_fit_source_mask",
        lambda outer_mask, bbox_local, class_name, roi_bgr=None: inner_mask,
    )

    selected_mask, source = select_mask_for_bbox(
        class_name="thought",
        roi_bgr=np.zeros((80, 80, 3), dtype=np.uint8),
        outer_mask=outer_mask,
        fit_mask=fit_mask,
        bbox_local=(5, 10, 70, 60),
        fit_score=0.62,
        min_fit_score=0.58,
    )

    assert source == "inner"
    assert bbox_from_local_mask(selected_mask, roi_rect=(100, 200, 80, 80)) == (114, 218, 52, 44)


def test_refine_bbox_in_roi_expands_square_to_outline() -> None:
    roi = np.full((120, 160, 3), 235, dtype=np.uint8)
    cv2.rectangle(roi, (24, 18), (136, 102), (255, 255, 255), thickness=-1)
    cv2.rectangle(roi, (20, 14), (140, 106), (0, 0, 0), thickness=4)

    bbox, mode = refine_bbox_in_roi(
        roi_bgr=roi,
        bbox_local=(28, 22, 104, 76),
        class_name="square",
    )

    assert mode == "square_line_snap"
    assert bbox == (18, 12, 125, 97)


def test_refine_bbox_in_roi_square_ignores_adjacent_panel_lines() -> None:
    roi = np.full((150, 240, 3), 245, dtype=np.uint8)
    cv2.rectangle(roi, (55, 32), (184, 108), (255, 255, 255), thickness=-1)
    cv2.rectangle(roi, (52, 29), (187, 111), (0, 0, 0), thickness=5)
    cv2.line(roi, (0, 18), (239, 18), (0, 0, 0), thickness=5)
    cv2.line(roi, (196, 0), (196, 149), (0, 0, 0), thickness=7)

    bbox, mode = refine_bbox_in_roi(
        roi_bgr=roi,
        bbox_local=(60, 36, 116, 66),
        class_name="square",
    )

    assert mode == "square_line_snap"
    assert bbox == (49, 26, 142, 88)


def test_refine_bbox_in_roi_square_keeps_original_when_lines_are_ambiguous() -> None:
    roi = np.full((130, 220, 3), 245, dtype=np.uint8)
    cv2.rectangle(roi, (58, 34), (178, 94), (255, 255, 255), thickness=-1)
    cv2.line(roi, (56, 32), (180, 32), (0, 0, 0), thickness=4)
    cv2.line(roi, (56, 96), (180, 96), (0, 0, 0), thickness=4)
    cv2.line(roi, (182, 32), (182, 96), (0, 0, 0), thickness=4)
    cv2.line(roi, (30, 0), (30, 129), (0, 0, 0), thickness=6)

    bbox, mode = refine_bbox_in_roi(
        roi_bgr=roi,
        bbox_local=(60, 36, 116, 56),
        class_name="square",
    )

    assert mode == "square_no_snap"
    assert bbox == (60, 36, 116, 56)


def test_refine_bbox_in_roi_expands_speech_to_ellipse_outline() -> None:
    roi = np.full((160, 200, 3), 232, dtype=np.uint8)
    cv2.ellipse(roi, (100, 80), (72, 52), 0, 0, 360, (255, 255, 255), thickness=-1)
    cv2.ellipse(roi, (100, 80), (78, 58), 0, 0, 360, (0, 0, 0), thickness=4)

    bbox, mode = refine_bbox_in_roi(
        roi_bgr=roi,
        bbox_local=(24, 24, 152, 112),
        class_name="speech",
    )

    assert mode == "speech_body_profile"
    assert bbox == (20, 20, 161, 121)


def test_refine_bbox_in_roi_speech_ignores_nearby_panel_border() -> None:
    roi = np.full((180, 240, 3), 240, dtype=np.uint8)
    cv2.line(roi, (0, 18), (239, 18), (0, 0, 0), thickness=7)
    cv2.line(roi, (28, 0), (28, 179), (0, 0, 0), thickness=7)
    cv2.ellipse(roi, (132, 90), (70, 48), 0, 0, 360, (255, 255, 255), thickness=-1)
    cv2.ellipse(roi, (132, 90), (76, 54), 0, 0, 360, (0, 0, 0), thickness=4)

    bbox, mode = refine_bbox_in_roi(
        roi_bgr=roi,
        bbox_local=(68, 48, 128, 82),
        class_name="speech",
    )

    assert mode == "speech_body_profile"
    assert bbox == (54, 34, 157, 113)


def test_refine_bbox_in_roi_for_speech_ignores_tail_protrusion() -> None:
    roi = np.full((180, 220, 3), 240, dtype=np.uint8)
    cv2.ellipse(roi, (110, 78), (72, 50), 0, 0, 360, (255, 255, 255), thickness=-1)
    cv2.ellipse(roi, (110, 78), (78, 56), 0, 0, 360, (0, 0, 0), thickness=4)
    tail = np.array([[104, 130], [122, 130], [109, 168]], dtype=np.int32)
    cv2.fillPoly(roi, [tail], (255, 255, 255))
    cv2.polylines(roi, [tail], isClosed=True, color=(0, 0, 0), thickness=4)

    bbox, mode = refine_bbox_in_roi(
        roi_bgr=roi,
        bbox_local=(42, 28, 136, 96),
        class_name="speech",
    )

    assert mode == "speech_body_profile"
    assert bbox == (30, 20, 161, 115)


def test_refine_bbox_in_roi_speech_keeps_original_for_soft_bubble_without_dark_outline() -> None:
    roi = np.full((180, 220, 3), (190, 160, 130), dtype=np.uint8)
    cv2.ellipse(roi, (110, 90), (78, 58), 0, 0, 360, (245, 250, 250), thickness=-1)
    cv2.ellipse(roi, (110, 90), (86, 66), 0, 0, 360, (210, 245, 255), thickness=10)

    bbox, mode = refine_bbox_in_roi(
        roi_bgr=roi,
        bbox_local=(52, 45, 116, 90),
        class_name="speech",
    )

    assert mode == "speech_no_snap"
    assert bbox == (52, 45, 116, 90)


def test_refine_bbox_in_roi_keeps_thought_inside_spikes() -> None:
    roi = np.full((180, 220, 3), 235, dtype=np.uint8)
    cv2.ellipse(roi, (110, 90), (72, 50), 0, 0, 360, (255, 255, 255), thickness=-1)
    cv2.ellipse(roi, (110, 90), (80, 58), 0, 0, 360, (0, 0, 0), thickness=4)
    for x in range(34, 187, 12):
        cv2.line(roi, (x, 25), (x + 4, 8), (0, 0, 0), thickness=2)
        cv2.line(roi, (x, 155), (x + 4, 172), (0, 0, 0), thickness=2)

    bbox, mode = refine_bbox_in_roi(
        roi_bgr=roi,
        bbox_local=(36, 36, 148, 108),
        class_name="thought",
    )

    assert mode == "thought_inner_profile"
    assert bbox == (37, 38, 147, 105)
