from __future__ import annotations

from training.text_effect_segmentation import compare_production


def test_mean_foreground_iou_ignores_classes_absent_from_ground_truth() -> None:
    metrics = {
        "text": {"iou": 0.8},
        "outline": {"iou": None},
        "glow": {"iou": None},
    }

    assert compare_production.mean_available_iou(
        metrics, ("text", "outline", "glow"),
    ) == 0.8
