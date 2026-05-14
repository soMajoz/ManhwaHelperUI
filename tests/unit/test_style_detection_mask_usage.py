import numpy as np

from UI.workers import style_detection_worker
from utils.types_struct import BubbleData


def test_build_local_region_mask_from_outer_polygon():
    bubble = BubbleData(
        id=4,
        class_id=0,
        class_name="speech",
        x=100,
        y=200,
        w=120,
        h=80,
        outer_mask_polygon=[
            [110.0, 210.0],
            [190.0, 210.0],
            [190.0, 260.0],
            [110.0, 260.0],
        ],
    )

    mask = style_detection_worker._build_local_region_mask(bubble)

    assert mask is not None
    assert mask.shape == (80, 120)
    assert int(mask[20, 20]) == 255
    assert int(mask[5, 5]) == 0


def test_build_local_region_mask_prefers_text_safe_polygon_over_outer():
    bubble = BubbleData(
        id=5,
        class_id=0,
        class_name="speech",
        x=100,
        y=200,
        w=120,
        h=80,
        outer_mask_polygon=[
            [100.0, 200.0],
            [220.0, 200.0],
            [220.0, 280.0],
            [100.0, 280.0],
        ],
        text_safe_polygon=[
            [140.0, 220.0],
            [180.0, 220.0],
            [180.0, 250.0],
            [140.0, 250.0],
        ],
    )

    mask = style_detection_worker._build_local_region_mask(bubble)

    assert mask is not None
    assert mask.shape == (80, 120)
    assert int(mask[30, 50]) == 255
    assert int(mask[5, 5]) == 0
    assert int(mask[70, 110]) == 0
