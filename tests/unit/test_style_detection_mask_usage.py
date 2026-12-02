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


def test_build_local_region_mask_uses_outer_polygon_over_text_safe_polygon():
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
    assert int(mask[5, 5]) == 255
    assert int(mask[70, 110]) == 255


def test_build_local_region_mask_ignores_text_safe_polygon_without_outer():
    bubble = BubbleData(
        id=6,
        class_id=0,
        class_name="speech",
        x=100,
        y=200,
        w=120,
        h=80,
        text_safe_polygon=[
            [140.0, 220.0],
            [180.0, 220.0],
            [180.0, 250.0],
            [140.0, 250.0],
        ],
    )

    assert style_detection_worker._build_local_region_mask(bubble) is None


def test_style_detection_worker_snapshots_bubble_id():
    bubble = BubbleData(
        id=42,
        class_id=0,
        class_name="speech",
        x=100,
        y=200,
        w=120,
        h=80,
    )

    worker = style_detection_worker.StyleDetectionWorker("missing.png", [bubble], config=None)

    assert worker._bubble_snapshots[0]["id"] == 42


def test_style_detection_worker_accepts_bubble_item_like_sources():
    bubble = BubbleData(
        id=43,
        class_id=0,
        class_name="speech",
        x=101,
        y=202,
        w=121,
        h=81,
    )
    source = type("BubbleItemLike", (), {"bubble_data": bubble})()

    worker = style_detection_worker.StyleDetectionWorker("missing.png", [source], config=None)

    assert worker._bubble_snapshots[0]["id"] == 43
    assert worker._bubble_snapshots[0]["x"] == 101
    assert worker._bubble_snapshots[0]["data_obj"] is bubble
