import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication

from UI.canvas.view import EditorCanvas
from utils.types_struct import BubbleData


_APP = None


def _app():
    global _APP
    _APP = QApplication.instance() or QApplication([])
    return _APP


def test_deleted_bubble_id_is_not_readded_by_stale_sync():
    _app()
    canvas = EditorCanvas()
    bubble = BubbleData(id=11, class_id=0, class_name="speech", x=20, y=30, w=12, h=10)

    canvas._mark_bubble_deleted(11)
    canvas.sync_bubbles([bubble])

    assert 11 in canvas._deleted_bubble_ids
    assert 11 not in canvas._bubble_items
    assert all(getattr(item.bubble_data, "id", None) != 11 for item in canvas.current_bubbles)


def test_item_dirty_region_includes_child_label_and_padding():
    _app()
    canvas = EditorCanvas()
    bubble = BubbleData(id=12, class_id=0, class_name="speech", x=40, y=60, w=8, h=8)
    canvas.set_bubbles([bubble])
    item = canvas._bubble_items[12]
    item.label_item.setVisible(True)

    dirty_rect = canvas.item_scene_update_rect(item)
    child_rect = item.mapRectToScene(item.childrenBoundingRect())

    assert dirty_rect.contains(child_rect)
    assert dirty_rect.width() > item.sceneBoundingRect().width()


def test_deleted_tombstones_can_be_cleared_for_fresh_scan():
    _app()
    canvas = EditorCanvas()
    canvas._mark_bubble_deleted(21)

    canvas.clear_deleted_bubble_tombstones()

    assert 21 not in canvas._deleted_bubble_ids
