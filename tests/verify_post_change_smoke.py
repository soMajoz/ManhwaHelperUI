import os
import time
from tempfile import TemporaryDirectory
from unittest.mock import Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QEvent, QSettings, Qt
from PyQt6.QtGui import QKeyEvent
from PyQt6.QtWidgets import QApplication

from UI.components.redakt_panel_widget import RedaktPanelWidget
from UI.dialogs.settings_dialog import AppSettings
from UI.dialogs_legacy import ClassSelectionDialog
from UI.viewmodels.main_viewmodel import MainViewModel
from UI.workers.form_text_worker import FormTextWorker
from application.services.export_psd_folder_service import ExportPSDFolderService
from tests.mocks import MockBubbleRepository
from utils.dataset_utils import DatasetSaver
from utils.types_struct import BubbleData


def get_app():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def build_viewmodel(tmp_dir: str):
    repo = MockBubbleRepository()
    settings = QSettings(os.path.join(tmp_dir, "vm_test.ini"), QSettings.Format.IniFormat)
    vm = MainViewModel(Mock(), Mock(), Mock(), repo, settings)
    vm._poll_timer.stop()
    vm._bubbles_update_timer.stop()
    return vm, repo


def check_redakt_panel():
    print("[SMOKE] Redakt panel multiselect/backspace")
    get_app()
    panel = RedaktPanelWidget()
    panel.set_redakt_lines(
        [
            {"text": "one", "used": False, "matched_bubble_id": None, "passed": False},
            {"text": "two", "used": False, "matched_bubble_id": None, "passed": False},
            {"text": "three", "used": False, "matched_bubble_id": None, "passed": False},
            {"text": "four", "used": False, "matched_bubble_id": None, "passed": False},
            {"text": "five", "used": False, "matched_bubble_id": None, "passed": False},
        ]
    )
    emitted = []
    panel.backspace_requested.connect(lambda indices: emitted.append(list(indices)))

    panel.handle_row_click(1, Qt.KeyboardModifier.NoModifier)
    assert panel.get_selected_indices() == [1]

    panel.handle_row_click(3, Qt.KeyboardModifier.ShiftModifier)
    assert panel.get_selected_indices() == [1, 2, 3]

    panel.handle_row_click(4, Qt.KeyboardModifier.ControlModifier)
    assert panel.get_selected_indices() == [1, 2, 3, 4]

    event = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Backspace, Qt.KeyboardModifier.NoModifier)
    panel.keyPressEvent(event)
    assert emitted == [[1, 2, 3, 4]]
    panel.close()
    panel.deleteLater()
    QApplication.processEvents()


def check_class_dialog():
    print("[SMOKE] Class selection dialog list mode")
    get_app()
    dialog = ClassSelectionDialog()
    assert dialog.class_list.count() == len(dialog.classes)
    dialog.class_list.setCurrentRow(2)
    dialog._select_current_class()
    assert dialog.get_selected_class_id() == dialog.class_list.currentItem().data(Qt.ItemDataRole.UserRole)
    dialog.close()
    dialog.deleteLater()
    QApplication.processEvents()


def check_viewmodel_merge_and_backspace(tmp_dir: str):
    print("[SMOKE] MainViewModel merge/backspace")
    vm, repo = build_viewmodel(tmp_dir)
    bubble = BubbleData(
        id=1,
        class_id=0,
        class_name="speech",
        x=10,
        y=10,
        w=100,
        h=50,
        text_content="linked",
        original_text="OCR backup",
    )
    repo.add(bubble)

    vm._redakt_manager.lines = [
        {"text": "Line A", "used": True, "matched_bubble_id": 1, "passed": False},
        {"text": "Line B", "used": True, "matched_bubble_id": 1, "passed": False},
        {"text": "Line C", "used": False, "matched_bubble_id": None, "passed": False},
    ]
    assert vm.merge_redakt_lines([0, 1]) is True
    assert len(vm._redakt_manager.lines) == 2
    assert vm._redakt_manager.lines[0]["text"] == "Line A\nLine B"
    assert vm._redakt_manager.lines[0]["matched_bubble_id"] is None
    assert repo.get_by_id(1).text_content == "OCR backup"
    assert repo.get_by_id(1).text_validated is False

    vm._redakt_manager.lines = [
        {"text": "Linked", "used": True, "matched_bubble_id": 1, "passed": False},
        {"text": "Loose", "used": False, "matched_bubble_id": None, "passed": False},
    ]
    links_removed, lines_deleted = vm.handle_redakt_backspace([0, 1])
    assert (links_removed, lines_deleted) == (1, 1)
    assert len(vm._redakt_manager.lines) == 1
    assert vm._redakt_manager.lines[0]["matched_bubble_id"] is None
    assert repo.get_by_id(1).text_content == "OCR backup"
    vm.deleteLater()
    QApplication.processEvents()


def check_form_text_worker_copy():
    print("[SMOKE] FormTextWorker copy isolation")
    bubble = BubbleData(
        id=1,
        class_id=0,
        class_name="speech",
        x=10,
        y=10,
        w=120,
        h=60,
        text_content="Original text",
    )
    holder = type("Holder", (), {"bubble_data": bubble})()
    worker = FormTextWorker([holder], Mock(), "Default", dpi=72.0)
    bubble.text_content = "Mutated after worker init"
    assert worker._bubbles[0].text_content == "Original text"
    assert worker._bubbles[0] is not bubble


def check_dataset_async_copy(tmp_dir: str):
    print("[SMOKE] DatasetSaver async copy")
    saver = DatasetSaver(base_path=os.path.join(tmp_dir, "dataset_updates"))
    captured = {}

    def fake_save_from_path(image_path, bubble, original_filename, reason="deleted"):
        time.sleep(0.05)
        captured["x"] = bubble.x
        captured["reason"] = reason
        return bubble.x

    saver.save_detection_from_path = fake_save_from_path
    bubble = BubbleData(
        id=1,
        class_id=0,
        class_name="speech",
        x=15,
        y=25,
        w=35,
        h=45,
    )
    future = saver.save_detection_from_path_async("dummy.png", bubble, "orig", reason="deleted")
    bubble.x = 999
    assert future.result(timeout=2) == 15
    assert captured == {"x": 15, "reason": "deleted"}
    saver._executor.shutdown(wait=True)


def check_export_debug_toggle():
    print("[SMOKE] Export PSD debug toggle")
    service = ExportPSDFolderService(Mock(), write_debug_txt=False)
    assert service._write_debug_txt is False
    service.set_write_debug_txt(True)
    assert service._write_debug_txt is True


def check_app_settings_round_trip(tmp_dir: str):
    print("[SMOKE] AppSettings round-trip")
    path = os.path.join(tmp_dir, "app_settings.json")
    settings = AppSettings(export_psd_debug_txt=False)
    settings.save(path)
    loaded = AppSettings.load(path)
    assert loaded.export_psd_debug_txt is False


def main():
    get_app()
    with TemporaryDirectory() as tmp_dir:
        check_viewmodel_merge_and_backspace(tmp_dir)
        check_form_text_worker_copy()
        check_dataset_async_copy(tmp_dir)
        check_export_debug_toggle()
        check_app_settings_round_trip(tmp_dir)
    print("[SMOKE] All post-change checks passed")


if __name__ == "__main__":
    main()
