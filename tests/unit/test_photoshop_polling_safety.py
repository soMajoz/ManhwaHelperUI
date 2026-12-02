# -*- coding: utf-8 -*-
from unittest.mock import MagicMock
from types import SimpleNamespace

from PyQt6.QtCore import QCoreApplication, QSettings

from UI.canvas.enums import AppMode
from UI.viewmodels.main_viewmodel import MainViewModel


def _poll_vm(app_mode=AppMode.PS_CONNECTED):
    if QCoreApplication.instance() is None:
        QCoreApplication([])
    export_service = MagicMock()
    export_service._ps_bridge = MagicMock()
    vm = MainViewModel(
        detection_service=MagicMock(),
        ocr_service=MagicMock(),
        export_service=export_service,
        repository=MagicMock(),
        settings=QSettings("ManhwaHelperTests", "PollingSafety"),
    )
    vm._poll_timer.stop()
    vm._app_mode = app_mode
    vm._active_workers = {}
    vm._ps_documents = []
    vm._active_document_id = None
    vm._any_worker_active = lambda: False
    vm._is_loading = False
    return vm


def test_photoshop_polling_is_skipped_in_psd_folder_mode():
    vm = _poll_vm(app_mode=AppMode.PSD_FOLDER)

    MainViewModel._poll_photoshop_state(vm)

    vm._export_service._ps_bridge.get_open_documents.assert_not_called()
    vm._export_service._ps_bridge.get_active_document.assert_not_called()


def test_photoshop_polling_can_be_suspended_for_external_workers():
    vm = _poll_vm()

    vm.suspend_photoshop_polling("mask")
    MainViewModel._poll_photoshop_state(vm)
    vm.resume_photoshop_polling("mask")

    vm._export_service._ps_bridge.get_open_documents.assert_not_called()
    vm._export_service._ps_bridge.get_active_document.assert_not_called()


def test_export_uses_psd_folder_route_when_page_map_is_loaded_even_if_mode_desynced():
    vm = _poll_vm(app_mode=AppMode.PS_CONNECTED)
    vm._psd_folder_service = SimpleNamespace(pages=[object()])
    vm.export_to_psd_folder = MagicMock()
    vm.export_to_photoshop = MagicMock()

    vm.start_export(bubble_ids=[1, 2, 3])

    vm.export_to_psd_folder.assert_called_once_with(bubble_ids=[1, 2, 3])
    vm.export_to_photoshop.assert_not_called()


def test_direct_photoshop_export_is_redirected_for_loaded_psd_folder_session():
    vm = _poll_vm(app_mode=AppMode.PS_CONNECTED)
    vm._psd_folder_service = SimpleNamespace(pages=[object()])
    vm.export_to_psd_folder = MagicMock()

    result = vm.export_to_photoshop(bubble_ids=[9])

    assert result == 0
    vm.export_to_psd_folder.assert_called_once_with(bubble_ids=[9])
