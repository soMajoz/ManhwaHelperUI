# -*- coding: utf-8 -*-
from unittest.mock import MagicMock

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
