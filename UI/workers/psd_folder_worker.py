# -*- coding: utf-8 -*-
"""
PSD Folder Worker — загрузка папки PSD-файлов в фоновом потоке.

Предотвращает зависание UI при обработке тяжёлых PSD-файлов.
"""

from PyQt6.QtCore import QThread, pyqtSignal

from application.services.psd_folder_service import PSDFolderService


class PSDFolderWorker(QThread):
    """
    Фоновый воркер: загрузка папки PSD → объединённый PNG.

    Сигналы:
        progress(str)  — сообщение о прогрессе (для статус-бара)
        finished(str)  — путь к объединённому PNG после успешной загрузки
        error(str)     — текст ошибки
    """

    progress = pyqtSignal(str)
    finished = pyqtSignal(str)   # combined_png_path
    error    = pyqtSignal(str)

    def __init__(self, folder_path: str, psd_folder_service: PSDFolderService):
        super().__init__()
        self._folder_path = folder_path
        self._service = psd_folder_service
        self._is_cancelled = False

    # ------------------------------------------------------------------

    def run(self):
        try:
            combined_path = self._service.load_folder(
                self._folder_path,
                progress_callback=self._emit_progress,
            )
            if not self._is_cancelled:
                self.finished.emit(combined_path)
        except Exception as e:
            if not self._is_cancelled:
                self.error.emit(str(e))

    def cancel(self):
        self._is_cancelled = True

    # ------------------------------------------------------------------

    def _emit_progress(self, msg: str):
        if not self._is_cancelled:
            self.progress.emit(msg)


class ExportPSDFolderWorker(QThread):
    """
    Фоновый воркер: экспорт баблов в PSD-файлы через Photoshop COM.

    Сигналы:
        progress(str)   — сообщение о прогрессе
        finished(int)   — суммарное количество экспортированных баблов
        error(str)      — текст ошибки
    """

    progress = pyqtSignal(str)
    finished = pyqtSignal(int)   # total exported count
    error    = pyqtSignal(str)

    def __init__(self, bubbles: list, export_service, preset_name: str = None):
        super().__init__()
        self._bubbles = bubbles
        self._export_service = export_service
        self._preset_name = preset_name
        self._is_cancelled = False

    def run(self):
        try:
            result = self._export_service.export_all(
                self._bubbles,
                progress_callback=self._emit_progress,
                preset_name=self._preset_name,
            )
            if not self._is_cancelled:
                total = sum(result.values())
                self.finished.emit(total)
        except Exception as e:
            if not self._is_cancelled:
                self.error.emit(str(e))

    def cancel(self):
        self._is_cancelled = True

    def _emit_progress(self, msg: str):
        if not self._is_cancelled:
            self.progress.emit(msg)
