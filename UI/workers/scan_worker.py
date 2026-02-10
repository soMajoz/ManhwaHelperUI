# -*- coding: utf-8 -*-
"""
Scan Worker — скриншот Photoshop и детекция в фоновом потоке.
Устраняет фриз UI при нажатии Scan PS: сохранение скриншота выполняется не в главном потоке.
"""

import os
from PyQt6.QtCore import QThread, pyqtSignal


class ScanWorker(QThread):
    """
    Worker: сохранить скриншот из Photoshop, затем запустить детекцию.
    Сигналы совместимы с обработчиками DetectionWorker (finished(image_path, bubbles), error(str)).
    """
    finished = pyqtSignal(str, list)  # image_path, bubbles
    error = pyqtSignal(str)
    progress = pyqtSignal(str)

    def __init__(self, ps_bridge, detection_service, temp_path: str):
        super().__init__()
        self._ps_bridge = ps_bridge
        self._detection_service = detection_service
        self._temp_path = temp_path
        self._is_cancelled = False

    def run(self):
        try:
            if self._is_cancelled:
                return
            self.progress.emit("Getting screenshot from Photoshop...")
            screenshot_path = self._ps_bridge.save_screenshot(self._temp_path)
            if self._is_cancelled:
                return
            if not screenshot_path or not os.path.exists(screenshot_path):
                self.error.emit("Failed to capture screenshot from Photoshop")
                return
            self.progress.emit("Screenshot captured, detecting bubbles...")
            bubbles = self._detection_service.detect_and_store(screenshot_path)
            if self._is_cancelled:
                return
            self.finished.emit(screenshot_path, bubbles)
        except Exception as e:
            if not self._is_cancelled:
                self.error.emit(str(e))

    def cancel(self):
        self._is_cancelled = True
