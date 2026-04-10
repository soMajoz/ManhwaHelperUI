# -*- coding: utf-8 -*-
"""
Form Text Worker - асинхронная формовка текста для bubble-ов.
"""

import copy

from PyQt6.QtCore import QThread, pyqtSignal

from application.services.text_form_service import run_form_for_bubbles


class FormTextWorker(QThread):
    """
    Worker для неблокирующей формовки текста.
    """

    progress = pyqtSignal(str)
    finished = pyqtSignal(int, object, object)  # processed_count, bubbles, debug_lines
    error = pyqtSignal(str)

    def __init__(self, bubbles: list, preset_manager, preset_name: str, dpi: float = 72.0):
        super().__init__()
        self._bubbles = [
            copy.deepcopy(getattr(bubble, "bubble_data", bubble))
            for bubble in list(bubbles)
        ]
        self._preset_manager = preset_manager
        self._preset_name = preset_name
        self._dpi = dpi
        self._is_cancelled = False

    def run(self):
        try:
            if self._is_cancelled:
                return

            self.progress.emit("Form Text: shaping and layout...")
            processed, debug_lines = run_form_for_bubbles(
                self._bubbles,
                self._preset_manager,
                self._preset_name,
                dpi=self._dpi,
            )

            if not self._is_cancelled:
                self.finished.emit(processed, self._bubbles, debug_lines)
        except Exception as e:
            if not self._is_cancelled:
                self.error.emit(str(e))

    def cancel(self):
        self._is_cancelled = True
