# -*- coding: utf-8 -*-
"""
Form Text Worker - асинхронная формовка текста для bubble-ов.
"""

import copy
from pathlib import Path

from PyQt6.QtCore import QThread, pyqtSignal

from application.services.text_form_service import run_form_for_bubbles


class FormTextWorker(QThread):
    """
    Worker для неблокирующей формовки текста.
    """

    progress = pyqtSignal(str)
    finished = pyqtSignal(int, object, object)  # processed_count, bubbles, debug_lines
    error = pyqtSignal(str)

    def __init__(self, bubbles: list, preset_manager, preset_name: str, dpi: float = 72.0, document_size=None, collision_root=None):
        super().__init__()
        self._bubbles = [
            copy.deepcopy(getattr(bubble, "bubble_data", bubble))
            for bubble in list(bubbles)
        ]
        self._preset_manager = preset_manager
        self._preset_name = preset_name
        self._dpi = dpi
        self._document_size = document_size
        self._collision_root = Path(collision_root) if collision_root else None
        self._is_cancelled = False

    def run(self):
        try:
            if self._is_cancelled:
                return

            self.progress.emit("Form Text: shaping and layout...")
            collision_service = None
            if self._collision_root is not None:
                from application.services.exact_text_collision_service import ExactTextCollisionService
                collision_service = ExactTextCollisionService(self._collision_root / "catalog.json", self._collision_root / "requests")
            processed, debug_lines = run_form_for_bubbles(
                self._bubbles,
                self._preset_manager,
                self._preset_name,
                dpi=self._dpi,
                document_size=self._document_size,
                exact_collision_service=collision_service,
            )

            if not self._is_cancelled:
                self.finished.emit(processed, self._bubbles, debug_lines)
        except Exception as e:
            if not self._is_cancelled:
                self.error.emit(str(e))

    def cancel(self):
        self._is_cancelled = True
