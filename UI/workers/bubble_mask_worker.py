# -*- coding: utf-8 -*-
"""
Background worker for bubble mask generation.
"""

from __future__ import annotations

from types import SimpleNamespace

from PyQt6.QtCore import QThread, pyqtSignal


class BubbleMaskWorker(QThread):
    mask_build_finished = pyqtSignal(int, int, object)  # updated_count, failed_count, results
    error = pyqtSignal(str)
    progress = pyqtSignal(int, int, str)  # current, total, message

    def __init__(self, service, image_path: str, bubbles: list, settings, tile_manager=None):
        super().__init__()
        self.service = service
        self.image_path = image_path
        self.bubbles = [self._snapshot_bubble(bubble) for bubble in (bubbles or [])]
        self.settings = settings
        self.tile_manager = tile_manager

    @staticmethod
    def _snapshot_bubble(bubble):
        return SimpleNamespace(
            id=getattr(bubble, "id", None),
            class_id=getattr(bubble, "class_id", 0),
            class_name=getattr(bubble, "class_name", ""),
            x=getattr(bubble, "x", 0.0),
            y=getattr(bubble, "y", 0.0),
            w=getattr(bubble, "w", 1.0),
            h=getattr(bubble, "h", 1.0),
            confidence=getattr(bubble, "confidence", 0.0),
        )

    def run(self):
        try:
            total = len(self.bubbles)
            self.progress.emit(0, total, "Preparing image for bubble masks...")
            print(f"[BubbleMaskWorker] Starting mask build for {total} bubble(s)")

            image_bgr = None if self.tile_manager is not None else self.service.load_image_bgr(self.image_path)
            if image_bgr is None:
                if self.tile_manager is not None:
                    print("[BubbleMaskWorker] Using tiled ROI reads for mask build")
                else:
                    print("[BubbleMaskWorker] Image decode unavailable, service will use fallbacks where needed")
            else:
                print("[BubbleMaskWorker] Image decoded successfully")

            results = []
            for index, bubble in enumerate(self.bubbles, start=1):
                bubble_id = getattr(bubble, "id", "?")
                class_name = getattr(bubble, "class_name", "?")
                result = self.service.build_mask_for_bubble(
                    image_path=self.image_path,
                    bubble=bubble,
                    settings=self.settings,
                    image_bgr=image_bgr,
                    tile_manager=self.tile_manager,
                )
                results.append(result)
                status = result.get("status", "unknown")
                source = result.get("source", "unknown")
                message = f"Bubble masks: {index}/{total} | id {bubble_id} | {class_name} | {source}/{status}"
                print(f"[BubbleMaskWorker] {message}")
                self.progress.emit(index, total, message)

            updated_count = total
            failed_count = sum(1 for result in results if result.get("status") == "failed")
            self.mask_build_finished.emit(updated_count, failed_count, results)
        except Exception as error:
            self.error.emit(str(error))
