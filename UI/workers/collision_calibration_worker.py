"""Offline worker for queued exact text-collision calibrations.

This worker is deliberately separate from Form Text and PSD export: it is the
only UI entry point that may use Photoshop to collect a newly requested local
profile. Normal layout and export remain Photoshop-free.
"""
from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import QThread, pyqtSignal


class CollisionCalibrationWorker(QThread):
    """Process the folder-local collision queue and refresh its catalog."""

    progress = pyqtSignal(str)
    completed = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, collision_root: str | Path) -> None:
        super().__init__()
        self._root = Path(collision_root)

    def run(self) -> None:
        try:
            from experiments.offline_exact_paragraph_run_calibration_batch_worker import run_batch
            from experiments.text_collision_profile_catalog import build_catalog_manifest

            request_root = self._root / "requests"
            run_root = self._root / "runs"
            requests = tuple(sorted(request_root.glob("*.json"), key=lambda path: path.name))
            report = []
            for index, request in enumerate(requests, start=1):
                self.progress.emit(f"Collision profiles: {index}/{len(requests)}")
                # Keep the established resume/promotion validation contract.
                report.extend(run_batch((request,), run_root))

            promotions = tuple(sorted(run_root.glob("*/promotion.json")))
            if promotions:
                build_catalog_manifest(promotions, self._root / "catalog.json")
            self.completed.emit({
                "queued": len(requests),
                "promoted": sum(item.get("action") == "promoted" for item in report),
                "already_promoted": sum(item.get("action") == "already_promoted" for item in report),
                "catalog_updated": bool(promotions),
            })
        except Exception as error:
            self.error.emit(str(error))
