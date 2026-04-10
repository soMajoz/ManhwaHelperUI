# -*- coding: utf-8 -*-
"""
Export Worker - Фоновый экспорт в Photoshop через subprocess.
Subprocess изолирует краш 0xC0000409 — основное приложение не падает.
"""

import json
import os
import subprocess
import sys
import tempfile
from typing import List, Optional

from PyQt6.QtCore import QThread, pyqtSignal

from utils.types_struct import BubbleData


class ExportWorker(QThread):
    """
    Worker: запускает export_subprocess_runner в отдельном процессе.
    COM/Photoshop краш не затрагивает основной процесс.
    """
    finished = pyqtSignal(int)  # exported_count
    error = pyqtSignal(str)  # error_message
    progress = pyqtSignal(str)
    
    
    def __init__(self, bubbles: List[BubbleData], preset_name: Optional[str] = None, project_root: Optional[str] = None):
        super().__init__()
        self.bubbles = bubbles
        self.preset_name = preset_name
        self.project_root = project_root or os.getcwd()
        self._is_cancelled = False
    
    def run(self):
        if self._is_cancelled or not self.bubbles:
            self.finished.emit(0)
            return
        self.progress.emit(f"Export: preparing {len(self.bubbles)} bubbles...")
        # Debug: Log text content of bubbles being exported
        print(f"[ExportWorker] Preparing export for {len(self.bubbles)} bubbles:")
        for b in self.bubbles:
             print(f"  - ID: {b.id}, Text: '{str(b.text_content)[:30]}...'")

        payload = {
            "bubbles": [b.to_dict() for b in self.bubbles],
            "preset_name": self.preset_name,
        }
        tmp_path = None
        try:
            self.progress.emit("Export: writing subprocess payload...")
            with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)
                tmp_path = f.name
            self.progress.emit("Export: starting Photoshop export subprocess...")
            result = subprocess.run(
                [sys.executable, "-m", "application.export_subprocess_runner", tmp_path],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=120,
                cwd=self.project_root,
            )
            self.progress.emit("Export: processing subprocess result...")
            out = result.stdout.strip()
            last_json = None
            for line in reversed(out.split("\n")):
                line = line.strip()
                if line.startswith("{") and "ok" in line:
                    try:
                        last_json = json.loads(line)
                        break
                    except json.JSONDecodeError:
                        continue
            res = last_json or {}
            if result.returncode == 0 and res.get("ok"):
                self.progress.emit(f"Export: complete, {res.get('count', 0)} layers created")
                self.finished.emit(res.get("count", 0))
            else:
                err = res.get("error", result.stderr or f"Process exit code {result.returncode}")
                self.error.emit(err)
        except subprocess.TimeoutExpired:
            self.error.emit("Export timeout (120s)")
        except Exception as e:
            self.error.emit(str(e))
        finally:
            if tmp_path:
                try:
                    os.unlink(tmp_path)
                except Exception:
                    pass
    
    def cancel(self):
        self._is_cancelled = True
