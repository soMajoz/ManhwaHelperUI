# -*- coding: utf-8 -*-
"""
Style Detection Worker - фоновый анализ стилей (YOLO-seg)
"""

import os
import cv2
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal


class StyleDetectionWorker(QThread):
    """
    Worker для анализа стилей всех bubbles в фоне (UI не блокируется).
    """
    finished = pyqtSignal(int)  # analyzed_count
    error = pyqtSignal(str)
    progress = pyqtSignal(int, int)  # current, total

    def __init__(self, image_path: str, canvas_items: list, config):
        super().__init__()
        self.image_path = image_path
        self.canvas_items = canvas_items
        self.config = config
        self._is_cancelled = False

    def run(self):
        try:
            if self._is_cancelled or not self.canvas_items:
                self.finished.emit(0)
                return

            if not self.image_path or not os.path.exists(self.image_path):
                self.error.emit("No image loaded")
                return

            with open(self.image_path, 'rb') as f:
                full_img = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)
            if full_img is None:
                self.error.emit("Could not load image")
                return

            from utils.yolo_style_detector import YOLOSegmentStyleDetector
            from utils.style_detection import StyleDetector
            import json
            import time

            detector = YOLOSegmentStyleDetector(config=self.config)
            if not detector.is_available:
                detector = StyleDetector()
                try:
                    with open(r"c:\Users\1\PycharmProjects\ManhwaHelperUI\.cursor\debug.log", "a", encoding="utf-8") as f:
                        f.write(json.dumps({"location": "StyleDetectionWorker:init", "message": "using StyleDetector fallback", "data": {"reason": "YOLO not available"}, "hypothesisId": "D", "timestamp": time.time() * 1000, "sessionId": "debug-session"}, ensure_ascii=False) + "\n")
                except Exception:
                    pass
            else:
                try:
                    with open(r"c:\Users\1\PycharmProjects\ManhwaHelperUI\.cursor\debug.log", "a", encoding="utf-8") as f:
                        f.write(json.dumps({"location": "StyleDetectionWorker:init", "message": "using YOLOSegmentStyleDetector", "data": {}, "hypothesisId": "D", "timestamp": time.time() * 1000, "sessionId": "debug-session"}, ensure_ascii=False) + "\n")
                except Exception:
                    pass

            items_to_process = [
                (item, item.bubble_data)
                for item in self.canvas_items
                if hasattr(item, 'bubble_data') and item.bubble_data.w >= 5 and item.bubble_data.h >= 5
            ]
            total = len(items_to_process)

            analyzed_count = 0
            for i, (item, bubble_data) in enumerate(items_to_process):
                if self._is_cancelled:
                    break

                self.progress.emit(i + 1, total)

                try:
                    bbox = (bubble_data.x, bubble_data.y, bubble_data.w, bubble_data.h)
                    detected_styles = detector.detect_styles(full_img, bbox)
                    bubble_data.update_from_style_detector(detected_styles)
                    analyzed_count += 1
                except Exception as e:
                    print(f"[StyleDetectionWorker] Error bubble {bubble_data.id}: {e}")

            self.finished.emit(analyzed_count)
        except Exception as e:
            print(f"[StyleDetectionWorker] Error: {e}")
            import traceback
            traceback.print_exc()
            self.error.emit(str(e))

    def cancel(self):
        self._is_cancelled = True
