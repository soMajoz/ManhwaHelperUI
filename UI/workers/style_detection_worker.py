# -*- coding: utf-8 -*-
"""
Style Detection Worker - фоновый анализ стилей (YOLO-seg)
"""

import os
import cv2
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal


def _build_local_region_mask(bubble) -> np.ndarray | None:
    points = getattr(bubble, "text_safe_polygon", None) or getattr(bubble, "outer_mask_polygon", None)
    if not points or len(points) < 3:
        return None

    width = max(1, int(getattr(bubble, "w", 1)))
    height = max(1, int(getattr(bubble, "h", 1)))
    offset_x = float(getattr(bubble, "x", 0.0))
    offset_y = float(getattr(bubble, "y", 0.0))
    local_points = []
    for point in points:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            continue
        local_points.append([
            int(round(float(point[0]) - offset_x)),
            int(round(float(point[1]) - offset_y)),
        ])

    if len(local_points) < 3:
        return None

    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [np.array(local_points, dtype=np.int32)], 255)
    return mask


class StyleDetectionWorker(QThread):
    """
    Worker для анализа стилей всех bubbles в фоне (UI не блокируется).
    """
    finished = pyqtSignal(int)  # analyzed_count
    error = pyqtSignal(str)
    progress = pyqtSignal(int, int)  # current, total

    def __init__(self, image_path: str, bubbles: list, config):
        super().__init__()
        self.image_path = image_path
        # Снимаем снэпшот данных (id + координаты), чтобы не держать ссылку на объекты через границы потоков.
        self._bubble_snapshots = [
            {
                'id': b.x,
                'x': int(b.x),

                'y': int(b.y),
                'w': int(b.w),
                'h': int(b.h),
                'data_obj': b # Сохраняем ссылку для обновления В КОНЦЕ, но в run() используем только snapshot
            }
            for b in bubbles
        ]
        self.config = config
        self._is_cancelled = False

    def run(self):
        try:
            if self._is_cancelled or not self._bubble_snapshots:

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
                snap
                for snap in self._bubble_snapshots
                if snap['w'] >= 5 and snap['h'] >= 5
            ]
            total = len(items_to_process)

            analyzed_count = 0
            for i, snap in enumerate(items_to_process):
                if self._is_cancelled:
                    break

                self.progress.emit(i + 1, total)

                try:
                    bbox = (snap['x'], snap['y'], snap['w'], snap['h'])
                    region_mask = _build_local_region_mask(snap['data_obj'])
                    try:
                        detected_styles = detector.detect_styles(full_img, bbox, region_mask=region_mask)
                    except TypeError:
                        detected_styles = detector.detect_styles(full_img, bbox)
                    # Обновляем данные (Python-объект, это безопасно)
                    snap['data_obj'].update_from_style_detector(detected_styles)
                    analyzed_count += 1
                except Exception as e:
                    print(f"[StyleDetectionWorker] Error bubble {snap['id']}: {e}")

            self.finished.emit(analyzed_count)
        except Exception as e:
            print(f"[StyleDetectionWorker] Error: {e}")
            import traceback
            traceback.print_exc()
            self.error.emit(str(e))

    def cancel(self):
        self._is_cancelled = True
