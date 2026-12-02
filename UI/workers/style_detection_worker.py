# -*- coding: utf-8 -*-
"""
Background text-style analysis with semantic, YOLO, and CV backends.
"""

import os

import cv2
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal


def _get_bubble_data(source):
    return getattr(source, "bubble_data", source)


def _build_local_region_mask(bubble) -> np.ndarray | None:
    points = getattr(bubble, "outer_mask_polygon", None)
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


def _create_style_detector(
    config,
    *,
    semantic_factory=None,
    yolo_factory=None,
    fallback_factory=None,
):
    """Choose the semantic model first while retaining both old fallbacks."""
    if semantic_factory is None:
        from utils.semantic_style_detector import SemanticTextStyleDetector

        semantic_factory = SemanticTextStyleDetector
    if yolo_factory is None:
        from utils.yolo_style_detector import YOLOSegmentStyleDetector

        yolo_factory = YOLOSegmentStyleDetector
    if fallback_factory is None:
        from utils.style_detection import StyleDetector

        fallback_factory = StyleDetector

    semantic = semantic_factory(config=config)
    if semantic.is_available:
        return semantic, "semantic ensemble", ""

    semantic_reason = getattr(semantic, "unavailable_reason", "") or "semantic model unavailable"
    yolo = yolo_factory(config=config)
    if yolo.is_available:
        return yolo, "YOLO-seg", f"Semantic model unavailable: {semantic_reason}"

    yolo_reason = getattr(yolo, "unavailable_reason", "") or "YOLO not available"
    fallback = fallback_factory()
    warning = (
        f"Semantic model unavailable: {semantic_reason}; "
        f"YOLO-seg unavailable: {yolo_reason}; used legacy CV detector"
    )
    return fallback, "fallback CV", warning


class StyleDetectionWorker(QThread):
    """Analyze styles for bubbles in the background without blocking the UI."""

    finished = pyqtSignal(int)
    error = pyqtSignal(str)
    progress = pyqtSignal(int, int)

    def __init__(self, image_path: str, bubbles: list, config):
        super().__init__()
        self.image_path = image_path
        self.detector_backend = "unknown"
        self.detector_warning = ""
        self._bubble_snapshots = []
        for source in bubbles:
            data = _get_bubble_data(source)
            self._bubble_snapshots.append({
                "id": getattr(data, "id", None),
                "x": int(data.x),
                "y": int(data.y),
                "w": int(data.w),
                "h": int(data.h),
                "data_obj": data,
            })
        self.config = config
        self._is_cancelled = False

    def run(self):
        detector = None
        try:
            if self._is_cancelled or not self._bubble_snapshots:
                self.finished.emit(0)
                return

            if not self.image_path or not os.path.exists(self.image_path):
                self.error.emit("No image loaded")
                return

            with open(self.image_path, "rb") as f:
                full_img = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)
            if full_img is None:
                self.error.emit("Could not load image")
                return

            import json
            import time

            detector, self.detector_backend, self.detector_warning = _create_style_detector(
                self.config,
            )
            try:
                with open(r"c:\Users\1\PycharmProjects\ManhwaHelperUI\.cursor\debug.log", "a", encoding="utf-8") as f:
                    f.write(json.dumps({"location": "StyleDetectionWorker:init", "message": f"using {self.detector_backend}", "data": {"warning": self.detector_warning}, "hypothesisId": "D", "timestamp": time.time() * 1000, "sessionId": "debug-session"}, ensure_ascii=False) + "\n")
            except Exception:
                pass

            items_to_process = [
                snap
                for snap in self._bubble_snapshots
                if snap["w"] >= 5 and snap["h"] >= 5
            ]
            total = len(items_to_process)

            analyzed_count = 0
            for i, snap in enumerate(items_to_process):
                if self._is_cancelled:
                    break

                self.progress.emit(i + 1, total)

                try:
                    bbox = (snap["x"], snap["y"], snap["w"], snap["h"])
                    region_mask = _build_local_region_mask(snap["data_obj"])
                    if self.detector_backend == "semantic ensemble":
                        detected_styles = detector.detect_styles(
                            full_img,
                            bbox,
                            region_mask=region_mask,
                            text_hint=getattr(snap["data_obj"], "text_content", ""),
                        )
                    elif self.detector_backend == "YOLO-seg":
                        detected_styles = detector.detect_styles(
                            full_img, bbox, region_mask=region_mask,
                        )
                    else:
                        detected_styles = detector.detect_styles(full_img, bbox)
                    snap["data_obj"].update_from_style_detector(detected_styles)
                    analyzed_count += 1
                except Exception as e:
                    print(f"[StyleDetectionWorker] Error bubble {snap['id']}: {e}")

            self.finished.emit(analyzed_count)
        except Exception as e:
            print(f"[StyleDetectionWorker] Error: {e}")
            import traceback

            traceback.print_exc()
            self.error.emit(str(e))
        finally:
            # The semantic backend owns three sizeable networks. Release their
            # references and return unused CUDA cache after every background
            # run so repeated style detection does not grow process memory.
            detector = None
            try:
                import gc
                import torch

                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    def cancel(self):
        self._is_cancelled = True
