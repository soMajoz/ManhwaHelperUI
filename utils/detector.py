from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
from .types_struct import BubbleData
import os
import sys
from PIL import Image


class BubbleDetector:
    def __init__(self, model_path):
        self.model_path = model_path
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found at {model_path}")

        print(f"[Detector] Loading SAHI model: {model_path}...", flush=True)

        try:
            # Загрузка модели (YOLOv8)
            self.detection_model = AutoDetectionModel.from_pretrained(
                model_type='yolov8',
                model_path=model_path,
                confidence_threshold=0.25,
                device='cuda:0',
            )
            print("[Detector] Model loaded successfully.", flush=True)
        except Exception as e:
            print(f"[Detector] ERROR loading model: {e}", flush=True)
            raise e

    def detect(self, image_path):
        """
        Запускает Sliced Inference (SAHI).
        """
        print(f"[Detector] Processing: {image_path}", flush=True)

        try:
            with Image.open(image_path) as img:
                img_w, img_h = img.size
            print(f"[Detector] Image Size: {img_w}x{img_h}", flush=True)

            slice_width = img_w if img_w > 1280 else 1280
            slice_height = 1280

            print(f"[Detector] Starting prediction (Slice: {slice_width}x{slice_height})...", flush=True)

            result = get_sliced_prediction(
                image_path,
                self.detection_model,
                slice_height=slice_height,
                slice_width=slice_width,
                overlap_height_ratio=0.2,
                overlap_width_ratio=0.2,
                perform_standard_pred=False,
                verbose=1
            )

            bubbles = []
            print("[Detector] analyzing detections dimensions...", flush=True)

            for i, object_prediction in enumerate(result.object_prediction_list):
                bbox = object_prediction.bbox
                x = int(bbox.minx)
                y = int(bbox.miny)
                w = int(bbox.maxx - bbox.minx)
                h = int(bbox.maxy - bbox.miny)

                # === DEBUG LOGGING ===
                print(
                    f"[Detector] Bubble {i}: x={x}, y={y}, w={w}, h={h} (Confidence: {object_prediction.score.value:.2f})",
                    flush=True)

                # Check for suspicious sizes
                if w > 2000 or h > 2000:
                    print(f"[Detector] WARNING: Huge bubble detected! ID {i}", flush=True)

                cls_name = object_prediction.category.name
                cls_id = object_prediction.category.id
                conf = object_prediction.score.value

                bubble = BubbleData(
                    id=i,
                    class_id=cls_id,
                    class_name=cls_name,
                    x=x, y=y, w=w, h=h,
                    confidence=conf
                )
                bubbles.append(bubble)

            print(f"[Detector] Raw detections: {len(bubbles)}", flush=True)

            clean_bubbles = self._remove_exact_duplicates(bubbles)

            print(f"[Detector] Ready for UI validation: {len(clean_bubbles)}", flush=True)
            return clean_bubbles

        except Exception as e:
            print(f"[Detector] CRITICAL ERROR: {e}", flush=True)
            import traceback
            traceback.print_exc()
            return []

    def _remove_exact_duplicates(self, bubbles):
        """
        Удаляет только полные дубликаты (ошибка SAHI на стыке слайсов).
        """
        if not bubbles: return []

        print("[Detector] Removing duplicates...", flush=True)

        # Сортируем по уверенности (самые уверенные идут первыми)
        sorted_bubbles = sorted(bubbles, key=lambda b: b.confidence, reverse=True)
        keep = []

        for b in sorted_bubbles:
            is_dup = False
            for k in keep:
                # Проверка IOU (Intersection Over Union)
                x1 = max(b.x, k.x)
                y1 = max(b.y, k.y)
                x2 = min(b.x + b.w, k.x + k.w)
                y2 = min(b.y + b.h, k.y + k.h)

                inter_w = max(0, x2 - x1)
                inter_h = max(0, y2 - y1)
                inter_area = inter_w * inter_h

                union_area = (b.w * b.h) + (k.w * k.h) - inter_area

                if union_area > 0:
                    iou = inter_area / union_area
                    if iou > 0.95:  # 95% совпадение = дубликат
                        is_dup = True
                        break

            if not is_dup:
                keep.append(b)

        print(f"[Detector] Duplicates removed. Kept: {len(keep)}", flush=True)
        return keep
