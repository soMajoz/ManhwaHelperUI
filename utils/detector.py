from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
from .types_struct import BubbleData
import os


class BubbleDetector:
    def __init__(self, model_path):
        self.model_path = model_path
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found at {model_path}")

        print(f"[Detector] Loading SAHI model: {model_path}...")

        # Загрузка модели (YOLOv8)
        self.detection_model = AutoDetectionModel.from_pretrained(
            model_type='yolov8',
            model_path=model_path,
            confidence_threshold=0.25,
            device='cuda:0',
        )
        print("[Detector] Model loaded successfully.")

    def detect(self, image_path):
        """
        Запускает Sliced Inference (SAHI).
        Возвращает ВСЕ найденные баблы, очищенные только от 100% дублей.
        Конфликты вложенности теперь решаются в UI.
        """
        print(f"[Detector] Processing: {image_path}")

        result = get_sliced_prediction(
            image_path,
            self.detection_model,
            slice_height=1280,
            slice_width=1280,
            overlap_height_ratio=0.2,
            overlap_width_ratio=0.2,
            perform_standard_pred=False,
            verbose=1
        )

        bubbles = []
        for i, object_prediction in enumerate(result.object_prediction_list):
            bbox = object_prediction.bbox
            x = int(bbox.minx)
            y = int(bbox.miny)
            w = int(bbox.maxx - bbox.minx)
            h = int(bbox.maxy - bbox.miny)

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

        print(f"[Detector] Raw detections: {len(bubbles)}")

        # Удаляем только явные технические дубли (IOU > 0.95)
        # Вложенные баблы (Nested) ОСТАВЛЯЕМ, чтобы UI мог спросить пользователя
        clean_bubbles = self._remove_exact_duplicates(bubbles)

        print(f"[Detector] Ready for UI validation: {len(clean_bubbles)}")
        return clean_bubbles

    def _remove_exact_duplicates(self, bubbles):
        """
        Удаляет только полные дубликаты (ошибка SAHI на стыке слайсов).
        """
        if not bubbles: return []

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

        return keep
