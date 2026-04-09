from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
from .types_struct import BubbleData
import os
import sys
from PIL import Image
import cv2
import numpy as np

SAHI_OVERLAP_HEIGHT_RATIO = 0.35
SAHI_OVERLAP_WIDTH_RATIO = 0.20
SAHI_POSTPROCESS_TYPE = "NMS"
SAHI_POSTPROCESS_MATCH_THRESHOLD = 0.45

# --- Compatibility Patches for Loading Older/Custom Models ---
try:
    import torch
    # Patch torch.load to bypass weights_only=True check in PyTorch 2.6+
    _original_torch_load = torch.load
    def _safe_load_wrapper(*args, **kwargs):
        if 'weights_only' not in kwargs:
            kwargs['weights_only'] = False
        return _original_torch_load(*args, **kwargs)
    torch.load = _safe_load_wrapper
except ImportError:
    pass


class BubbleDetector:
    def __init__(self, model_path):
        self.model_path = model_path
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found at {model_path}")

        print(f"[Detector] Loading SAHI model: {model_path}...", flush=True)

        try:
            # Загрузка модели (YOLOv8) с оптимизированными параметрами
            # Параметры подобраны для v4 medium через tune_yolo_params.py
            self.detection_model = AutoDetectionModel.from_pretrained(
                model_type='yolov8',
                model_path=model_path,
                confidence_threshold=0.10,  # Оптимизировано: было 0.25
                device='cuda:0',
            )
            print("[Detector] Model loaded successfully.", flush=True)
            print(f"[Detector] Using optimized params: conf=0.10, overlap_h={SAHI_OVERLAP_HEIGHT_RATIO}, overlap_w={SAHI_OVERLAP_WIDTH_RATIO}, match_threshold={SAHI_POSTPROCESS_MATCH_THRESHOLD}, agnostic_nms=True, half=True", flush=True)
        except Exception as e:
            print(f"[Detector] ERROR loading model: {e}", flush=True)
            raise e

    def detect(self, image_path):
        """
        Запускает Sliced Inference (SAHI) с адаптивным ресайзингом.
        
        Стратегия:
        - Если ширина <= 1280: используем 1280x1280 слайсы
        - Если ширина > 1280: даунскейлим до ширины 720, слайсы 720x1280 с дозаполнением по высоте
        """
        print(f"[Detector] Processing: {image_path}", flush=True)

        try:
            # Загружаем оригинальное изображение
            original_img = cv2.imread(image_path)
            if original_img is None:
                raise ValueError(f"Failed to load image: {image_path}")
            
            img_h, img_w = original_img.shape[:2]
            print(f"[Detector] Original Size: {img_w}x{img_h}", flush=True)

            # Определяем стратегию обработки
            needs_downscale = img_w > 1280
            scale_factor = 1.0
            image_to_process = original_img
            
            if needs_downscale:
                # Даунскейлим до ширины 720, слайсы 720x1280 с дозаполнением
                TARGET_WIDTH = 720
                SLICE_W, SLICE_H = 720, 1280
                scale_factor = img_w / float(TARGET_WIDTH)
                new_width = TARGET_WIDTH
                new_height = int(img_h / scale_factor)
                
                print(f"[Detector] Downscaling: {img_w}x{img_h} -> {new_width}x{new_height} (scale: {scale_factor:.2f}x)", flush=True)
                
                # Попытка ресайза на GPU через PyTorch (если картинка не слишком огромная)
                resized_img = None
                MAX_GPU_PIXELS = 20_000_000  # ~20 мегапикселей (например 2300 x 8000), чтобы не сломать CUDA контекст
                
                try:
                    import torch
                    import torch.nn.functional as F
                    if torch.cuda.is_available() and (img_w * img_h) <= MAX_GPU_PIXELS:
                        # HWC BGR -> BCHW BGR
                        t = torch.from_numpy(original_img).to('cuda').permute(2, 0, 1).unsqueeze(0).float()
                        # area interpolation is best for downscaling
                        t_resized = F.interpolate(t, size=(new_height, new_width), mode='area')
                        resized_img = t_resized.squeeze(0).permute(1, 2, 0).byte().cpu().numpy()
                except Exception as gpu_err:
                    print(f"[Detector] GPU Resize failed, falling back to CPU: {gpu_err}", flush=True)

                if resized_img is None:
                    resized_img = cv2.resize(original_img, (new_width, new_height), interpolation=cv2.INTER_AREA)
                
                # Дозаполнение по высоте до кратного SLICE_H, чтобы слайсы 720x1280 не обрезались
                pad_h = (SLICE_H - new_height % SLICE_H) % SLICE_H
                if pad_h > 0:
                    # Дозаполняем снизу нулями (чёрная полоса)
                    resized_img = np.pad(
                        resized_img,
                        ((0, pad_h), (0, 0), (0, 0)),
                        mode="constant",
                        constant_values=0,
                    )
                    print(f"[Detector] Padded height by {pad_h} px -> {resized_img.shape[1]}x{resized_img.shape[0]}", flush=True)
                
                image_to_process = resized_img
                slice_width, slice_height = SLICE_W, SLICE_H
                print(f"[Detector] Using downscaled image, slices: {slice_width}x{slice_height}", flush=True)
            else:
                # Узкое изображение - используем стандартную стратегию
                slice_width, slice_height = 1280, 1280
                print(f"[Detector] Standard slicing: {slice_width}x{slice_height}", flush=True)

            # Запускаем SAHI детекцию с оптимизированными параметрами
            # SAHI get_sliced_prediction поддерживает numpy array напрямую
            print(f"[Detector] Starting SAHI prediction...", flush=True)
            result = get_sliced_prediction(
                image_to_process,
                self.detection_model,
                slice_height=slice_height,
                slice_width=slice_width,
                overlap_height_ratio=SAHI_OVERLAP_HEIGHT_RATIO,
                overlap_width_ratio=SAHI_OVERLAP_WIDTH_RATIO,
                perform_standard_pred=False,
                verbose=1,
                # Оптимизированные параметры NMS для v4 medium
                postprocess_type=SAHI_POSTPROCESS_TYPE,
                postprocess_match_threshold=SAHI_POSTPROCESS_MATCH_THRESHOLD,      # iou=0.45
                postprocess_class_agnostic=True        # agnostic_nms=True
            )


            bubbles = []
            print("[Detector] Analyzing detections dimensions...", flush=True)

            for i, object_prediction in enumerate(result.object_prediction_list):
                bbox = object_prediction.bbox
                
                # Получаем координаты из детекции (на масштабированном изображении)
                x_scaled = int(bbox.minx)
                y_scaled = int(bbox.miny)
                w_scaled = int(bbox.maxx - bbox.minx)
                h_scaled = int(bbox.maxy - bbox.miny)
                
                # Масштабируем координаты обратно к оригинальному размеру
                if needs_downscale:
                    x = x_scaled * scale_factor
                    y = y_scaled * scale_factor
                    w = w_scaled * scale_factor
                    h = h_scaled * scale_factor
                else:
                    x, y, w, h = float(x_scaled), float(y_scaled), float(w_scaled), float(h_scaled)


                # === DEBUG LOGGING ===
                if needs_downscale:
                    print(
                        f"[Detector] Bubble {i}: scaled({x_scaled},{y_scaled},{w_scaled},{h_scaled}) -> original({x},{y},{w},{h}) (Conf: {object_prediction.score.value:.2f})",
                        flush=True)
                else:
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
                
                # SHAPE DETECTION (Geometric Feature)
                try:
                    # Validate coordinates
                    x_c = max(0, x)
                    y_c = max(0, y)
                    w_c = min(w, img_w - x_c)
                    h_c = min(h, img_h - y_c)
                    
                    if w_c > 10 and h_c > 10:
                        # Slicing requires integers
                        ix_c, iy_c, iw_c, ih_c = int(x_c), int(y_c), int(w_c), int(h_c)
                        crop = original_img[iy_c:iy_c+ih_c, ix_c:ix_c+iw_c]

                        detected = self._detect_bubble_shape(crop)
                        if detected:
                            bubble.detected_shape = detected
                except Exception as e:
                    print(f"[Detector] Shape detection failed for {i}: {e}")
                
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

    def set_filter_logos(self, enabled: bool):
        """Enable/disable filtering of logo classes"""
        self.filter_logos = enabled
        print(f"[Detector] Logo filtering set to: {enabled}")

    def _remove_exact_duplicates(self, bubbles):
        """
        Удаляет только полные дубликаты (ошибка SAHI на стыке слайсов).
        Also filters logo classes if enabled.
        """
        if not bubbles: return []

        print("[Detector] Removing duplicates...", flush=True)

        # Сортируем по уверенности (самые уверенные идут первыми)
        sorted_bubbles = sorted(bubbles, key=lambda b: b.confidence, reverse=True)
        keep = []

        # Classes to filter if enabled
        # logo, logo_end - usually these are the class names.
        # We need to check exact names from model.names if possible, but matching by string is safer if IDs change.
        LOGO_CLASSES = ['logo', 'logo_end']

        for b in sorted_bubbles:
            # Filter logos if enabled
            if getattr(self, 'filter_logos', False):
                if b.class_name in LOGO_CLASSES:
                    # print(f"[Detector] Filtering logo: {b.class_name} at {b.x},{b.y}")
                    continue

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

    def _detect_bubble_shape(self, crop: np.ndarray) -> str:
        """
        Analyzes the bubble crop using image processing (Threshold -> Contours)
        to determine geometric features (Extent, Solidity).
        Returns 'rectangle' or 'oval' or None.
        """
        if crop is None or crop.size == 0: 
            return None
            
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            
            # Thresholding: Bubbles are usually white/light regions.
            # Assuming typical manga: White bubble, Black text, Varied/Dark background.
            # Simple binary threshold. 240 might be strict, 220 safe for off-white.
            # INVERSE: If it's a bubble, valid area is text+white.
            _, thresh = cv2.threshold(gray, 220, 255, cv2.THRESH_BINARY)
            
            # Find contours
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours: 
                return None
            
            # Find largest contour by area
            c = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(c)
            
            # Ignore noise
            if area < 100: 
                return None
            
            # Bounding Box of the contour
            x, y, w, h = cv2.boundingRect(c)
            bbox_area = w * h
            
            # Extent: Ratio of Contour Area to Bounding Rect Area
            # Rectangle ≈ 1.0 (fills the box)
            # Oval ≈ pi/4 ≈ 0.785
            # Diamond ≈ 0.5
            extent = area / bbox_area if bbox_area > 0 else 0
            
            # Solidity: Ratio of Contour Area to Convex Hull Area
            # Rectangle ≈ 1.0
            # Oval ≈ 1.0
            # Star/Cloud < 0.9
            hull = cv2.convexHull(c)
            hull_area = cv2.contourArea(hull)
            solidity = area / hull_area if hull_area > 0 else 0
            
            # print(f"  [ShapeDebug] Extent: {extent:.3f}, Solidity: {solidity:.3f}")
            
            # Decision Tree
            if extent > 0.90:
                return "rectangle"
                
            # If high solidity but lower extent -> Likely standard Oval
            if solidity > 0.92 and extent > 0.65:
                return "oval"
                
            # If low solidity -> Cloud or irregular
            # We don't have a 'cloud' shape preset usually, usually falls back to oval.
            
            return None
            
        except Exception:
            return None
