# -*- coding: utf-8 -*-
"""
YOLO-Segment Style Detector
Использует manhwa_segment_v1_large.pt (yolov8-seg) для детекции стилей:
класс 0 = основной текст, 1 = обводка, 2 = внешнее свечение.
"""


import os
import math
import numpy as np
import cv2
import json
import time
import importlib.util
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
from dataclasses import dataclass, field


try:
    try:
        from legacy_loss_patch import patch_ultralytics_losses
    except ImportError:
        legacy_patch_path = Path(__file__).resolve().parents[1] / "musor_ot_neyronok" / "legacy_loss_patch.py"
        if not legacy_patch_path.exists():
            raise
        spec = importlib.util.spec_from_file_location("legacy_loss_patch", legacy_patch_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load {legacy_patch_path}")
        legacy_patch_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(legacy_patch_module)
        patch_ultralytics_losses = legacy_patch_module.patch_ultralytics_losses
    patch_ultralytics_losses()
except Exception:
    pass
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO = None
    YOLO_AVAILABLE = False


# --- Monkeypatch torch.load for PyTorch 2.6+ to support "weights_only=False" by default ---
# Ultralytics models often require full pickle loading which is now restricted by default.
try:
    import torch
    import functools
    if hasattr(torch, 'load'):
        _original_load = torch.load
        
        @functools.wraps(_original_load)
        def _safe_load(*args, **kwargs):
            # Force weights_only=False unless mutually exclusive args are present
            # or it's already set. 
            if 'weights_only' not in kwargs:
                kwargs['weights_only'] = False
            return _original_load(*args, **kwargs)
            
        torch.load = _safe_load
except ImportError:
    pass
# -------------------------------------------------------------------------------------------


def _get_dnn_superres():
    """Получить модуль dnn_superres (cv2.dnn_superres или cv2.legacy.dnn_superres в OpenCV 4.5+)."""
    try:
        m = getattr(cv2, "dnn_superres", None)
        if m is not None and hasattr(m, "DnnSuperResImpl_create"):
            return m
    except Exception:
        pass
    try:
        legacy = getattr(cv2, "legacy", None)
        if legacy is not None:
            m = getattr(legacy, "dnn_superres", None)
            if m is not None and hasattr(m, "DnnSuperResImpl_create"):
                return m
    except Exception:
        pass
    return None



_dnn_superres = _get_dnn_superres()
DNN_SUPERRES_AVAILABLE = _dnn_superres is not None



MODEL_INPUT_SIZE = 640  # Максимальный размер модели, imgsz будет кратен 32
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _dlog(loc, msg, d, hid):
    try:
        with open(r"c:\Users\1\PycharmProjects\ManhwaHelperUI\.cursor\debug.log", "a", encoding="utf-8") as f:
            f.write(json.dumps({"location": loc, "message": msg, "data": d, "hypothesisId": hid, "timestamp": time.time() * 1000, "sessionId": "debug-session"}, ensure_ascii=False) + "\n")
    except Exception:
        pass


@dataclass
class YOLOStyleDetectorConfig:
    """Настройки для калибровки детектора стилей (без перезапуска)."""
    gradient_threshold: float = 30.0  # Минимальная разница цветов для градиента
    # Semantic masks contain far less background/AA leakage than the old
    # detector, so conservative defaults preserve intentional dark/light greys.
    near_black_threshold: int = 18  # RGB <= N -> округлить до #000000
    near_white_threshold: int = 238  # RGB >= N -> округлить до #FFFFFF
    segment_conf: float = 0.05  # Confidence для YOLO-seg
    min_text_pixels: int = 20  # Минимум пикселей текста для анализа
    min_stroke_pixels: int = 10  # Минимум пикселей обводки
    min_glow_pixels: int = 20  # Минимум пикселей свечения
    debug_save_seg: bool = True  # Сохранять в debug_seg/ картинки входа модели + маска класса 0
    debug_console: bool = True  # Подробный вывод в консоль
    bg_margin_px: int = 3  # Расширение маски для определения фона (пиксели)
    bg_color_threshold: float = 35.0  # Порог близости к фону (Евклидово расстояние в BGR)
    rescue_stroke: Dict[str, Any] = field(default_factory=lambda: {'enabled': True, 'dilation_iterations': 2, 'color_diff_threshold': 15.0})
    rescue_glow: Dict[str, Any] = field(default_factory=lambda: {'enabled': True})
    semantic_enabled: bool = True
    semantic_checkpoint: Optional[str] = None
    semantic_min_text_pixels: int = 1
    semantic_ellipsis_probability: float = 0.20
    semantic_adjacent_color_delta: float = 8.0
    semantic_min_color_share: float = 0.08
    semantic_max_effect_width_px: float = 128.0
    semantic_max_glow_size_px: float = 250.0
    semantic_ring_connection_px: float = 8.0


def _color_from_histogram_mode(pixels_bgr: np.ndarray, quantize: int = 16) -> np.ndarray:
    """
    Анализ гистограммы: поиск моды (самого частого цвета).
    Пиксели квантуются в корзины для группировки похожих оттенков.
    Возвращает медиану пикселей в самой частой корзине (BGR).
    """
    if len(pixels_bgr) == 0:
        return np.array([0, 0, 0], dtype=np.uint8)
    q = max(4, min(64, quantize))
    quantized = (pixels_bgr.astype(np.int32) // q) * q
    buckets = {}
    for i, p in enumerate(quantized):
        key = (int(p[0]), int(p[1]), int(p[2]))
        if key not in buckets:
            buckets[key] = []
        buckets[key].append(i)
    if not buckets:
        return np.median(pixels_bgr, axis=0).astype(np.uint8)
    best_key = max(buckets.keys(), key=lambda k: len(buckets[k]))
    indices = buckets[best_key]
    pixels_in_bucket = pixels_bgr[indices]
    return np.median(pixels_in_bucket, axis=0).astype(np.uint8)



def _bgr_to_hex(b: int, g: int, r: int, round_extreme: bool = True,
                near_black: int = 30, near_white: int = 225) -> str:
    """BGR в HEX с опциональным округлением близких к чёрному/белому."""
    r, g, b = int(np.clip(r, 0, 255)), int(np.clip(g, 0, 255)), int(np.clip(b, 0, 255))
    if round_extreme:
        if r <= near_black and g <= near_black and b <= near_black:
            return "#000000"
        if r >= near_white and g >= near_white and b >= near_white:
            return "#FFFFFF"
    return "#{:02x}{:02x}{:02x}".format(r, g, b)



class YOLOSegmentStyleDetector:
    """
    Детектор стилей на основе YOLOv8-seg (manhwa_segment_v1_large.pt).
    Классы: 0 = текст, 1 = обводка, 2 = свечение.
    """


    DEFAULT_MODEL_PATH = str(
        PROJECT_ROOT / "manhwa_models" / "manhwa_segment_v1_large.pt"
    )
    _debug_seg_counter: int = 0


    def __init__(self, model_path: Optional[str] = None, config: Optional[YOLOStyleDetectorConfig] = None):
        self.config = config or YOLOStyleDetectorConfig()
        self.model_path = model_path or self.DEFAULT_MODEL_PATH
        self._model = None
        self._sr_model = None  # Super Resolution модель (lazy load)
        self._sr_scale = 0  # Текущий масштаб SR модели
        self.unavailable_reason = ""


        if not YOLO_AVAILABLE:
            self.unavailable_reason = "ultralytics is not installed"
            print("[YOLOStyleDetector] WARNING: ultralytics not installed.")
            return
        if not os.path.exists(self.model_path):
            self.unavailable_reason = f"model not found: {self.model_path}"
            print(f"[YOLOStyleDetector] WARNING: Model not found: {self.model_path}")
            return
        try:
            self._model = YOLO(self.model_path)
            
            # --- Fix for 'Segment' object has no attribute 'detect' ---
            # When loading old checkpoints with newer ultralytics, 'detect' attribute might be missing
            # because __init__ is skipped during unpickling.
            if hasattr(self._model, 'model'):
                from ultralytics.nn.modules.head import Detect, Segment
                for m in self._model.model.modules():
                    if isinstance(m, Segment) and not hasattr(m, 'detect'):
                        # Assign Detect.forward as the 'detect' handler
                        m.detect = Detect.forward
                        print(f"[YOLOStyleDetector] Patched Segment module with detect attribute")
            # ----------------------------------------------------------
            
            print(f"[YOLOStyleDetector] Loaded: {self.model_path}")
        except Exception as e:
            self.unavailable_reason = str(e)
            print(f"[YOLOStyleDetector] Failed to load model: {e}")


    @property
    def is_available(self) -> bool:
        return self._model is not None


    def set_config(self, config: YOLOStyleDetectorConfig) -> None:
        """Обновить настройки калибровки без перезапуска."""
        self.config = config


    def _debug(self, msg: str) -> None:
        """Вывод debug сообщения если включён debug_console."""
        if self.config.debug_console:
            print(f"[StyleDetector] {msg}")


    def detect_styles(
        self,
        full_image: np.ndarray,
        bbox: Tuple[int, int, int, int],
        region_mask: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Анализирует стили детекции. Возвращает словарь в формате StyleDetector,
        совместимый с BubbleData.update_from_style_detector().
        bbox: (x, y, w, h)
        Область детекции вырезается без запаса. Модель обучена на 640x640 —
        дозаполняем границы (не ресайз), при размере >640 — center-crop.
        """
        empty = {
            'text_color': '#000000',
            'stroke': {'enabled': False},
            'gradient': {'enabled': False},
            'glow': {'enabled': False},
        }
        if not self.is_available or full_image is None or full_image.size == 0:
            return empty


        x, y, w, h = bbox
        h_img, w_img = full_image.shape[:2]
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(w_img, x + w)
        y2 = min(h_img, y + h)
        roi = full_image[y1:y2, x1:x2].copy()


        if roi.size == 0 or roi.shape[0] < 5 or roi.shape[1] < 5:
            return empty


        class_masks, roi_used = self._run_segment(roi)
        if not class_masks:
            self._debug(f"bbox={bbox}: no masks from segmentation")
            # #region agent log
            try:
                import json
                import time
                with open(r"c:\Users\1\PycharmProjects\ManhwaHelperUI\.cursor\debug.log", "a", encoding="utf-8") as f:
                    f.write(json.dumps({"location": "detect_styles:no_masks", "message": "YOLO returned no masks", "data": {"bbox": bbox}, "hypothesisId": "D", "timestamp": time.time() * 1000, "sessionId": "debug-session"}, ensure_ascii=False) + "\n")
            except Exception:
                pass
            # #endregion
            return empty


        h_roi, w_roi = roi_used.shape[:2]
        if region_mask is not None:
            try:
                if region_mask.shape[:2] != (h_roi, w_roi):
                    region_mask = cv2.resize(region_mask, (w_roi, h_roi), interpolation=cv2.INTER_NEAREST)
                region_mask = (region_mask > 0).astype(np.uint8) * 255
                for class_id, class_mask in list(class_masks.items()):
                    class_masks[class_id] = cv2.bitwise_and(class_mask, region_mask)
            except Exception:
                region_mask = None
        # Исключаем пересечения: обводка без текста, свечение без текста и обводки
        text_mask = class_masks.get(0, np.zeros((h_roi, w_roi), dtype=np.uint8))
        stroke_mask_raw = class_masks.get(1)
        glow_mask_raw = class_masks.get(2)


        text_px = int(np.sum(text_mask > 0))
        stroke_raw_px = int(np.sum(stroke_mask_raw > 0)) if stroke_mask_raw is not None else 0
        glow_raw_px = int(np.sum(glow_mask_raw > 0)) if glow_mask_raw is not None else 0
        self._debug(f"bbox={bbox}, roi={w_roi}x{h_roi}, masks: text={text_px}px, stroke_raw={stroke_raw_px}px, glow_raw={glow_raw_px}px")


        stroke_mask = None
        if stroke_mask_raw is not None and np.sum(stroke_mask_raw > 0) > 0:
            # Standard: exclude text from stroke
            stroke_mask = cv2.bitwise_and(stroke_mask_raw, cv2.bitwise_not(text_mask))
            stroke_px = int(np.sum(stroke_mask > 0))
            
            # Rescue logic: if stroke is lost due to overlap (e.g. gradient text bloated mask), try eroding text mask
            raw_stroke_px = int(np.sum(stroke_mask_raw > 0))
            if stroke_px < self.config.min_stroke_pixels and raw_stroke_px >= self.config.min_stroke_pixels:
                # Erode text mask to shrink it, giving stroke more space
                kernel = np.ones((3, 3), np.uint8)
                eroded_text = cv2.erode(text_mask, kernel, iterations=1)
                stroke_mask_relaxed = cv2.bitwise_and(stroke_mask_raw, cv2.bitwise_not(eroded_text))
                relaxed_px = int(np.sum(stroke_mask_relaxed > 0))
                
                if relaxed_px >= self.config.min_stroke_pixels:
                    self._debug(f"  stroke rescued by relaxed masking: {stroke_px} -> {relaxed_px} px (raw: {raw_stroke_px})")
                    stroke_mask = stroke_mask_relaxed
                    stroke_px = relaxed_px
            
            if stroke_px < self.config.min_stroke_pixels:
                self._debug(f"  stroke excluded: {stroke_px}px < min {self.config.min_stroke_pixels} (raw: {raw_stroke_px}px)")
                stroke_mask = None


        glow_mask = None
        if glow_mask_raw is not None and np.sum(glow_mask_raw > 0) > 0:
            exclude = text_mask.copy()
            if stroke_mask_raw is not None:
                exclude = cv2.bitwise_or(exclude, stroke_mask_raw)
            glow_mask = cv2.bitwise_and(glow_mask_raw, cv2.bitwise_not(exclude))
            glow_px = int(np.sum(glow_mask > 0))
            if glow_px < self.config.min_glow_pixels:
                self._debug(f"  glow excluded: {glow_px}px < min {self.config.min_glow_pixels}")
                glow_mask = None


        result = empty.copy()


        # Определяем фоновые цвета для фильтрации при анализе текста
        bg_colors = self._get_background_colors(
            roi_used, text_mask, stroke_mask_raw, glow_mask_raw
        )
        self._debug(f"  bg_colors: {len(bg_colors)} pixels")


        # Текст (класс 0)
        text_px_count = int(np.sum(text_mask > 0))
        text_bgr = None
        if text_px_count >= self.config.min_text_pixels:
            text_styles = self._analyze_text_mask(roi_used, text_mask, bg_colors)
            result['text_color'] = text_styles.get('color', '#000000')
            text_bgr = text_styles.get('color_bgr')
            is_gradient = text_styles.get('gradient', {}).get('enabled', False)
            if is_gradient:
                result['gradient'] = text_styles['gradient']
            self._debug(f"  TEXT: color={result['text_color']}, gradient={is_gradient}")
        else:
            # #region agent log
            try:
                import json
                import time
                with open(r"c:\Users\1\PycharmProjects\ManhwaHelperUI\.cursor\debug.log", "a", encoding="utf-8") as f:
                    f.write(json.dumps({"location": "detect_styles:text_skip", "message": "text mask too small, gradient never runs", "data": {"text_px": text_px_count, "min": self.config.min_text_pixels}, "hypothesisId": "D", "timestamp": time.time() * 1000, "sessionId": "debug-session"}, ensure_ascii=False) + "\n")
            except Exception:
                pass
            # #endregion


        # Обводка (класс 1) — фон для обводки = кольцо 3–4 px от обводки + внешнее свечение (класс 2), как при вычитании фона у текста
        stroke_styles = {}
        if stroke_mask is not None:
            stroke_bg = self._get_background_colors(
                roi_used, stroke_mask, glow_mask_raw, None, include_ring_around_target=True
            )
            stroke_styles = self._analyze_stroke_mask(roi_used, stroke_mask, stroke_bg)
        
        if stroke_styles.get('enabled'):
                result['stroke'] = stroke_styles
                self._debug(f"  STROKE: color={stroke_styles.get('color')}, width={stroke_styles.get('width')}")

        if not result['stroke'].get('enabled'):
             # Попытка спасти обводку (Rescue), если YOLO не нашла маску, но CV видит контур
             stroke_rescued = self._rescue_stroke(roi_used, text_mask, text_bgr, bg_colors)
             if stroke_rescued:
                 result['stroke'] = stroke_rescued
                 self._debug(f"  STROKE (RESCUED): color={stroke_rescued.get('color')}, size={stroke_rescued.get('size')}")

        # Свечение (класс 2)
        if glow_mask is not None:
            glow_styles = self._analyze_glow_mask(roi_used, glow_mask, text_mask)
            if glow_styles.get('enabled'):
                result['glow'] = glow_styles
                self._debug(f"  GLOW: color={glow_styles.get('color')}, size={glow_styles.get('size')}, spread={glow_styles.get('spread')}")
        
        if not result['glow'].get('enabled'):
             # Попытка спасти свечение
             glow_rescued = self._rescue_glow(roi_used, text_mask, result.get('stroke'), bg_colors)
             if glow_rescued:
                 result['glow'] = glow_rescued
                 self._debug(f"  GLOW (RESCUED): color={glow_rescued.get('color')}")

        return result


    def _prepare_model_input(self, roi: np.ndarray) -> Tuple[np.ndarray, float, int, int]:
        """Подготовка ROI для модели (resize/letterbox -> 640x640)."""
        h, w = roi.shape[:2]
        scale = min(MODEL_INPUT_SIZE / h, MODEL_INPUT_SIZE / w)
        # Если картинка слишком маленькая (<320px), можно скейлить, но YOLO и так справляется.
        # Если слишком большая > 1280, скейлим вниз.
        # Стандарт: letterbox до 640
        
        nh, nw = int(h * scale), int(w * scale)
        if nh < 1 or nw < 1:
            return roi, 1.0, 0, 0
            
        resized = cv2.resize(roi, (nw, nh), interpolation=cv2.INTER_LINEAR)
        
        # Pad to 640x640 div 32
        dw, dh = MODEL_INPUT_SIZE - nw, MODEL_INPUT_SIZE - nh
        dw /= 2
        dh /= 2
        
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        
        padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        return padded, scale, top, left


    def _run_segment(self, roi: np.ndarray) -> Tuple[Dict[int, np.ndarray], np.ndarray]:
        """Запуск YOLO-seg. Возвращает маски в размере roi."""
        if self._model is None:
            return {}, roi


        input_img, scale, pad_top, pad_left = self._prepare_model_input(roi)
        
        # Debug input
        if self.config.debug_save_seg:
             # Ensure dir
             os.makedirs("debug_seg", exist_ok=True)
             cv2.imwrite(f"debug_seg/input_{self._debug_seg_counter}.jpg", input_img)
        
        results = self._model(input_img, verbose=False, conf=self.config.segment_conf, retina_masks=True)
        if not results:
            return {}, roi


        res = results[0]
        if res.masks is None:
            return {}, roi


        masks = res.masks.data.cpu().numpy()  # N x H x W (640x640)
        classes = res.boxes.cls.cpu().numpy()


        out_h, out_w = roi.shape[:2]
        final_masks = {}


        # Обратное преобразование масок из 640x640 в roi
        # Маски бинарные (float 0..1), ресайзим и трешхолдим
        for i, cls_id in enumerate(classes):
            cls_id = int(cls_id)
            if cls_id not in [0, 1, 2]:
                continue
            
            mask_640 = masks[i]
            # Remove padding
            h640, w640 = mask_640.shape
            # Unpad
            # active area: [pad_top : h640-pad_bottom, pad_left : w640-pad_right]
            # better: use known new_h, new_w
            
            # Simplified unpad: just crop center based on scale
            # Or use coordinates?
            # YOLO masks are full image size (640x640).
            
            # Crop valid area
            h_roi_h = roi.shape[0]
            w_roi_w = roi.shape[1]
            
            valid_mask = mask_640[pad_top : h640 - int(round(MODEL_INPUT_SIZE - (h_roi_h * scale) - pad_top)), 
                                  pad_left : w640 - int(round(MODEL_INPUT_SIZE - (w_roi_w * scale) - pad_left))]
            
            # The slicing above is approximate. Better: crop using nh, nw calculated early
            nh_calc = int(roi.shape[0] * scale)
            nw_calc = int(roi.shape[1] * scale)
            
            # Limit crop
            crop_h = min(nh_calc, h640 - pad_top)
            crop_w = min(nw_calc, w640 - pad_left)
            
            if crop_h <= 0 or crop_w <= 0:
                continue
                
            cropped = mask_640[pad_top:pad_top+crop_h, pad_left:pad_left+crop_w]
            
            # Resize back to ROI size
            mask_roi = cv2.resize(cropped, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
            mask_bin = (mask_roi > 0.5).astype(np.uint8) * 255
            
            # Merge logic: if multiple masks for same class, take union?
            if cls_id in final_masks:
                final_masks[cls_id] = cv2.bitwise_or(final_masks[cls_id], mask_bin)
            else:
                final_masks[cls_id] = mask_bin


        if self.config.debug_save_seg and 0 in final_masks:
             cv2.imwrite(f"debug_seg/mask0_{self._debug_seg_counter}.jpg", final_masks[0])
             self._debug_seg_counter += 1


        return final_masks, roi


    def _get_background_colors(self, roi: np.ndarray, text_mask: np.ndarray, 
                               stroke_mask: Optional[np.ndarray], glow_mask: Optional[np.ndarray],
                               include_ring_around_target: bool = False) -> np.ndarray:
        """
        Собирает пиксели фона для более умного анализа цветов текста.
        Фон = то, что не текст, не обводка, не свечение (с запасом).
        """
        # Объединяем все известные маски переднего плана
        fg_mask = text_mask.copy()
        if stroke_mask is not None:
            fg_mask = cv2.bitwise_or(fg_mask, stroke_mask)
        if glow_mask is not None:
            fg_mask = cv2.bitwise_or(fg_mask, glow_mask)
            
        # Расширяем маску переднего плана (margin), чтобы не цеплять антиалиасинг
        kernel = np.ones((self.config.bg_margin_px, self.config.bg_margin_px), np.uint8)
        fg_dilated = cv2.dilate(fg_mask, kernel, iterations=1)
        
        # Маска фона: всё что не fg_dilated
        bg_mask = cv2.bitwise_not(fg_dilated)
        
        if include_ring_around_target:
             # Добавить кольцо вокруг fg_mask (если мы хотим локальный фон)
             # Например, для обводки локальным фоном может быть "свечение" или сама картинка сразу за обводкой
             ring_mask = cv2.bitwise_and(cv2.dilate(fg_mask, kernel, iterations=3), bg_mask)
             bg_pixels = roi[ring_mask > 0]
             if len(bg_pixels) > 50:
                 return bg_pixels
        
        # Берём пиксели
        bg_pixels = roi[bg_mask > 0]
        
        # Если фона мало (например, текст на весь баббл), можно попробовать углы
        if len(bg_pixels) < 100:
             # Fallback: corners 10x10
             h, w = roi.shape[:2]
             corners = []
             if h > 10 and w > 10:
                 corners.append(roi[0:10, 0:10])
                 corners.append(roi[0:10, w-10:w])
                 corners.append(roi[h-10:h, 0:10])
                 corners.append(roi[h-10:h, w-10:w])
                 bg_pixels = np.vstack([c.reshape(-1, 3) for c in corners])
                 
        return bg_pixels


    def _filter_by_background(self, pixels: np.ndarray, bg_colors: np.ndarray) -> np.ndarray:
        """
        Убирает из pixels те, что слишком похожи на bg_colors.
        Используем моду фона или median.
        """
        if len(bg_colors) == 0 or len(pixels) == 0:
            return pixels
            
        bg_mode = _color_from_histogram_mode(bg_colors, quantize=24)
        
        # Евклидово расстояние (cast to float to avoid uint8 overflow)
        dists = np.linalg.norm(pixels.astype(np.float32) - bg_mode.astype(np.float32), axis=1)
        mask = dists > self.config.bg_color_threshold
        
        cleaned = pixels[mask]
        
        return cleaned


    def _analyze_text_mask(self, roi: np.ndarray, text_mask: np.ndarray, bg_colors: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """
        Анализ цвета текста (однотонный / градиент).
        """

        pixels_raw = roi[text_mask > 0]
        coords_raw = np.column_stack(np.where(text_mask > 0))
        
        # 1. Фильтрация фона (чтобы не усреднять с белым фоном)
        pixels = pixels_raw
        coords = coords_raw
        
        bg_mode = None
        if bg_colors is not None and len(bg_colors) > 0 and len(pixels_raw) > 0:
             # Manual filter to keep coords in sync
             bg_mode = _color_from_histogram_mode(bg_colors, 24)
             dists = np.linalg.norm(pixels_raw.astype(np.float32) - bg_mode.astype(np.float32), axis=1)
             keep = dists > self.config.bg_color_threshold
             
             if np.sum(keep) >= len(pixels_raw) * 0.1:
                 pixels = pixels_raw[keep]
                 coords = coords_raw[keep]

        if len(pixels) == 0:
            pixels = pixels_raw
            coords = coords_raw

        # Refined Color Sampling: "Furthest from BG" (Luminance Percentile)
        # This is more robust than erosion for thin text with heavy Anti-Aliasing.
        
        # Determine polarity based on Median of the mask relative to BG.
        # Use ERODED mask to target the "Body" and avoid influence of heavy strokes/outlines.
        # This fixes cases like ocr_17731 where heavy black stroke dominates the white text body.
        kernel = np.ones((3,3), np.uint8)
        mask_eroded = cv2.erode(text_mask, kernel, iterations=1)
        
        pixels_gray = 0.114 * pixels[:, 0] + 0.587 * pixels[:, 1] + 0.299 * pixels[:, 2]

        if np.count_nonzero(mask_eroded) > 10:
             pixels_body_raw = roi[mask_eroded > 0]
             # Ensure we don't crash if roi/mask mismatch (shouldn't happen here)
             if len(pixels_body_raw) > 0:
                  pixels_gray_body = 0.114 * pixels_body_raw[:, 0] + 0.587 * pixels_body_raw[:, 1] + 0.299 * pixels_body_raw[:, 2]
                  mask_median = np.median(pixels_gray_body)
             else:
                  mask_median = np.median(pixels_gray)
        else:
             # Fallback to full mask if erosion kills it (thin text)
             mask_median = np.median(pixels_gray)

        if bg_mode is not None:
             bg_lum = 0.114 * bg_mode[0] + 0.587 * bg_mode[1] + 0.299 * bg_mode[2]
             # If BG detected, use it.
        else:
             bg_lum = 255.0
             
        # If median is darker than BG, assume we want the darker percentile (core).
        # Check if bg_lum is valid, otherwise use 255 (assume light BG).
        ref_bg = bg_lum
        
        # Add a small buffer? If median is very close to BG...
        if mask_median < (ref_bg - 10): # Add 10 buffer so 245 < 255
             # Text Body is Darker. Sample the darkest core pixels.

             # Text Body is Darker. Sample the darkest core pixels.
             target_lum = np.percentile(pixels_gray, 5)
             mask_core = pixels_gray <= (target_lum + 15)
        else:
             # Text Body is Lighter. Sample the brightest core pixels.
             target_lum = np.percentile(pixels_gray, 95)
             mask_core = pixels_gray >= (target_lum - 15)
             
        pixels_core = pixels[mask_core]
        if len(pixels_core) < 5:
             pixels_core = pixels # Fallback

        # Основной цвет (медиана от "ядра")
        color_bgr = np.median(pixels_core, axis=0).astype(np.uint8)
        

        
        # Проверка на градиент (используем весь набор pixels, чтобы видеть переход)
        has_gradient, grad_info = self._detect_gradient_kmeans(
            roi, text_mask, pixels, bg_colors, coords=coords
        )
        
        hex_color = _bgr_to_hex(int(color_bgr[0]), int(color_bgr[1]), int(color_bgr[2]), 
                                round_extreme=True,
                                near_black=self.config.near_black_threshold,
                                near_white=self.config.near_white_threshold)
                                
        result = {'color': hex_color, 'color_bgr': color_bgr}
        if has_gradient and grad_info:
             s_hex = _bgr_to_hex(int(grad_info['start_color'][0]), int(grad_info['start_color'][1]), int(grad_info['start_color'][2]), round_extreme=True)
             e_hex = _bgr_to_hex(int(grad_info['end_color'][0]), int(grad_info['end_color'][1]), int(grad_info['end_color'][2]), round_extreme=True)
             
             if s_hex != e_hex:
                 # Double check if gradient colors are just AA noise?
                 # If color_bgr is close to BOTH start and end?
                 # Or if start/end are close to BG?
                 result['gradient'] = {
                     'enabled': True,
                     'colors': [s_hex, e_hex],
                     'angle': grad_info['angle']
                 }
        
        return result


    def _detect_gradient_kmeans(
        self,
        roi: np.ndarray,
        mask: np.ndarray,
        pixels_bgr: np.ndarray,
        bg_colors: Optional[np.ndarray] = None,
        coords: Optional[np.ndarray] = None,
    ) -> Tuple[bool, Optional[Dict]]:
        """
        Попытка найти градиент через K-Means (k=2).
        Проверяем, что два кластера достаточно различны по цвету и
        образуют пространственный переход.
        """
        if len(pixels_bgr) < 50:
            return False, None


        # 1. K-Means
        pixels_float = pixels_bgr.astype(np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        ret, labels, centers = cv2.kmeans(pixels_float, 2, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
        
        center0 = centers[0].astype(np.uint8)
        center1 = centers[1].astype(np.uint8)
        
        color_diff = np.linalg.norm(center0.astype(float) - center1.astype(float))
        
        if color_diff < self.config.gradient_threshold:
            return False, None
            
        # 2. Пространственная проверка (Spatial Coherence)
        # Если цвета перемешаны как шум (salt/pepper), это не градиент.
        # Для градиента пиксели класса 0 и класса 1 должны быть геометрически разделены.
        
        # Координаты пикселей
        if coords is None:
             coords = np.column_stack(np.where(mask > 0)) # Y, X
             
        if len(coords) != len(pixels_bgr):
             # Mismatch size (should not happen if logic is correct)
             # Fallback to mask coords if similar size? Or abort?
             if abs(len(coords) - len(pixels_bgr)) > 0:
                  # If we filtered pixels but didn't pass coords, we crash here.
                  # If we are here, it means we rely on passed coords being correct.
                  return False, None
        
        # Центроиды пространственных кластеров
        lbls = labels.flatten()
        coords0 = coords[lbls == 0]
        coords1 = coords[lbls == 1]
        
        if len(coords0) < 10 or len(coords1) < 10:
             return False, None
             
        ctr0 = np.mean(coords0, axis=0)
        ctr1 = np.mean(coords1, axis=0)
        
        centroid_dist = np.linalg.norm(ctr0 - ctr1)
        
        # Нормализуем дистанцию к размеру маски
        y_min, x_min = np.min(coords, axis=0)
        y_max, x_max = np.max(coords, axis=0)
        y_span = y_max - y_min
        x_span = x_max - x_min
        diag = math.sqrt(y_span**2 + x_span**2)
        
        min_centroid_dist = diag * 0.15  # Центроиды должны быть разнесены хотя бы на 15% диагонали
        
        # Check if centers are nearly black/white (noise often happens there)
        # Use luminance or just mean val
        b0 = np.mean(center0)
        b1 = np.mean(center1)
        is_dark = b0 < 40 and b1 < 40
        is_bright = b0 > 215 and b1 > 215
        
        if is_dark or is_bright:
            # For dark/bright, require much larger separation or color diff
            min_centroid_dist *= 2.0
            # Increase strictness for near-black/near-white
            if color_diff < self.config.gradient_threshold * 1.8: # Was 1.5
                 _dlog("_detect_gradient_kmeans:noise", "noise in dark/bright region", {"b0": b0, "b1": b1, "diff": color_diff}, "N")
                 return False, None

        dy = abs(ctr1[0] - ctr0[0])
        dx = abs(ctr1[1] - ctr0[1])
        min_axis_separation = max(y_span, x_span) * 0.05

        self._debug(f"    kmeans: centroid_dist={centroid_dist:.1f}, min={min_centroid_dist:.1f}, diag={diag:.1f}")
        self._debug(f"    kmeans: dy={dy:.1f}, dx={dx:.1f}, min_axis_sep={min_axis_separation:.1f}")

        if centroid_dist < min_centroid_dist:
            _dlog("_detect_gradient_kmeans:centroid", "centroid_dist too small", {"centroid_dist": round(centroid_dist, 2), "min_centroid_dist": round(min_centroid_dist, 2), "diag": round(diag, 2)}, "C")
            return False, None

        # if dy < min_axis_separation and dx < min_axis_separation:
        #    # This check might be too strict for diagonal gradients
        #    pass
        
        # Вычисляем угол градиента (используем исходные dy, dx без abs)
        dy_signed = ctr1[0] - ctr0[0]
        dx_signed = ctr1[1] - ctr0[1]
        angle_rad = math.atan2(dy_signed, dx_signed)
        angle_deg = math.degrees(angle_rad)
        # CSS linear-gradient: 0deg = вверх, 90deg = вправо; atan2 даёт от оси X
        angle_css = 90.0 - angle_deg
        if angle_css < 0:
            angle_css += 360
        if angle_css >= 360:
            angle_css -= 360


        # Цвета градиента: медианы из пространственных крайних зон (не центры K-means)
        # Направление: PCA по форме маски (как StyleDetector) — стабильнее centroid при малом разделении
        coords_centered = coords - coords.mean(axis=0)
        if coords_centered.shape[0] >= 10:
            cov = np.cov(coords_centered.T)
            eigvals, eigvecs = np.linalg.eigh(cov)
            idx = eigvals.argsort()[::-1]
            main_direction = eigvecs[:, idx[0]]
        else:
            main_direction = np.array([ctr1[0] - ctr0[0], ctr1[1] - ctr0[1]], dtype=float)
            main_direction = main_direction / (np.linalg.norm(main_direction) + 1e-9)
        projections = coords_centered @ main_direction
        p10, p90 = np.percentile(projections, 10), np.percentile(projections, 90)
        start_mask = projections <= p10
        end_mask = projections >= p90
        n_start, n_end = int(np.sum(start_mask)), int(np.sum(end_mask))
        # Для вертикального градиента: Y-ось 5%/95% — крайние точки для точных цветов
        y_coord = coords[:, 0]
        y15, y85 = np.percentile(y_coord, 5), np.percentile(y_coord, 95)
        top_mask = y_coord <= y15
        bot_mask = y_coord >= y85
        n_top, n_bot = int(np.sum(top_mask)), int(np.sum(bot_mask))
        colors_arr = pixels_bgr
        # Приоритет: Y-ось (верх/низ) для вертикального градиента — наиболее типичный случай
        use_y_axis = n_top >= 3 and n_bot >= 3
        use_pca = n_start >= 5 and n_end >= 5 and not use_y_axis
        if use_y_axis:
            color_start = np.median(colors_arr[top_mask], axis=0).astype(np.uint8)
            color_end = np.median(colors_arr[bot_mask], axis=0).astype(np.uint8)
        elif use_pca:
            color_start = np.median(colors_arr[start_mask], axis=0).astype(np.uint8)
            color_end = np.median(colors_arr[end_mask], axis=0).astype(np.uint8)
        else:
            color_start = color_end = None
        if color_start is not None and color_end is not None:
            final_diff = float(np.linalg.norm(color_start.astype(float) - color_end.astype(float)))
            if final_diff < self.config.gradient_threshold:
                return False, None
            lab_s = cv2.cvtColor(color_start.reshape(1, 1, 3), cv2.COLOR_BGR2LAB)[0, 0, 0]
            lab_e = cv2.cvtColor(color_end.reshape(1, 1, 3), cv2.COLOR_BGR2LAB)[0, 0, 0]
            swapped = lab_s > lab_e
            if swapped:
                color_start, color_end = color_end.copy(), color_start.copy()
            start_color = color_start
            end_color = color_end
            if use_y_axis:
                angle_css = 0.0 if swapped else 180.0
        else:
            lab0 = cv2.cvtColor(centers[0].reshape(1, 1, 3), cv2.COLOR_BGR2LAB)[0, 0, 0]
            lab1 = cv2.cvtColor(centers[1].reshape(1, 1, 3), cv2.COLOR_BGR2LAB)[0, 0, 0]
            if lab0 <= lab1:
                start_color = centers[0]
                end_color = centers[1]
            else:
                start_color = centers[1]
                end_color = centers[0]

        # #region agent log
        try:
            def _hex(c):
                return "#{:02x}{:02x}{:02x}".format(int(c[2]), int(c[1]), int(c[0]))
            method_used = "y_axis" if use_y_axis else ("pca" if use_pca else "kmeans_fallback")
            with open(r"c:\Users\1\PycharmProjects\ManhwaHelperUI\.cursor\debug.log", "a", encoding="utf-8") as f:
                f.write(json.dumps({"location": "_detect_gradient_kmeans:success", "message": "gradient colors", "data": {"method": method_used, "start_hex": _hex(start_color), "end_hex": _hex(end_color), "color_diff": round(color_diff, 2), "n_top": n_top, "n_bot": n_bot}, "hypothesisId": "OK", "timestamp": time.time() * 1000, "sessionId": "debug-session"}, ensure_ascii=False) + "\n")
        except Exception:
            pass
        # #endregion

        return True, {
            'start_color': start_color.tolist(),
            'end_color': end_color.tolist(),
            'angle': float(angle_css),
        }


    def _analyze_stroke_mask(
        self, roi: np.ndarray, stroke_mask: np.ndarray, bg_colors: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """Обводка: размер (округление вверх), цвет."""
        if np.sum(stroke_mask > 0) < self.config.min_stroke_pixels:
            return {'enabled': False}


        pixels_raw = roi[stroke_mask > 0]


        # Фильтруем пиксели, близкие к фону
        if bg_colors is not None and len(bg_colors) > 0:
            pixels = self._filter_by_background(pixels_raw, bg_colors)
            if len(pixels) < self.config.min_stroke_pixels:
                pixels = pixels_raw
        else:
            pixels = pixels_raw


        color_bgr = _color_from_histogram_mode(pixels)
        thickness = self._estimate_stroke_thickness(stroke_mask)
        thickness_ceil = math.ceil(thickness) if thickness > 0 else 1


        hex_color = _bgr_to_hex(int(color_bgr[0]), int(color_bgr[1]), int(color_bgr[2]),
                                round_extreme=True,
                                near_black=self.config.near_black_threshold,
                                near_white=self.config.near_white_threshold)


        return {
            'enabled': True,
            'color': hex_color,
            'width': float(thickness_ceil),
        }


    def _estimate_stroke_thickness(self, mask: np.ndarray) -> float:
        try:
            dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
            return float(np.mean(dist[mask > 0]))
        except Exception:
            return 1.0


    def _analyze_glow_mask(self, roi: np.ndarray, glow_mask: np.ndarray,
                        text_mask: np.ndarray) -> Dict[str, Any]:
        """
        Свечение: цвет, размер, размах для Photoshop Outer Glow.
        """
        if np.sum(glow_mask > 0) < self.config.min_glow_pixels:
            return {'enabled': False}


        pixels = roi[glow_mask > 0]
        
        # Color Sampling Strategy: Pick color most distinct from Background
        # (Luminance check is insufficient for colored glows on similar luminance BG)
        
        # 1. Estimate BG Color
        bg_candidate_mask = cv2.bitwise_not(cv2.bitwise_or(glow_mask, text_mask))
        
        # Sample Corners (Robust default)
        h, w = roi.shape[:2]
        corners = []
        d = min(5, h//2, w//2)
        if d > 0:
             corners.append(roi[0:d, 0:d])
             corners.append(roi[0:d, w-d:w])
             corners.append(roi[h-d:h, 0:d])
             corners.append(roi[h-d:h, w-d:w])
             corner_pixels = np.concatenate([c.reshape(-1, 3) for c in corners])
             bg_corners = np.median(corner_pixels, axis=0)
        else:
             bg_corners = np.array([255, 255, 255])
             
        if np.sum(bg_candidate_mask) > 1000:
             bg_pixels = roi[bg_candidate_mask > 0]
             bg_mask_median = np.median(bg_pixels, axis=0)
             
             # If Mask Mean is very dark (<=40) and Corners are Light (>=128), prefer Corners
             # This handles cases where mask captures dark outlines/shadows but page is white.
             if np.mean(bg_mask_median) <= 40 and np.mean(bg_corners) >= 128:
                 bg_color_mean = bg_corners
             else:
                 bg_color_mean = bg_mask_median
        else:
             bg_color_mean = bg_corners
             
        # 2. Compute probability/distance of glow pixels being "Foreground"
        # We want pixels furthest from BG.
        pixels_float = pixels.astype(np.float32)
        dists = np.linalg.norm(pixels_float - bg_color_mean, axis=1)
        
        if len(dists) > 0:
             # Pick top 10% furthest pixels (The core of the glow)
             target_dist = np.percentile(dists, 95)
             mask_target = dists >= target_dist
             target_pixels = pixels[mask_target]
             
             if len(target_pixels) < 5:
                  target_pixels = pixels

             color_bgr = np.median(target_pixels, axis=0).astype(np.uint8)
        else:
             color_bgr = np.array([0, 0, 0], dtype=np.uint8)
        
        hex_color = _bgr_to_hex(int(color_bgr[0]), int(color_bgr[1]), int(color_bgr[2]),
                                round_extreme=True,
                                near_black=self.config.near_black_threshold,
                                near_white=self.config.near_white_threshold)


        # Size: максимальное расстояние от текста до границы glow (через distance transform)
        try:
            # Инвертируем text_mask и вычисляем расстояние от каждого пикселя до текста
            text_inv = cv2.bitwise_not(text_mask)
            dist_from_text = cv2.distanceTransform(text_inv, cv2.DIST_L2, 5)


            # Расстояния для пикселей glow
            glow_distances = dist_from_text[glow_mask > 0]
            if len(glow_distances) > 0:
                # Size = 95-й персентиль расстояний (максимальная граница glow от текста)
                size_est = float(np.percentile(glow_distances, 95))
            else:
                size_est = 5.0
        except Exception:
            size_est = 5.0


        # Spread: насколько "плотное" свечение (0% = мягкое, 100% = резкое)
        # Оцениваем через толщину glow маски (distance transform внутри glow)
        try:
            glow_dist = cv2.distanceTransform(glow_mask, cv2.DIST_L2, 5)
            avg_thickness = float(np.mean(glow_dist[glow_mask > 0]))
            # Spread пропорционален отношению толщины к размеру
            if size_est > 0:
                spread_ratio = avg_thickness / size_est
                spread = min(100.0, max(0.0, spread_ratio * 50.0))  # 50% множитель
            else:
                spread = 0.0
        except Exception:
            spread = 0.0


        # Ограничения для Photoshop
        size_final = max(1, min(250, math.ceil(size_est)))
        spread_final = max(0.0, min(100.0, spread))


        self._debug(f"    glow analysis: dist_max={size_est:.1f}, size={size_final}, spread={spread_final:.1f}%")


        return {
            'enabled': True,
            'color': hex_color,
            'size': float(size_final),
            'spread': float(spread_final),
        }
        
    def _rescue_stroke(
        self,
        roi: np.ndarray,
        text_mask: np.ndarray,
        text_color: Optional[np.ndarray],
        bg_colors: np.ndarray
    ) -> Optional[Dict]:
        """Попытка найти обводку, если YOLO её пропустил."""
        # #region agent log
        import json
        import time
        def _dlog(loc, msg, d, hid):
            try:
                with open(r"c:\Users\1\PycharmProjects\ManhwaHelperUI\.cursor\debug.log", "a", encoding="utf-8") as f:
                    f.write(json.dumps({"location": loc, "message": msg, "data": d, "hypothesisId": hid, "timestamp": time.time() * 1000, "sessionId": "debug-session"}, ensure_ascii=False) + "\n")
            except Exception:
                pass
        # #endregion


        if not self.config.rescue_stroke.get('enabled', True):
            return None

        if np.sum(text_mask > 0) < 10:
            return None
            
        # 1. Look at ring around text
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)) 
        dilated = cv2.dilate(text_mask, kernel, iterations=2) 
        ring_mask = cv2.bitwise_and(dilated, cv2.bitwise_not(text_mask))
        
        n_ring = np.sum(ring_mask > 0)
        if n_ring < 10:
             return None
             
        pixels = roi[ring_mask > 0]
        
        # 2. Filter out background pixels
        if len(bg_colors) > 0:
             bg_mode_filter = _color_from_histogram_mode(bg_colors)
             pixels_filtered = self._filter_by_background(pixels, bg_colors)
             n_filtered = len(pixels_filtered)
             
             # RATIO CHECK: If most pixels were filtered (background), it's likely just noise/AA
             if n_ring > 0:
                 fill_ratio = n_filtered / float(n_ring)
             else:
                 fill_ratio = 0.0

             # HYBRID CHECK: Allow low ratio if High Contrast (e.g. White Stroke on Black Text)
             # But reject low ratio if Low Contrast (e.g. AA noise)
             ratio_threshold = 0.20
             
             # Calculate diff early for threshold decision? No, calculate later.
             # We set a hard floor for ratio.
             if fill_ratio < 0.17: 
                 return None

             if n_filtered > 10:
                  pixels = pixels_filtered
             else:
                  # Too few pixels remaining
                  return None
                  
             
        # 3. Check consistency
        median_color = np.median(pixels, axis=0)
        std_dev = np.std(pixels, axis=0)
        max_std = float(np.max(std_dev))
        
        if max_std > 80: # Raised to 80 for ocr_67249 (std 69)
             return None
             
        # 4. Check diff from text color
        if text_color is not None:
             # Calculate Peak Color (Furthest from Text)
             diffs = np.linalg.norm(pixels - text_color, axis=1)
             target_diff = np.percentile(diffs, 90)
             mask_peak = diffs >= target_diff
             peak_pixels = pixels[mask_peak]
             if len(peak_pixels) < 5: peak_pixels = pixels
             
             median_color = np.median(peak_pixels, axis=0) # Update median_color to Peak
             diff = float(np.linalg.norm(median_color - text_color))
             
             # Thickness Check to reject AA
             dist_map = cv2.distanceTransform(ring_mask, cv2.DIST_L2, 3)
             max_thickness = float(np.max(dist_map))
             
             # Dynamic Ratio/Diff Check
             if diff < 100 and fill_ratio < 0.20:
                 # Low contrast AND low ratio -> Likely Noise
                 return None
                 
             if max_thickness < 1.5:
                 # Too thin -> Likely AA
                 return None

             # Increase threshold to avoid false positives on Anti-Aliasing
             if diff < 30: # Was 15
                 return None
        else:
             median_color = np.median(pixels, axis=0)
             pass
        
        # Snap to White if very bright (e.g. #E0E0E0 -> #FFFFFF)
        if np.mean(median_color) > 220:
             median_color = np.array([255, 255, 255], dtype=np.uint8)
                  
        return {
            'enabled': True,
            'color': _bgr_to_hex(int(median_color[0]), int(median_color[1]), int(median_color[2])),
            'size': 2, # Estimate
            'position': 'outside'
        }


    def _rescue_glow(self, roi: np.ndarray, text_mask: np.ndarray, stroke_data: Optional[Dict], bg_colors: np.ndarray) -> Optional[Dict]:
        """Попытка найти свечение, если YOLO его пропустил."""
        # #region agent log
        import json
        import time
        def _dlog(loc, msg, d, hid):
            try:
                with open(r"c:\Users\1\PycharmProjects\ManhwaHelperUI\.cursor\debug.log", "a", encoding="utf-8") as f:
                    f.write(json.dumps({"location": loc, "message": msg, "data": d, "hypothesisId": hid, "timestamp": time.time() * 1000, "sessionId": "debug-session"}, ensure_ascii=False) + "\n")
            except Exception:
                pass
        # #endregion

        if np.sum(text_mask > 0) < 10:
             return None
            
        iterations = 1
        if stroke_data and stroke_data.get('enabled'):
             iterations = 3 
             
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        base_mask = cv2.dilate(text_mask, kernel, iterations=iterations)
        
        # Glow ring = Outer - Base
        outer_mask = cv2.dilate(base_mask, kernel, iterations=6) 
        glow_ring = cv2.bitwise_and(outer_mask, cv2.bitwise_not(base_mask))
        
        if np.sum(glow_ring > 0) < 50:
             return None
             
        pixels = roi[glow_ring > 0]
        
        try:
             # Use KMeans to separate Glow from BG
             pixels_float = pixels.astype(np.float32)
             criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
             ret, labels, centers = cv2.kmeans(pixels_float, 2, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
             
             glow_color = None
             if len(bg_colors) > 0:
                  bg_dom = _color_from_histogram_mode(bg_colors)
                  d0 = np.linalg.norm(centers[0] - bg_dom)
                  d1 = np.linalg.norm(centers[1] - bg_dom)
                  
                  if d0 > d1:
                      fg_idx = 0
                      fg_diff = float(d0)
                  else:
                      fg_idx = 1
                      fg_diff = float(d1)
                  
                  glow_share = np.sum(labels == fg_idx) / len(labels)
                  # _dlog("_rescue_glow:kmeans", "check", {"fg_diff": fg_diff, "glow_share": float(glow_share), "d0": float(d0), "d1": float(d1)}, "G1")
                  # print(f"DEBUG_GLOW: diff={fg_diff:.2f}, share={glow_share:.2f}, d0={d0:.2f}, d1={d1:.2f}")

                  # Cap fg_diff to avoid false positives on distinct objects/shadows
                  if fg_diff > 100: # Was > 20. But 240 is too high. 100 seems safe for "Glow".
                       return None

                  if fg_diff > 20 and glow_share >= 0.15: 
                      # Refinement: Instead of mean center, pick the "Peak" of the glow (furthest from BG).
                      # This fixes washed out glows (e.g. ocr_1120) where the glow fades to white.
                      
                      fg_mask = (labels == fg_idx).flatten()
                      glow_pixels_sub = pixels_float[fg_mask]
                      
                      if len(glow_pixels_sub) > 0:
                           # Calculate distances of all glow pixels from BG
                           dists = np.linalg.norm(glow_pixels_sub - bg_dom, axis=1)
                           # Pick 90th percentile (robust peak)
                           target_dist = np.percentile(dists, 90)
                           # Get pixels close to this peak distance
                           peak_mask = dists >= target_dist
                           peak_pixels = glow_pixels_sub[peak_mask]
                           
                           glow_color = np.median(peak_pixels, axis=0)
                      else:
                           glow_color = centers[fg_idx]
                            
                      # Remove debug print
                      # print(f"DEBUG_GLOW: diff={fg_diff:.2f}, share={glow_share:.2f}, d0={d0:.2f}, d1={d1:.2f}")
              
             else:
                  glow_color = np.median(pixels, axis=0)

             if glow_color is not None:
                 _dlog("_rescue_glow:success", "found glow", {"color": glow_color.tolist()}, "G_OK")
                 return {
                    'enabled': True,
                    'color': _bgr_to_hex(int(glow_color[0]), int(glow_color[1]), int(glow_color[2])),
                    'size': 10,
                    'opacity': 75,
                    'spread': 10
                 }
             return None
             
        except Exception as e:
             _dlog("_rescue_glow:error", "exception", {"error": str(e)}, "ERR")
             return None
