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
from typing import Dict, Any, Optional, Tuple
from dataclasses import dataclass, field


try:
    from legacy_loss_patch import patch_ultralytics_losses
    patch_ultralytics_losses()
except Exception:
    pass
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO = None
    YOLO_AVAILABLE = False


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



@dataclass
class YOLOStyleDetectorConfig:
    """Настройки для калибровки детектора стилей (без перезапуска)."""
    gradient_threshold: float = 30.0  # Минимальная разница цветов для градиента
    near_black_threshold: int = 30  # RGB < N -> округлить до #000000
    near_white_threshold: int = 225  # RGB > N -> округлить до #FFFFFF
    segment_conf: float = 0.05  # Confidence для YOLO-seg
    min_text_pixels: int = 20  # Минимум пикселей текста для анализа
    min_stroke_pixels: int = 10  # Минимум пикселей обводки
    min_glow_pixels: int = 20  # Минимум пикселей свечения
    debug_save_seg: bool = True  # Сохранять в debug_seg/ картинки входа модели + маска класса 0
    debug_console: bool = True  # Подробный вывод в консоль
    bg_margin_px: int = 3  # Расширение маски для определения фона (пиксели)
    bg_color_threshold: float = 35.0  # Порог близости к фону (Евклидово расстояние в BGR)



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


    DEFAULT_MODEL_PATH = r"C:\Users\1\PycharmProjects\ManhwaHelperUI\manhwa_models\manhwa_segment_v1_large.pt"
    _debug_seg_counter: int = 0


    def __init__(self, model_path: Optional[str] = None, config: Optional[YOLOStyleDetectorConfig] = None):
        self.config = config or YOLOStyleDetectorConfig()
        self.model_path = model_path or self.DEFAULT_MODEL_PATH
        self._model = None
        self._sr_model = None  # Super Resolution модель (lazy load)
        self._sr_scale = 0  # Текущий масштаб SR модели


        if not YOLO_AVAILABLE:
            print("[YOLOStyleDetector] WARNING: ultralytics not installed.")
            return
        if not os.path.exists(self.model_path):
            print(f"[YOLOStyleDetector] WARNING: Model not found: {self.model_path}")
            return
        try:
            self._model = YOLO(self.model_path)
            print(f"[YOLOStyleDetector] Loaded: {self.model_path}")
        except Exception as e:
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


    def detect_styles(self, full_image: np.ndarray, bbox: Tuple[int, int, int, int]) -> Dict[str, Any]:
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
            stroke_mask = cv2.bitwise_and(stroke_mask_raw, cv2.bitwise_not(text_mask))
            stroke_px = int(np.sum(stroke_mask > 0))
            if stroke_px < self.config.min_stroke_pixels:
                self._debug(f"  stroke excluded: {stroke_px}px < min {self.config.min_stroke_pixels}")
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
        if text_px_count >= self.config.min_text_pixels:
            text_styles = self._analyze_text_mask(roi_used, text_mask, bg_colors)
            result['text_color'] = text_styles.get('color', '#000000')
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
        if stroke_mask is not None:
            stroke_bg = self._get_background_colors(
                roi_used, stroke_mask, glow_mask_raw, None, include_ring_around_target=True
            )
            stroke_styles = self._analyze_stroke_mask(roi_used, stroke_mask, stroke_bg)
            if stroke_styles.get('enabled'):
                result['stroke'] = stroke_styles
                self._debug(f"  STROKE: color={stroke_styles.get('color')}, width={stroke_styles.get('width')}")


        # Свечение (класс 2)
        if glow_mask is not None:
            glow_styles = self._analyze_glow_mask(roi_used, glow_mask, text_mask)
            if glow_styles.get('enabled'):
                result['glow'] = glow_styles
                self._debug(f"  GLOW: color={glow_styles.get('color')}, size={glow_styles.get('size')}, spread={glow_styles.get('spread')}")


        return result


    def _prepare_model_input(self, roi: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int, float]:
        """
        Подготавливает ROI для модели: upscale малых изображений или center-crop больших.
        Для малых ROI используется Super Resolution (ESPCN) или INTER_CUBIC для более чёткой маски.
        Returns: (model_input, roi_original, imgsz, scale_factor)
            model_input — изображение для модели
            roi_original — исходный roi для анализа цветов
            imgsz — размер для параметра imgsz модели (кратен 32, ≤640)
            scale_factor — коэффициент масштабирования (для обратного преобразования маски)
        """
        h, w = roi.shape[:2]
        sz = MODEL_INPUT_SIZE


        # Случай: ROI меньше 640 — делаем upscale
        if h < sz and w < sz:
            # Вычисляем оптимальный масштаб: результат ближе к кратному 32, но не больше 640
            max_dim = max(h, w)
            best_scale = 1
            best_imgsz = ((max_dim + 31) // 32) * 32  # Округляем вверх до кратного 32


            for scale in [2, 3, 4]:
                scaled_dim = max_dim * scale
                if scaled_dim > sz:
                    break
                # imgsz кратен 32
                imgsz_candidate = ((scaled_dim + 31) // 32) * 32
                if imgsz_candidate <= sz:
                    best_scale = scale
                    best_imgsz = imgsz_candidate


            if best_scale > 1:
                upscaled = self._upscale_image(roi, best_scale)
            else:
                upscaled = roi.copy()
                best_imgsz = ((max(h, w) + 31) // 32) * 32


            best_imgsz = max(32, min(sz, best_imgsz))
            return upscaled, roi, best_imgsz, float(best_scale)


        # Случай: ROI больше или равен 640 — center-crop
        if h > sz or w > sz:
            x_off = max(0, (w - sz) // 2)
            y_off = max(0, (h - sz) // 2)
            x2 = min(w, x_off + sz)
            y2 = min(h, y_off + sz)
            roi_content = roi[y_off:y2, x_off:x2]
            return roi_content, roi_content, sz, 1.0


        # ROI ровно 640x640
        return roi, roi, sz, 1.0


    def _upscale_image(self, img: np.ndarray, scale: int) -> np.ndarray:
        """Апскейлит изображение с использованием Super Resolution или INTER_CUBIC."""
        if DNN_SUPERRES_AVAILABLE and scale in [2, 3, 4]:
            try:
                if self._sr_model is None or self._sr_scale != scale:
                    self._sr_model = _dnn_superres.DnnSuperResImpl_create()
                    # Используем ESPCN — быстрая модель
                    model_name = f"ESPCN_x{scale}.pb"
                    model_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                    model_path = os.path.join(model_dir, "manhwa_models", model_name)
                    if os.path.exists(model_path):
                        self._sr_model.readModel(model_path)
                        self._sr_model.setModel("espcn", scale)
                        self._sr_scale = scale
                        print(f"[YOLOStyleDetector] Loaded SR model: {model_name}")
                    else:
                        print(f"[YOLOStyleDetector] SR model not found: {model_path}, using INTER_CUBIC")
                        self._sr_model = None


                if self._sr_model is not None:
                    return self._sr_model.upsample(img)
            except Exception as e:
                print(f"[YOLOStyleDetector] SR upscale error: {e}, using INTER_CUBIC")


        # Fallback: обычный ресайз с INTER_CUBIC
        new_h, new_w = img.shape[0] * scale, img.shape[1] * scale
        return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)


    def _run_segment(self, roi: np.ndarray) -> Tuple[Dict[int, np.ndarray], np.ndarray]:
        """
        Запускает YOLO-seg на вырезанной области детекции.
        ROI — область бабла. Upscale для малых изображений, center-crop для больших.
        Returns: (class_masks, roi_used) — маски и ROI для анализа цветов.
        """
        if self._model is None:
            return {}, roi


        try:
            model_input, roi_original, imgsz, scale_factor = self._prepare_model_input(roi)
            im_h, im_w = model_input.shape[:2]
            orig_h, orig_w = roi_original.shape[:2]


            res = self._model(
                model_input,
                conf=self.config.segment_conf,
                verbose=False,
                retina_masks=True,
                imgsz=imgsz,
            )
            if not res or len(res) == 0:
                return {}, roi_original
            r = res[0]
            if r.boxes is None or len(r.boxes) == 0:
                return {}, roi_original
            if r.masks is None or r.masks.data is None:
                return {}, roi_original


            masks_data = r.masks.data
            class_masks: Dict[int, np.ndarray] = {}
            mask_class0_full: Optional[np.ndarray] = None  # Маска класса 0 в координатах model_input


            for idx, box in enumerate(r.boxes):
                cls_id = int(box.cls[0].item()) if box.cls is not None else 0
                if idx >= len(masks_data):
                    continue
                mask_t = masks_data[idx].cpu().numpy()
                # Приводим маску к размеру model_input
                if mask_t.shape != (im_h, im_w):
                    mask_full = (cv2.resize(mask_t, (im_w, im_h), interpolation=cv2.INTER_LINEAR) > 0.5
                            ).astype(np.uint8) * 255
                else:
                    mask_full = (mask_t > 0.5).astype(np.uint8) * 255


                # Приводим маску к размеру оригинального ROI (учитываем scale_factor)
                if scale_factor > 1.0:
                    # Уменьшаем маску обратно до размера roi_original
                    mask_for_roi = cv2.resize(mask_full, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
                else:
                    # Center-crop: маска уже в нужном масштабе
                    mask_for_roi = mask_full[:orig_h, :orig_w]
                    if mask_for_roi.shape[:2] != (orig_h, orig_w):
                        mask_for_roi = cv2.resize(mask_for_roi, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)


                if cls_id not in class_masks:
                    class_masks[cls_id] = np.zeros((orig_h, orig_w), dtype=np.uint8)
                class_masks[cls_id] = np.maximum(class_masks[cls_id], mask_for_roi)


                if cls_id == 0:
                    if mask_class0_full is None:
                        mask_class0_full = mask_full.copy()
                    else:
                        mask_class0_full = np.maximum(mask_class0_full, mask_full)


            if self.config.debug_save_seg and mask_class0_full is not None and np.sum(mask_class0_full > 0) > 0:
                self._save_debug_seg(model_input, mask_class0_full)


            return class_masks, roi_original
        except Exception as e:
            print(f"[YOLOStyleDetector] Segment error: {e}")
            return {}, roi


    def _get_background_colors(
        self,
        roi: np.ndarray,
        target_mask: np.ndarray,
        neighbor_mask1: Optional[np.ndarray],
        neighbor_mask2: Optional[np.ndarray],
        include_ring_around_target: bool = False,
    ) -> np.ndarray:
        """
        Определяет фоновые цвета для фильтрации при анализе целевой маски.
        Логика:
        1. Если есть соседние маски (обводка/свечение) — берём их пиксели как фон.
        2. Если include_ring_around_target — добавляем кольцо bg_margin_px вокруг целевой маски (как для текста).
        3. Иначе, если соседей нет — расширяем целевую маску на bg_margin_px и берём пиксели снаружи.
        Возвращает массив BGR цветов фона (может быть пустым).
        """
        bg_pixels = []

        # 1. Собираем пиксели из соседних масок
        if neighbor_mask1 is not None and np.sum(neighbor_mask1 > 0) > 0:
            bg_pixels.append(roi[neighbor_mask1 > 0])
        if neighbor_mask2 is not None and np.sum(neighbor_mask2 > 0) > 0:
            bg_pixels.append(roi[neighbor_mask2 > 0])

        # 2. Кольцо bg_margin_px вокруг целевой маски (та же логика, что для вычитания фона у текста)
        margin = self.config.bg_margin_px
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (margin * 2 + 1, margin * 2 + 1))
        dilated = cv2.dilate(target_mask, kernel, iterations=1)
        ring_mask = cv2.bitwise_and(dilated, cv2.bitwise_not(target_mask))
        if include_ring_around_target and np.sum(ring_mask > 0) > 0:
            bg_pixels.append(roi[ring_mask > 0])
        # 3. Если соседей не было и кольцо не запрошено — используем кольцо как единственный фон
        elif not bg_pixels and np.sum(ring_mask > 0) > 0:
            bg_pixels.append(roi[ring_mask > 0])

        if bg_pixels:
            return np.vstack(bg_pixels)
        return np.array([], dtype=np.uint8).reshape(0, 3)


    def _filter_by_background(
        self, pixels_bgr: np.ndarray, bg_colors: np.ndarray
    ) -> np.ndarray:
        """
        Отфильтровывает пиксели, близкие к фоновым цветам.
        Возвращает только пиксели, не похожие на фон.
        """
        if len(bg_colors) == 0 or len(pixels_bgr) == 0:
            return pixels_bgr


        threshold = self.config.bg_color_threshold


        # Вычисляем доминирующий цвет фона (мода)
        bg_dominant = _color_from_histogram_mode(bg_colors)


        # Расстояние каждого пикселя до доминирующего цвета фона
        distances = np.linalg.norm(
            pixels_bgr.astype(np.float32) - bg_dominant.astype(np.float32),
            axis=1
        )


        # Оставляем пиксели, далёкие от фона
        keep_mask = distances > threshold
        filtered = pixels_bgr[keep_mask]


        # Если отфильтровали слишком много — возвращаем оригинал
        if len(filtered) < self.config.min_text_pixels:
            return pixels_bgr


        return filtered


    def _save_debug_seg(self, model_input: np.ndarray, mask_class0: np.ndarray) -> None:
        """Сохраняет model_input с полупрозрачной маской класса 0 в debug_seg/."""
        try:
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            out_dir = os.path.join(project_root, "debug_seg")
            os.makedirs(out_dir, exist_ok=True)
            YOLOSegmentStyleDetector._debug_seg_counter += 1
            path = os.path.join(out_dir, f"seg_{YOLOSegmentStyleDetector._debug_seg_counter:05d}.png")


            overlay_color = (0, 255, 255)  # BGR cyan
            alpha = 0.4
            vis = model_input.copy()
            mask_bool = mask_class0 > 0
            vis[mask_bool] = (
                (1 - alpha) * vis[mask_bool].astype(np.float32)
                + alpha * np.array(overlay_color, dtype=np.float32)
            ).astype(np.uint8)
            cv2.imwrite(path, vis)
        except Exception as e:
            print(f"[YOLOStyleDetector] debug save failed: {e}")


    def _analyze_text_mask(
        self, roi: np.ndarray, text_mask: np.ndarray, bg_colors: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """Анализ маски текста: градиент или сплошной цвет (с округлением чёрный/белый)."""
        cfg = self.config
        nb, nw = cfg.near_black_threshold, cfg.near_white_threshold


        pixels_bgr_raw = roi[text_mask > 0]
        if len(pixels_bgr_raw) < cfg.min_text_pixels:
            return {'color': '#000000'}


        # Фильтруем пиксели, близкие к фону
        if bg_colors is not None and len(bg_colors) > 0:
            pixels_bgr = self._filter_by_background(pixels_bgr_raw, bg_colors)
            self._debug(f"    text filter: {len(pixels_bgr_raw)}px -> {len(pixels_bgr)}px after bg removal")
        else:
            pixels_bgr = pixels_bgr_raw


        if len(pixels_bgr) < cfg.min_text_pixels:
            self._debug(f"    text filter: too few pixels after filter, using raw")
            pixels_bgr = pixels_bgr_raw


        # Градиент: фильтруем фон чтобы не брать цвета с соседних пикселей маски
        has_gradient, grad_info = self._detect_gradient_kmeans(
            roi, text_mask, pixels_bgr_raw, bg_colors=bg_colors
        )
        if has_gradient and grad_info:
            c1 = grad_info.get('start_color', [0, 0, 0])
            c2 = grad_info.get('end_color', [0, 0, 0])
            angle = grad_info.get('angle', 90.0)
            self._debug(f"    gradient detected: c1={c1}, c2={c2}, angle={angle:.1f}")
            if len(c1) != 3:
                c1 = [0, 0, 0]
            if len(c2) != 3:
                c2 = [0, 0, 0]
            return {
                'color': _bgr_to_hex(c1[0], c1[1], c1[2], round_extreme=True, near_black=nb, near_white=nw),
                'gradient': {
                    'enabled': True,
                    'colors': [
                        _bgr_to_hex(c1[0], c1[1], c1[2], round_extreme=True, near_black=nb, near_white=nw),
                        _bgr_to_hex(c2[0], c2[1], c2[2], round_extreme=True, near_black=nb, near_white=nw),
                    ],
                    'angle': float(angle),
                },
            }


        main_color = _color_from_histogram_mode(pixels_bgr)
        hex_color = _bgr_to_hex(int(main_color[0]), int(main_color[1]), int(main_color[2]),
                                round_extreme=True, near_black=nb, near_white=nw)
        self._debug(f"    static color: {hex_color}")
        return {'color': hex_color}


    def _detect_gradient_kmeans(
        self,
        roi: np.ndarray,
        mask: np.ndarray,
        pixels_bgr: np.ndarray,
        bg_colors: Optional[np.ndarray] = None,
    ) -> Tuple[bool, Optional[Dict]]:
        """
        Определяет наличие градиента через K-Means кластеризацию.
        K=2: центры кластеров должны различаться на gradient_threshold.
        Дополнительные условия (иначе сплошной текст + антиалиасинг даёт ложный градиент):
        - баланс кластеров: оба ≥ 15% пикселей;
        - пространственная разделённость: центроиды кластеров далеко друг от друга
        (≥ 25% диагонали маски) — у градиента тёмная и светлая зоны разделены,
        у антиалиасинга — пиксели перемешаны.
        """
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

        coords = np.column_stack(np.where(mask > 0))
        if len(coords) < 20 or len(pixels_bgr) < 20:
            _dlog("_detect_gradient_kmeans:entry", "too few pixels", {"n_coords": len(coords), "n_pixels": len(pixels_bgr)}, "E")
            return False, None

        # Исключаем пиксели фона (маска сегментации захватывает соседние пиксели)
        if bg_colors is not None and len(bg_colors) > 0:
            # Добавляем пиксели вне маски (фон пузыря), чтобы отфильтровать bleed
            outside = roi[mask == 0]
            if len(outside) > 500:
                step = max(1, len(outside) // 500)
                outside = outside[::step][:500]
            bg_all = np.vstack([bg_colors, outside]) if len(outside) > 0 else bg_colors
            bg_dominant = _color_from_histogram_mode(bg_all)
            thresh = min(28, self.config.bg_color_threshold)
            dists = np.linalg.norm(pixels_bgr.astype(np.float32) - bg_dominant.astype(np.float32), axis=1)
            keep = dists > thresh
            n_before = len(coords)
            coords = coords[keep]
            pixels_bgr = pixels_bgr[keep]
            if len(coords) < self.config.min_text_pixels:
                coords = np.column_stack(np.where(mask > 0))
                pixels_bgr = roi[mask > 0]
            else:
                self._debug(f"    gradient: filtered bg {n_before} -> {len(coords)} px")

        _dlog("_detect_gradient_kmeans:entry", "entered", {"n_coords": len(coords), "n_pixels": len(pixels_bgr)}, "D")

        pixels_float = pixels_bgr.astype(np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
        try:
            _, labels, centers = cv2.kmeans(
                pixels_float, 2, None, criteria, 3, cv2.KMEANS_PP_CENTERS
            )
        except Exception as ex:
            _dlog("_detect_gradient_kmeans:kmeans", "kmeans exception", {"error": str(ex)}, "F")
            return False, None

        centers = centers.astype(np.uint8)
        color_diff = np.linalg.norm(centers[0].astype(float) - centers[1].astype(float))
        thresh = self.config.gradient_threshold
        self._debug(f"    kmeans: centers diff={color_diff:.1f}, threshold={thresh}")
        if color_diff < thresh:
            _dlog("_detect_gradient_kmeans:color_diff", "color_diff below threshold", {"color_diff": round(color_diff, 2), "threshold": thresh, "c0": centers[0].tolist(), "c1": centers[1].tolist()}, "A")
            return False, None

        # Баланс кластеров: оба должны содержать значимую долю пикселей
        lbl0 = labels.ravel() == 0
        lbl1 = labels.ravel() == 1
        n0, n1 = int(np.sum(lbl0)), int(np.sum(lbl1))
        total = n0 + n1
        min_share = 0.15
        share0, share1 = n0 / total, n1 / total
        self._debug(f"    kmeans: cluster balance={share0:.2f}/{share1:.2f}, min={min_share}")
        if n0 < total * min_share or n1 < total * min_share:
            _dlog("_detect_gradient_kmeans:balance", "cluster balance fail", {"share0": round(share0, 3), "share1": round(share1, 3), "min_share": min_share, "n0": n0, "n1": n1}, "B")
            return False, None

        # Пространственная разделённость: центроиды должны быть далеко
        coords0 = coords[lbl0]
        coords1 = coords[lbl1]
        if len(coords0) < 2 or len(coords1) < 2:
            _dlog("_detect_gradient_kmeans:coords", "too few coords per cluster", {"len0": len(coords0), "len1": len(coords1)}, "E")
            return False, None

        ctr0 = np.mean(coords0, axis=0)
        ctr1 = np.mean(coords1, axis=0)
        centroid_dist = np.sqrt((ctr1[0] - ctr0[0]) ** 2 + (ctr1[1] - ctr0[1]) ** 2)
        y_span = coords[:, 0].max() - coords[:, 0].min()
        x_span = coords[:, 1].max() - coords[:, 1].min()
        diag = np.sqrt(y_span ** 2 + x_span ** 2) + 1e-6

        # Сильный градиент (color_diff >> порога) — пропускаем пространственные проверки
        strong_gradient = color_diff >= 2.0 * self.config.gradient_threshold
        if not strong_gradient:
            # 5% диагонали — допустимо для компактного градиентного текста (ранее 15% было слишком строго)
            min_centroid_dist = diag * 0.048
            dy = abs(ctr1[0] - ctr0[0])
            dx = abs(ctr1[1] - ctr0[1])
            min_axis_separation = max(y_span, x_span) * 0.05

            self._debug(f"    kmeans: centroid_dist={centroid_dist:.1f}, min={min_centroid_dist:.1f}, diag={diag:.1f}")
            self._debug(f"    kmeans: dy={dy:.1f}, dx={dx:.1f}, min_axis_sep={min_axis_separation:.1f}")

            if centroid_dist < min_centroid_dist:
                _dlog("_detect_gradient_kmeans:centroid", "centroid_dist too small", {"centroid_dist": round(centroid_dist, 2), "min_centroid_dist": round(min_centroid_dist, 2), "diag": round(diag, 2)}, "C")
                return False, None

            if dy < min_axis_separation and dx < min_axis_separation:
                self._debug(f"    kmeans: insufficient axis separation")
                _dlog("_detect_gradient_kmeans:axis_sep", "insufficient axis separation", {"dy": round(dy, 2), "dx": round(dx, 2), "min_axis_sep": round(min_axis_separation, 2)}, "C")
                return False, None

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
        Photoshop параметры:
        - Size: 0-250 px (типично 5-30)
        - Spread: 0-100% (типично 0-20%)
        """
        if np.sum(glow_mask > 0) < self.config.min_glow_pixels:
            return {'enabled': False}


        pixels = roi[glow_mask > 0]
        color_bgr = np.median(pixels, axis=0).astype(np.uint8)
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
