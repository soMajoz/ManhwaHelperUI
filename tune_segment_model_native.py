# -*- coding: utf-8 -*-
"""
YOLOv8 Segmentation Model Tuning Script (Native API)
Использует нативный API ultralytics без SAHI
"""

import os
import sys
import time
import json
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple
import cv2
import numpy as np

try:
    from ultralytics import YOLO
except ImportError:
    print("[ERROR] ultralytics not installed. Run: pip install ultralytics")
    sys.exit(1)

# Алгоритмический рефайнмент масок (не требует внешних библиотек)

# Импорты для продвинутого рефайнмента
try:
    from sklearn.cluster import KMeans
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("[WARNING] sklearn not available. K-Means clustering will be disabled.")
    print("[WARNING] Install with: pip install scikit-learn")

try:
    import pydensecrf.densecrf as dcrf
    from pydensecrf.utils import unary_from_softmax, create_pairwise_bilateral, create_pairwise_gaussian
    DENSECRF_AVAILABLE = True
except ImportError:
    DENSECRF_AVAILABLE = False
    print("[WARNING] pydensecrf not available. CRF refinement will use GrabCut fallback.")
    print("[WARNING] Install with: pip install pydensecrf")

# Импорт PaddleOCR для нейросетевой сегментации
try:
    from paddleocr import PaddleOCR
    PADDLEOCR_AVAILABLE = True
except ImportError:
    PADDLEOCR_AVAILABLE = False
    print("[WARNING] PaddleOCR not available. PaddleRefiner will be disabled.")
    print("[WARNING] Install with: pip install paddleocr")

# Патчим ultralytics для загрузки старых моделей
try:
    from legacy_loss_patch import patch_ultralytics_losses
    patch_ultralytics_losses()
except ImportError:
    print("[WARNING] legacy_loss_patch.py not found, old models may not load")
except Exception as e:
    print(f"[WARNING] Failed to apply legacy patch: {e}")


class CharacterMerger:
    """
    Объединяет детектированные буквы в слова
    """

    def __init__(self, space_threshold_multiplier: float = 1.5):
        """
        Args:
            space_threshold_multiplier: Множитель для определения пробела
                                       (расстояние > avg_width * multiplier = пробел)
        """
        self.space_threshold_multiplier = space_threshold_multiplier

    def merge_characters(self, detections: List[Dict]) -> List[Dict]:
        """
        Объединить буквы в слова

        Args:
            detections: Список детекций букв с координатами

        Returns:
            Список объединенных слов (боксов)
        """
        if not detections:
            return []

        # Вычисляем среднюю ширину символа для определения пробелов
        avg_char_width = np.mean([d['w'] for d in detections])
        space_threshold = avg_char_width * self.space_threshold_multiplier

        print(f"[Merger] Avg char width: {avg_char_width:.1f}px, space threshold: {space_threshold:.1f}px")

        # Сортируем детекции по строкам (Y), затем по позиции в строке (X)
        sorted_dets = sorted(detections, key=lambda d: (d['y'], d['x']))

        # Группируем по строкам (близкие по Y)
        lines = []
        current_line = [sorted_dets[0]]

        for det in sorted_dets[1:]:
            # Проверяем вертикальное перекрытие с ЛЮБОЙ буквой в текущей строке
            # (а не только с последней - важно для наслоенных букв!)
            has_overlap = False

            for line_char in current_line:
                y_overlap = self._calc_vertical_overlap(line_char, det)

                # Если перекрытие > 30% высоты - это та же строка
                if y_overlap > 0.3:
                    has_overlap = True
                    break

            if has_overlap:
                current_line.append(det)
            else:
                # Новая строка
                lines.append(current_line)
                current_line = [det]

        if current_line:
            lines.append(current_line)

        print(f"[Merger] Found {len(lines)} text lines")

        # Объединяем буквы в слова для каждой строки
        merged_words = []

        for line_idx, line in enumerate(lines):
            # Сортируем буквы в строке слева направо
            line = sorted(line, key=lambda d: d['x'])

            current_word = [line[0]]

            for char in line[1:]:
                # Проверяем связь с ЛЮБОЙ буквой в текущем слове (не только с последней!)
                should_merge = False

                for word_char in current_word:
                    # Проверяем горизонтальное перекрытие (для наслоенных букв)
                    h_overlap = self._calc_horizontal_overlap(word_char, char)

                    # Если буквы наслаиваются по горизонтали > 10% - точно одно слово
                    if h_overlap > 0.1:
                        should_merge = True
                        break

                    # Расстояние между буквами (горизонтальное)
                    # От конца word_char до начала char
                    distance = char['x'] - (word_char['x'] + word_char['w'])

                    # Если расстояние меньше порога - это одно слово
                    if distance < space_threshold:
                        should_merge = True
                        break

                if should_merge:
                    current_word.append(char)
                else:
                    # Пробел! Сохраняем текущее слово и начинаем новое
                    merged_words.append(self._merge_chars_to_bbox(current_word, line_idx))
                    current_word = [char]

            # Сохраняем последнее слово в строке
            if current_word:
                merged_words.append(self._merge_chars_to_bbox(current_word, line_idx))

        print(f"[Merger] Merged {len(detections)} characters into {len(merged_words)} words")

        return merged_words

    def _calc_vertical_overlap(self, box1: Dict, box2: Dict) -> float:
        """Вычислить вертикальное перекрытие двух боксов (0-1)"""
        y1_min = box1['y']
        y1_max = box1['y'] + box1['h']
        y2_min = box2['y']
        y2_max = box2['y'] + box2['h']

        overlap_start = max(y1_min, y2_min)
        overlap_end = min(y1_max, y2_max)
        overlap_height = max(0, overlap_end - overlap_start)

        min_height = min(box1['h'], box2['h'])

        return overlap_height / min_height if min_height > 0 else 0

    def _calc_horizontal_overlap(self, box1: Dict, box2: Dict) -> float:
        """Вычислить горизонтальное перекрытие двух боксов (0-1)"""
        x1_min = box1['x']
        x1_max = box1['x'] + box1['w']
        x2_min = box2['x']
        x2_max = box2['x'] + box2['w']

        overlap_start = max(x1_min, x2_min)
        overlap_end = min(x1_max, x2_max)
        overlap_width = max(0, overlap_end - overlap_start)

        min_width = min(box1['w'], box2['w'])

        return overlap_width / min_width if min_width > 0 else 0

    def _merge_chars_to_bbox(self, chars: List[Dict], line_idx: int) -> Dict:
        """Объединить список букв в один bbox с поддержкой наклона"""
        if not chars:
            return None

        # Находим границы объединенного бокса
        min_x = min(c['x'] for c in chars)
        min_y = min(c['y'] for c in chars)
        max_x = max(c['x'] + c['w'] for c in chars)
        max_y = max(c['y'] + c['h'] for c in chars)

        # Усредняем confidence
        avg_conf = np.mean([c['confidence'] for c in chars])

        # Вычисляем rotated bbox для всего слова на основе углов обычных bbox букв
        rotated_box = None
        angle = 0.0

        # Собираем все углы обычных bbox букв
        all_points = []
        for char in chars:
            # 4 угла обычного bbox
            x, y, w, h = char['x'], char['y'], char['w'], char['h']
            all_points.append([x, y])
            all_points.append([x + w, y])
            all_points.append([x + w, y + h])
            all_points.append([x, y + h])

        # Вычисляем минимальный повернутый прямоугольник для всего слова
        if len(all_points) >= 4:
            try:
                points_array = np.array(all_points, dtype=np.int32)
                rect = cv2.minAreaRect(points_array)
                box_points = cv2.boxPoints(rect)

                rotated_box = [[int(pt[0]), int(pt[1])] for pt in box_points]
                angle = rect[2]
            except Exception as e:
                # Если не удалось - используем обычный bbox
                rotated_box = None

        return {
            'x': min_x,
            'y': min_y,
            'w': max_x - min_x,
            'h': max_y - min_y,
            'confidence': avg_conf,
            'num_chars': len(chars),
            'line_idx': line_idx,
            'rotated_box': rotated_box,  # Повернутый bbox для слова
            'angle': angle,  # Угол наклона слова
            'chars': chars  # Список букв, входящих в слово (для объединения масок)
        }


class AlgorithmicRefiner:
    """
    Алгоритмический рефайнмент масок через гибридный подход (Adaptive + OTSU)
    Использует "мыльную" маску YOLO как карту поиска, а реальные границы берет из изображения
    Гибридный подход работает как с тонким, так и с жирным текстом
    """

    def __init__(self,
                 dilate_kernel_size: int = 5,
                 dilate_iterations: int = 4,
                 adaptive_block_size: int = 15,
                 adaptive_c: int = 8,
                 otsu_blur_size: int = 3,
                 clean_kernel_size: int = 2):
        """
        Args:
            dilate_kernel_size: Размер ядра для расширения маски YOLO (по умолчанию 5)
            dilate_iterations: Количество итераций расширения (по умолчанию 4)
                ВНИМАНИЕ: Большое значение (4+) расширяет зону поиска на ~20-25 пикселей.
                Если соседний текст (например, SFX звуки) прилипает к баблам,
                уменьшите до 2-3.
            adaptive_block_size: Размер блока для Adaptive Threshold (по умолчанию 15)
            adaptive_c: Константа вычитания для Adaptive Threshold (по умолчанию 8)
            otsu_blur_size: Размер ядра Gaussian Blur для OTSU (по умолчанию 3)
            clean_kernel_size: Размер ядра для очистки шума (по умолчанию 2)
        """
        self.dilate_kernel_size = dilate_kernel_size
        self.dilate_iterations = dilate_iterations
        self.adaptive_block_size = adaptive_block_size
        self.adaptive_c = adaptive_c
        self.otsu_blur_size = otsu_blur_size
        self.clean_kernel_size = clean_kernel_size

        print(f"[AlgorithmicRefiner] Initialized with Hybrid Approach:")
        print(f"  - Dilate kernel: {dilate_kernel_size}x{dilate_kernel_size}, iterations: {dilate_iterations}")
        print(f"  - Adaptive Threshold: block_size={adaptive_block_size}, C={adaptive_c} (for thin text)")
        print(f"  - OTSU Threshold: blur_size={otsu_blur_size} (for bold text)")
        print(f"  - Clean kernel: {clean_kernel_size}x{clean_kernel_size}")

    def refine_mask_algorithm(self, image: np.ndarray, yolo_mask: np.ndarray) -> np.ndarray:
        """
        Универсальный гибридный рефайнмент маски (Adaptive + OTSU),
        реализующий стратегию "двухпроходного объединения", описанную тобой:

        - ВЕТКА 1 (Adaptive): для тонкого текста и градиентов
        - ВЕТКА 2 (Otsu): для жирного текста и теней
        - СИНТЕЗ: OR(Adaptive, Otsu) даёт лучшее из двух миров
        - Финальная обрезка по маске YOLO (с расширением), чтобы не срезать края

        Args:
            image: BGR изображение (кроп бабла или страницы)
            yolo_mask: Маска от YOLO (uint8, 0-255), где есть "мыльный" текст

        Returns:
            Улучшенная маска (uint8, 0-255)
        """
        if image is None or yolo_mask is None:
            return None

        if image.shape[:2] != yolo_mask.shape[:2]:
            print(f"[AlgorithmicRefiner] Warning: Image shape {image.shape[:2]} != mask shape {yolo_mask.shape}")
            return yolo_mask

        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

            # --- ВЕТКА 1: Для тонкого текста и градиентов (Adaptive) ---
            # Хорошо ловит края, но дырявит жирные буквы
            block_size = self.adaptive_block_size
            if block_size % 2 == 0:
                block_size += 1  # blockSize должен быть нечетным

            mask_adaptive = cv2.adaptiveThreshold(
                gray,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV,
                block_size,
                self.adaptive_c,
            )

            # --- ВЕТКА 2: Для жирного текста и теней (Otsu) ---
            # Хорошо заливает пятна, но может пропустить тонкие штрихи
            blur = cv2.GaussianBlur(gray, (self.otsu_blur_size, self.otsu_blur_size), 0)
            _, mask_otsu = cv2.threshold(
                blur,
                0,
                255,
                cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
            )

            # --- СИНТЕЗ (Smart Merge) ---
            # Логика:
            # 1. Если Adaptive нашел контур, а Otsu нашел заливку -> берем Otsu (он чище).
            # 2. Если Otsu ничего не нашел (слишком тонко), а Adaptive нашел -> берем Adaptive.
            #
            # Простое объединение через OR даёт лучшее из двух миров:
            # - Otsu заполняет "дырки" внутри букв, которые создал Adaptive.
            # - Adaptive восстанавливает тонкие "хвостики", которые съел Otsu.
            combined_mask = cv2.bitwise_or(mask_adaptive, mask_otsu)

            # Чистка результата (Морфология OPEN)
            # Удаляем шум (точки), но аккуратно
            kernel_clean = np.ones((self.clean_kernel_size, self.clean_kernel_size), np.uint8)
            combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel_clean)

            # Финальная обрезка по маске YOLO
            # (расширяем YOLO маску сильно, чтобы не срезать края)
            kernel_dilate = np.ones((self.dilate_kernel_size, self.dilate_kernel_size), np.uint8)
            loose_yolo = cv2.dilate(yolo_mask, kernel_dilate, iterations=self.dilate_iterations)

            final_mask = cv2.bitwise_and(combined_mask, loose_yolo)

            return final_mask

        except Exception as e:
            print(f"[AlgorithmicRefiner] Error refining mask (universal hybrid): {e}")
            import traceback
            traceback.print_exc()
            # В случае ошибки возвращаем исходную маску, чтобы не потерять детекцию
            return yolo_mask

    def refine_detection(self, image: np.ndarray, bbox: Tuple[int, int, int, int],
                           yolo_mask: np.ndarray = None) -> np.ndarray:
        """
        Улучшить границы детекции алгоритмическим методом

        Args:
            image: Изображение (BGR)
            bbox: Bounding box (x, y, w, h)
            yolo_mask: Маска от YOLO для этой детекции (опционально)

        Returns:
            Улучшенная маска в координатах оригинального изображения (binary, uint8) или None если не удалось
        """
        try:
            x, y, w, h = bbox
            img_h, img_w = image.shape[:2]

            # Вырезаем кроп с padding для лучшей работы
            padding = max(w, h) * 0.2  # 20% padding
            x1 = max(0, int(x - padding))
            y1 = max(0, int(y - padding))
            x2 = min(img_w, int(x + w + padding))
            y2 = min(img_h, int(y + h + padding))

            crop = image[y1:y2, x1:x2]

            if crop.size == 0 or crop.shape[0] < 10 or crop.shape[1] < 10:
                return None

            # Создаем начальную маску из bbox (относительно кропа)
            crop_x = x - x1
            crop_y = y - y1
            initial_mask = np.zeros((crop.shape[0], crop.shape[1]), dtype=np.uint8)
            initial_mask[crop_y:crop_y+h, crop_x:crop_x+w] = 255

            # Если есть маска от YOLO, используем её, иначе используем bbox маску
            if yolo_mask is not None:
                # Вырезаем соответствующую часть из yolo_mask
                mask_crop = yolo_mask[y1:y2, x1:x2]
                if mask_crop.shape == initial_mask.shape:
                    initial_mask = mask_crop

            # Применяем алгоритмический рефайнмент
            refined_mask_crop = self.refine_mask_algorithm(crop, initial_mask)

            if refined_mask_crop is None:
                return None

            # Создаем маску для всего изображения
            mask_full = np.zeros((img_h, img_w), dtype=np.uint8)
            crop_h, crop_w = refined_mask_crop.shape
            mask_full[y1:y1+crop_h, x1:x1+crop_w] = refined_mask_crop

            return mask_full

        except Exception as e:
            print(f"[AlgorithmicRefiner] Error refining detection: {e}")
            import traceback
            traceback.print_exc()
            return None

    def refine_detection_from_mask(self, image: np.ndarray, bbox: Tuple[int, int, int, int],
                                   initial_mask: np.ndarray = None) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        """
        Улучшить границы детекции и обновить bbox на основе улучшенной маски

        Args:
            image: Изображение (BGR)
            bbox: Исходный bounding box (x, y, w, h)
            initial_mask: Начальная маска от YOLO (опционально)

        Returns:
            (улучшенная_маска, обновленный_bbox) или (None, bbox) если не удалось
        """
        mask = self.refine_detection(image, bbox, initial_mask)

        if mask is None:
            return None, bbox

        # Находим обновленный bbox на основе маски
        coords = np.column_stack(np.where(mask > 0))
        if len(coords) == 0:
            return mask, bbox

        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)

        new_bbox = (int(x_min), int(y_min), int(x_max - x_min), int(y_max - y_min))

        return mask, new_bbox


class PaddleRefiner:
    """
    Нейросетевая сегментация текста с использованием PaddleOCR v3.x (DBNet)
    Использует новый API согласно официальной документации
    """
    
    def __init__(
        self,
        use_gpu: bool = True,
        lang: str = 'en',
        text_det_thresh: float = 0.3,
        text_det_box_thresh: float = 0.6,
        dilation_iter: int = 0,
        dilation_kernel_size: int = 3,
        use_supersampling: bool = True,
        supersample_scale: int = 2,
        use_hybrid_approach: bool = True,
        use_adaptive_threshold: bool = True
    ):
        """
        Args:
            use_gpu: Использовать GPU для PaddleOCR
            lang: Язык для детекции ('en', 'korean', и т.д.)
            text_det_thresh: Порог для пикселей детекции (по умолчанию 0.3)
            text_det_box_thresh: Порог для боксов детекции (по умолчанию 0.6)
            dilation_iter: Количество итераций расширения (0 = без расширения для максимальной точности)
            dilation_kernel_size: Размер ядра для расширения (по умолчанию 3)
            use_supersampling: Использовать суперсэмплинг для более точных краев (по умолчанию True)
            supersample_scale: Масштаб суперсэмплинга (2-4, по умолчанию 2)
            use_hybrid_approach: Использовать гибридный подход (PaddleOCR ROI + пороговая обработка) для точной маски пикселей
            use_adaptive_threshold: Использовать адаптивный порог (True) или Otsu (False) в гибридном подходе
        """
        self.dilation_iter = dilation_iter
        self.dilation_kernel_size = dilation_kernel_size
        self.use_supersampling = use_supersampling
        self.supersample_scale = max(1, min(4, supersample_scale))  # Ограничиваем 1-4
        self.use_hybrid_approach = use_hybrid_approach
        self.use_adaptive_threshold = use_adaptive_threshold
        self.ocr = None
        
        if not PADDLEOCR_AVAILABLE:
            print("[PaddleRefiner] PaddleOCR not available, cannot initialize")
            return
        
        try:
            print(f"[PaddleRefiner] Initializing PaddleOCR v3.x (GPU={use_gpu}, lang={lang})...")
            # Новый синтаксис PaddleOCR v3.x согласно документации
            # https://www.paddleocr.ai/latest/en/version3.x/pipeline_usage/OCR.html
            # Используем только параметры из официального API
            device_str = "gpu:0" if use_gpu else "cpu"
            
            # Базовые параметры согласно документации
            # Используем только параметры, указанные в официальном API
            # https://www.paddleocr.ai/latest/en/version3.x/pipeline_usage/OCR.html
            self.ocr = PaddleOCR(
                lang=lang,
                device=device_str,
                # Отключаем ненужные модули для детекции
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False
            )
            
            # Параметры детекции сохраняем для возможного использования в будущем
            # В текущей версии API они не передаются напрямую
            self.text_det_thresh = text_det_thresh
            self.text_det_box_thresh = text_det_box_thresh
            print("[PaddleRefiner] PaddleOCR v3.x initialized successfully")
        except Exception as e:
            print(f"[PaddleRefiner] Failed to initialize PaddleOCR: {e}")
            import traceback
            traceback.print_exc()
            self.ocr = None
    
    @staticmethod
    def polys_to_mask(h: int, w: int, polys: List, value: int = 255) -> np.ndarray:
        """
        Преобразует список полигонов в бинарную маску с защитой формы массива.
        Максимально точная растеризация полигонов.
        
        Args:
            h: Высота маски
            w: Ширина маски
            polys: Список полигонов (каждый - numpy array или list точек)
            value: Значение для заливки (по умолчанию 255)
            
        Returns:
            Бинарная маска (uint8)
        """
        mask = np.zeros((h, w), dtype=np.uint8)
        for poly in polys:
            try:
                # Конвертируем в numpy array
                p = np.asarray(poly, dtype=np.int32)
                
                # Проверяем форму: должен быть (n, 2) где n >= 3
                if p.ndim != 2 or p.shape[1] != 2 or p.shape[0] < 3:
                    continue
                
                # Правильный формат для cv2.fillPoly: reshape(-1, 1, 2)
                p_reshaped = p.reshape(-1, 1, 2)
                cv2.fillPoly(mask, [p_reshaped], value)
            except Exception as e:
                print(f"[PaddleRefiner] Error in polys_to_mask: {e}")
                continue
        return mask
    
    @staticmethod
    def get_real_text_mask(image: np.ndarray, dt_polys: List, use_adaptive: bool = True) -> np.ndarray:
        """
        Гибридный подход: использует PaddleOCR полигоны как ROI, 
        затем применяет пороговую обработку для получения точной маски пикселей текста.
        
        Args:
            image: Изображение (BGR или grayscale)
            dt_polys: Список полигонов от PaddleOCR
            use_adaptive: Использовать адаптивный порог (True) или Otsu (False)
            
        Returns:
            Точная бинарная маска текста (uint8, 0-255)
        """
        h, w = image.shape[:2]
        
        # 1. Создаем маску регионов от PaddleOCR (ROI)
        mask_regions = np.zeros((h, w), dtype=np.uint8)
        for poly in dt_polys:
            try:
                pts = np.asarray(poly, dtype=np.int32)
                if pts.ndim == 2 and pts.shape[1] == 2 and pts.shape[0] >= 3:
                    pts_reshaped = pts.reshape((-1, 1, 2))
                    cv2.fillPoly(mask_regions, [pts_reshaped], 255)
            except Exception as e:
                print(f"[PaddleRefiner] Error processing polygon in get_real_text_mask: {e}")
                continue
        
        # Если нет регионов, возвращаем пустую маску
        if np.sum(mask_regions) == 0:
            return mask_regions
        
        # 2. Конвертируем изображение в grayscale если нужно
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # 3. Применяем пороговую обработку для выделения пикселей текста
        if use_adaptive:
            # Адаптивный порог - лучше для градиентного фона
            mask_pixels = cv2.adaptiveThreshold(
                gray, 255, 
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                cv2.THRESH_BINARY_INV, 
                15, 5
            )
        else:
            # Otsu - хорош для черного текста на светлом фоне
            _, mask_pixels = cv2.threshold(
                gray, 0, 255, 
                cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
            )
        
        # 4. Пересекаем: Текст = (Пиксели текста) И (Регион от PaddleOCR)
        # Используем mask_regions как маску для bitwise_and
        final_mask = cv2.bitwise_and(mask_pixels, mask_pixels, mask=mask_regions)
        
        return final_mask
    
    def refine_detection(
        self,
        image: np.ndarray,
        bbox: Tuple[int, int, int, int],
        yolo_mask: np.ndarray = None
    ) -> np.ndarray:
        """
        Уточнение границ детекции с помощью PaddleOCR (DBNet)
        Исправленная версия с обходом ошибки совместимости numpy через временные файлы.
        
        Args:
            image: Полное изображение (BGR)
            bbox: Bounding box (x, y, w, h) в координатах image
            yolo_mask: Маска от YOLO (опционально, не используется)
            
        Returns:
            Улучшенная маска в координатах оригинального изображения (binary, uint8) или None если не удалось
        """
        if self.ocr is None:
            return None
        
        try:
            x, y, w, h = bbox
            img_h, img_w = image.shape[:2]
            
            # 1. Вырезаем кроп с padding
            padding = max(w, h) * 0.1
            x1 = max(0, int(x - padding))
            y1 = max(0, int(y - padding))
            x2 = min(img_w, int(x + w + padding))
            y2 = min(img_h, int(y + h + padding))
            
            crop = image[y1:y2, x1:x2]
            
            if crop.size == 0 or crop.shape[0] < 10 or crop.shape[1] < 10:
                return None
            
            # 2. WORKAROUND: Сохраняем кроп во временный файл
            # Это обходит ошибку "truth value of an array" внутри Paddle
            results = None
            with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
                tmp_path = tmp.name
                try:
                    cv2.imwrite(tmp_path, crop)
                    # Новый синтаксис PaddleOCR v3.x: используем predict()
                    # Согласно документации: result = ocr.predict(path)
                    # Используем только базовый вызов без дополнительных параметров
                    results = self.ocr.predict(tmp_path)
                except Exception as e:
                    print(f"[PaddleRefiner] OCR error: {e}")
                    import traceback
                    traceback.print_exc()
                finally:
                    # Обязательно удаляем временный файл
                    if os.path.exists(tmp_path):
                        try:
                            os.remove(tmp_path)
                        except:
                            pass

            if results is None or len(results) == 0:
                return None
            
            # 3. Создаем маску
            crop_h, crop_w = crop.shape[:2]
            mask_crop = np.zeros((crop_h, crop_w), dtype=np.uint8)
            found_any = False
            
            # Согласно документации PaddleOCR v3.x:
            # predict() возвращает список объектов Result
            # Каждый Result имеет атрибут dt_polys - список numpy массивов с полигонами
            # dt_polys: List[numpy.ndarray] - каждый полигон shape (4, 2), dtype int16
            
            # Берем первый результат (для одного изображения)
            result_obj = results[0]
            
            # Получаем dt_polys из результата
            # Согласно документации: https://www.paddleocr.ai/latest/en/version3.x/pipeline_usage/OCR.html
            # Result объект имеет атрибут json (словарь) и атрибут dt_polys
            dt_polys = None
            
            # Способ 1: Прямой доступ к атрибуту dt_polys (если доступен)
            if hasattr(result_obj, 'dt_polys'):
                try:
                    dt_polys = result_obj.dt_polys
                except:
                    pass
            
            # Способ 2: Через json атрибут (согласно документации)
            if (dt_polys is None or len(dt_polys) == 0) and hasattr(result_obj, 'json'):
                try:
                    json_data = result_obj.json
                    if isinstance(json_data, dict):
                        # Проверяем разные возможные ключи
                        dt_polys = json_data.get('dt_polys', [])
                        if not dt_polys:
                            # Может быть вложено в res
                            res_data = json_data.get('res', {})
                            if isinstance(res_data, dict):
                                dt_polys = res_data.get('dt_polys', [])
                except:
                    pass
            
            # Способ 3: Если результат - словарь напрямую
            if (dt_polys is None or len(dt_polys) == 0) and isinstance(result_obj, dict):
                dt_polys = result_obj.get('dt_polys', [])
                if not dt_polys:
                    res_data = result_obj.get('res', {})
                    if isinstance(res_data, dict):
                        dt_polys = res_data.get('dt_polys', [])
            
            if dt_polys is None or len(dt_polys) == 0:
                return None
            
            # 3. Преобразуем полигоны в маску с максимальной точностью
            # Сначала создаем ROI маску из полигонов (для дебага и гибридного подхода)
            mask_roi = self.polys_to_mask(crop_h, crop_w, dt_polys, 255)
            
            # Вариант A: Гибридный подход (PaddleOCR ROI + пороговая обработка) - для точной маски пикселей
            if self.use_hybrid_approach:
                # Используем PaddleOCR только для определения ROI, 
                # а точную маску получаем через пороговую обработку
                mask_crop = self.get_real_text_mask(crop, dt_polys, use_adaptive=self.use_adaptive_threshold)
                found_any = np.any(mask_crop > 0)
            
            # Вариант B: Прямая растеризация полигонов (с суперсэмплингом или без)
            elif self.use_supersampling and self.supersample_scale > 1:
                # Суперсэмплинг для более точных краев
                scale = self.supersample_scale
                h_super = crop_h * scale
                w_super = crop_w * scale
                
                # Масштабируем полигоны
                polys_super = []
                for poly in dt_polys:
                    try:
                        p = np.asarray(poly, dtype=np.float32)
                        if p.ndim == 2 and p.shape[1] == 2 and p.shape[0] >= 3:
                            # Масштабируем координаты
                            p_scaled = (p * scale).astype(np.int32)
                            polys_super.append(p_scaled)
                    except:
                        continue
                
                if len(polys_super) > 0:
                    # Создаем маску в увеличенном масштабе
                    mask_super = self.polys_to_mask(h_super, w_super, polys_super, 255)
                    
                    # Уменьшаем до исходного размера с INTER_AREA для сохранения качества
                    mask_crop = cv2.resize(mask_super, (crop_w, crop_h), interpolation=cv2.INTER_AREA)
                    
                    # Порогуем для получения бинарной маски
                    _, mask_crop = cv2.threshold(mask_crop, 127, 255, cv2.THRESH_BINARY)
                    found_any = True
                else:
                    found_any = False
            else:
                # Обычная растеризация без суперсэмплинга
                mask_crop = self.polys_to_mask(crop_h, crop_w, dt_polys, 255)
                found_any = np.any(mask_crop > 0)
            
            if not found_any:
                return None
            
            # ===== ВРЕМЕННЫЙ ДЕБАГ: Сохраняем mask_crop и ROI отдельно =====
            # Дебаг до любых bbox-операций/рефайна
            try:
                import time
                debug_dir = os.path.join(os.getcwd(), "debug_paddle_mask")
                os.makedirs(debug_dir, exist_ok=True)
                timestamp = int(time.time() * 1000)
                
                # 1. Сохраняем ROI маску (полигоны от PaddleOCR)
                debug_roi_path = os.path.join(debug_dir, f"mask_roi_{timestamp}.png")
                cv2.imwrite(debug_roi_path, mask_roi)
                
                # 2. Визуализация ROI: кроп изображения + наложенная ROI маска
                debug_roi_vis_path = os.path.join(debug_dir, f"mask_roi_vis_{timestamp}.png")
                vis_roi = crop.copy()
                roi_colored = np.zeros_like(vis_roi)
                roi_colored[mask_roi > 0] = [0, 255, 0]  # Зеленый цвет для ROI
                vis_roi = cv2.addWeighted(vis_roi, 0.7, roi_colored, 0.3, 0)
                cv2.imwrite(debug_roi_vis_path, vis_roi)
                
                # 3. Сохраняем финальную маску (mask_crop)
                debug_path = os.path.join(debug_dir, f"mask_crop_raw_{timestamp}.png")
                cv2.imwrite(debug_path, mask_crop)
                
                # 4. Визуализация финальной маски: кроп изображения + наложенная финальная маска
                debug_vis_path = os.path.join(debug_dir, f"mask_crop_vis_{timestamp}.png")
                vis_img = crop.copy()
                # Накладываем маску красным цветом с прозрачностью
                mask_colored = np.zeros_like(vis_img)
                mask_colored[mask_crop > 0] = [0, 0, 255]  # Красный цвет для финальной маски
                vis_img = cv2.addWeighted(vis_img, 0.7, mask_colored, 0.3, 0)
                cv2.imwrite(debug_vis_path, vis_img)
                
                # 5. Комбинированная визуализация: ROI (зеленый) + финальная маска (красный)
                debug_combined_path = os.path.join(debug_dir, f"mask_combined_{timestamp}.png")
                vis_combined = crop.copy()
                # ROI - зеленый
                roi_colored_combined = np.zeros_like(vis_combined)
                roi_colored_combined[mask_roi > 0] = [0, 255, 0]
                # Финальная маска - красный
                mask_colored_combined = np.zeros_like(vis_combined)
                mask_colored_combined[mask_crop > 0] = [0, 0, 255]
                # Накладываем оба
                vis_combined = cv2.addWeighted(vis_combined, 0.6, roi_colored_combined, 0.2, 0)
                vis_combined = cv2.addWeighted(vis_combined, 1.0, mask_colored_combined, 0.3, 0)
                cv2.imwrite(debug_combined_path, vis_combined)
                
                # Выводим информацию
                roi_area = np.sum(mask_roi > 0)
                mask_area = np.sum(mask_crop > 0)
                crop_area = crop_h * crop_w
                roi_coverage = (roi_area / crop_area * 100) if crop_area > 0 else 0
                mask_coverage = (mask_area / crop_area * 100) if crop_area > 0 else 0
                print(f"[PaddleRefiner DEBUG] ROI mask saved: {debug_roi_path}")
                print(f"[PaddleRefiner DEBUG] ROI vis saved: {debug_roi_vis_path}")
                print(f"[PaddleRefiner DEBUG] Final mask saved: {debug_path}")
                print(f"[PaddleRefiner DEBUG] Final mask vis saved: {debug_vis_path}")
                print(f"[PaddleRefiner DEBUG] Combined vis saved: {debug_combined_path}")
                print(f"[PaddleRefiner DEBUG] ROI stats: area={roi_area}px, coverage={roi_coverage:.2f}%")
                print(f"[PaddleRefiner DEBUG] Final mask stats: area={mask_area}px, coverage={mask_coverage:.2f}%")
                print(f"[PaddleRefiner DEBUG] dt_polys count: {len(dt_polys)}")
                print(f"[PaddleRefiner DEBUG] Hybrid approach: {self.use_hybrid_approach}")
            except Exception as e:
                print(f"[PaddleRefiner DEBUG] Failed to save debug images: {e}")
                import traceback
                traceback.print_exc()
            # ===== КОНЕЦ ВРЕМЕННОГО ДЕБАГА =====
            
            # 4. Опциональное расширение маски (по умолчанию отключено для максимальной точности)
            # dilation_iter=0 означает без расширения - максимальная точность контура
            if self.dilation_iter > 0:
                kernel = np.ones((self.dilation_kernel_size, self.dilation_kernel_size), np.uint8)
                mask_crop = cv2.dilate(mask_crop, kernel, iterations=self.dilation_iter)
            
            # 5. Вставляем кроп обратно в полный размер
            mask_full = np.zeros((img_h, img_w), dtype=np.uint8)
            mask_full[y1:y1+crop_h, x1:x1+crop_w] = mask_crop
            
            return mask_full
            
        except Exception as e:
            print(f"[PaddleRefiner] Critical error: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def refine_detection_from_mask(
        self,
        image: np.ndarray,
        bbox: Tuple[int, int, int, int],
        initial_mask: np.ndarray = None
    ) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        """
        Уточнить границы детекции и обновить bbox на основе улучшенной маски
        
        Args:
            image: Изображение (BGR)
            bbox: Исходный bounding box (x, y, w, h)
            initial_mask: Начальная маска (опционально, не используется)
            
        Returns:
            (улучшенная_маска, обновленный_bbox) или (None, bbox) если не удалось
        """
        mask = self.refine_detection(image, bbox, initial_mask)
        
        if mask is None:
            return None, bbox
        
        # Находим обновленный bbox на основе маски
        coords = np.column_stack(np.where(mask > 0))
        if len(coords) == 0:
            return mask, bbox
        
        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)
        
        new_bbox = (int(x_min), int(y_min), int(x_max - x_min), int(y_max - y_min))
        
        return mask, new_bbox


class ManhwaTextRefiner:
    """
    Продвинутый рефайнмент текста для манхвы с поддержкой glow эффектов
    Использует гибридный подход: Adaptive Threshold + Color Clustering + CRF/GrabCut
    """
    
    def __init__(
        self,
        use_kmeans: bool = True,
        use_crf: bool = True,
        kmeans_k: int = 3,
        crf_iterations: int = 5,
        crf_xy_std: float = 3.0,
        crf_rgb_std: float = 3.0,
        crf_compat: float = 3.0,
        grabcut_iterations: int = 5,
        adaptive_block_size: int = 15,
        adaptive_c: int = 8,
        otsu_blur_size: int = 3,
        morph_close_kernel: int = 3,
        morph_close_iterations: int = 2,
        noise_removal_size: int = 2
    ):
        """
        Args:
            use_kmeans: Использовать K-Means для разделения цветов текста и glow
            use_crf: Использовать CRF для уточнения границ (если False - использует GrabCut)
            kmeans_k: Количество кластеров для K-Means (2-3: текст, glow, фон)
            crf_iterations: Количество итераций CRF
            crf_xy_std: Стандартное отклонение для пространственных признаков CRF
            crf_rgb_std: Стандартное отклонение для цветовых признаков CRF
            crf_compat: Совместимость для CRF
            grabcut_iterations: Количество итераций GrabCut (если CRF недоступен)
            adaptive_block_size: Размер блока для Adaptive Threshold
            adaptive_c: Константа вычитания для Adaptive Threshold
            otsu_blur_size: Размер ядра Gaussian Blur для OTSU
            morph_close_kernel: Размер ядра для Morph Close
            morph_close_iterations: Количество итераций Morph Close
            noise_removal_size: Размер ядра для удаления шума
        """
        self.use_kmeans = use_kmeans and SKLEARN_AVAILABLE
        self.use_crf = use_crf and DENSECRF_AVAILABLE
        self.kmeans_k = kmeans_k
        self.crf_iterations = crf_iterations
        self.crf_xy_std = crf_xy_std
        self.crf_rgb_std = crf_rgb_std
        self.crf_compat = crf_compat
        self.grabcut_iterations = grabcut_iterations
        self.adaptive_block_size = adaptive_block_size
        self.adaptive_c = adaptive_c
        self.otsu_blur_size = otsu_blur_size
        self.morph_close_kernel = morph_close_kernel
        self.morph_close_iterations = morph_close_iterations
        self.noise_removal_size = noise_removal_size
        
        print(f"[ManhwaTextRefiner] Initialized:")
        print(f"  - K-Means: {'Enabled' if self.use_kmeans else 'Disabled'} (k={kmeans_k})")
        print(f"  - CRF: {'Enabled' if self.use_crf else 'Disabled (using GrabCut)'}")
        print(f"  - Adaptive Threshold: block_size={adaptive_block_size}, C={adaptive_c}")
        print(f"  - OTSU: blur_size={otsu_blur_size}")
    
    def refine_with_glow_separation(
        self,
        image: np.ndarray,
        yolo_mask: np.ndarray,
        detect_glow: bool = True
    ) -> np.ndarray:
        """
        Рефайнмент с разделением текста и glow эффекта
        
        Args:
            image: BGR изображение
            yolo_mask: Грубая маска от YOLO
            detect_glow: Автоматически определять и отделять glow от основного текста
            
        Returns:
            Уточненная маска (только glyph body, без glow)
        """
        if image is None or yolo_mask is None:
            return None
        
        if image.shape[:2] != yolo_mask.shape[:2]:
            print(f"[ManhwaTextRefiner] Warning: Image shape mismatch")
            return yolo_mask
        
        try:
            if detect_glow and self.use_kmeans:
                # Шаг 1: Color Clustering для разделения текста и glow
                text_mask, glow_mask = self._separate_text_from_glow(image, yolo_mask)
                
                # Шаг 2: Adaptive Thresholding (три ветки: Adaptive, OTSU, Morph Gradient)
                threshold_mask = self._adaptive_threshold_refinement(image, yolo_mask)
                
                # Шаг 3: БОЛЕЕ МЯГКОЕ объединение для сохранения полного glyph body
                # Используем OR вместо AND для захвата всех пикселей текста
                # Это сохраняет края букв, которые могут быть потеряны при строгом пересечении
                combined_mask = cv2.bitwise_or(text_mask, threshold_mask)
                
                # ОЧЕНЬ МЯГКОЕ исключение glow: защищаем все области близкие к тексту
                # Расширяем text_mask для защиты краев и контуров
                kernel_protect = np.ones((3, 3), np.uint8)
                protected_area = cv2.dilate(text_mask, kernel_protect, iterations=3)  # Увеличено с 2 до 3
                
                # Исключаем только те области glow, которые далеко от текста
                # Это защищает края букв и черные контуры от удаления
                glow_to_remove = cv2.bitwise_and(glow_mask, cv2.bitwise_not(protected_area))
                combined_mask = cv2.bitwise_and(combined_mask, cv2.bitwise_not(glow_to_remove))
                
                # Если после фильтрации маска все еще слишком маленькая, используем еще более мягкий подход
                # Используем OR text_mask и threshold_mask, практически без исключения glow
                if np.sum(combined_mask > 0) < np.sum(text_mask > 0) * 0.6:  # Увеличено с 0.5 до 0.6
                    # Еще более мягкий fallback: используем OR и исключаем только очень далекий glow
                    combined_mask = cv2.bitwise_or(text_mask, threshold_mask)
                    # Расширяем еще больше для защиты всех краев
                    protected_area = cv2.dilate(text_mask, kernel_protect, iterations=4)  # Увеличено с 2 до 4
                    glow_to_remove = cv2.bitwise_and(glow_mask, cv2.bitwise_not(protected_area))
                    combined_mask = cv2.bitwise_and(combined_mask, cv2.bitwise_not(glow_to_remove))
            else:
                # Без glow detection: используем только threshold
                combined_mask = self._adaptive_threshold_refinement(image, yolo_mask)
            
            # Шаг 4: CRF или GrabCut для уточнения границ
            if self.use_crf:
                refined_mask = self._crf_refinement(image, combined_mask, yolo_mask)
            else:
                refined_mask = self._grabcut_refinement(image, combined_mask, yolo_mask)
            
            # Проверяем, что рефайнмент вернул валидную маску
            if refined_mask is None or np.sum(refined_mask > 0) == 0:
                # Если рефайнмент не удался, используем combined_mask
                print("[ManhwaTextRefiner] Refinement returned empty mask, using combined_mask")
                refined_mask = combined_mask
            
            # Шаг 5: Морфологическая очистка
            refined_mask = self._morphological_cleanup(refined_mask)
            
            # Шаг 5.5: Удаление дырок в буквах (A, B, D, E, O, P, R)
            # Заполняем только внешние контуры, не внутренние дырки
            refined_mask = self._remove_holes_in_letters(refined_mask)
            
            # Шаг 5.6: Разделение слипшихся букв
            # Анализируем контуры и разделяем по узким перешейкам
            refined_mask = self._separate_stuck_letters(refined_mask, min_width=5)
            
            # Шаг 6: Финальное расширение для захвата всех краев и контуров
            # Это гарантирует, что мы захватываем полный glyph body, включая края букв
            # Но делаем это аккуратно, чтобы не залить дырки снова
            kernel_final = np.ones((2, 2), np.uint8)
            refined_mask = cv2.dilate(refined_mask, kernel_final, iterations=1)
            
            # После расширения снова удаляем дырки (на случай если расширение их залило)
            refined_mask = self._remove_holes_in_letters(refined_mask)
            
            # Ограничиваем областью YOLO (чтобы не выйти за границы)
            refined_mask = cv2.bitwise_and(refined_mask, yolo_mask)
            
            return refined_mask
            
        except Exception as e:
            print(f"[ManhwaTextRefiner] Error in refine_with_glow_separation: {e}")
            import traceback
            traceback.print_exc()
            return yolo_mask
    
    def _adaptive_threshold_refinement(self, image: np.ndarray, yolo_mask: np.ndarray) -> np.ndarray:
        """
        Трехветочный подход для получения высоко-уверенных пикселей текста:
        - Ветка 1 (Adaptive): Ловит тонкие, бледные штрихи и мелкий текст
        - Ветка 2 (OTSU): Ловит жирные, черные заливки и тени
        - Ветка 3 (Morph Gradient): Ловит цветной текст и контуры обводки
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Определяем тип текста (темный/светлый)
        mask_area = gray[yolo_mask > 0]
        if len(mask_area) > 0:
            mean_brightness = np.mean(mask_area)
            is_dark_background = mean_brightness < 127
        else:
            is_dark_background = False
        
        # --- ВЕТКА 1: Adaptive Threshold ---
        # Ловит тонкие, бледные штрихи и мелкий текст
        block_size = self.adaptive_block_size
        if block_size % 2 == 0:
            block_size += 1
        
        thresh_type = cv2.THRESH_BINARY if is_dark_background else cv2.THRESH_BINARY_INV
        mask_adaptive = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            thresh_type, block_size, self.adaptive_c
        )
        
        # --- ВЕТКА 2: OTSU Threshold ---
        # Ловит жирные, черные заливки и тени
        blur = cv2.GaussianBlur(gray, (self.otsu_blur_size, self.otsu_blur_size), 0)
        _, mask_otsu = cv2.threshold(blur, 0, 255, thresh_type + cv2.THRESH_OTSU)
        
        # --- ВЕТКА 3: Morphological Gradient ---
        # Ловит цветной текст и контуры обводки, которые потерялись при переводе в ч/б
        # Morphological Gradient = Dilate - Erode
        # Это выделяет границы объектов, включая цветные области и черные контуры
        
        # Используем цветное изображение для лучшего обнаружения цветного текста
        # Конвертируем в LAB для лучшего разделения цветов
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_channel = lab[:, :, 0]  # L канал (яркость)
        
        # Применяем morphological gradient к L каналу
        kernel_gradient = np.ones((3, 3), np.uint8)
        gradient = cv2.morphologyEx(l_channel, cv2.MORPH_GRADIENT, kernel_gradient)
        
        # Порог для выделения границ (БОЛЕЕ НИЗКИЙ для захвата всех границ)
        # Для темного фона: ищем светлые границы
        # Для светлого фона: ищем темные границы
        if is_dark_background:
            # Белый текст: ищем светлые границы
            _, mask_gradient = cv2.threshold(gradient, 20, 255, cv2.THRESH_BINARY)  # Снижено с 30 до 20
        else:
            # Черный текст: ищем темные границы (инвертируем)
            _, mask_gradient = cv2.threshold(gradient, 20, 255, cv2.THRESH_BINARY_INV)  # Снижено с 30 до 20
        
        # Дополнительно: используем цветовую информацию для обнаружения цветного текста
        # Вычисляем разницу между каналами для обнаружения цветных областей
        b, g, r = cv2.split(image)
        
        # Находим области с высокой цветовой насыщенностью (не серые)
        # Это может быть цветной текст
        color_diff = cv2.absdiff(cv2.max(b, cv2.max(g, r)), cv2.min(b, cv2.min(g, r)))
        _, color_mask = cv2.threshold(color_diff, 15, 255, cv2.THRESH_BINARY)  # Снижено с 20 до 15
        
        # СПЕЦИАЛЬНО: Обнаружение черных контуров (stroke/outline) вокруг цветного текста
        # Черные контуры часто теряются при переводе в grayscale
        # Ищем очень темные области в цветном изображении
        min_channel = cv2.min(cv2.min(b, g), r)  # Минимальное значение по всем каналам
        max_channel = cv2.max(cv2.max(b, g), r)  # Максимальное значение по всем каналам
        
        # Черные контуры: все каналы темные и близки друг к другу (низкая насыщенность)
        # Но при этом они темнее фона
        black_outline_mask = np.zeros_like(gray)
        if not is_dark_background:
            # Для светлого фона: ищем очень темные области (черные контуры)
            # Условие: все каналы темные (< 80) и разница между min и max мала (< 30)
            black_condition = (min_channel < 80) & (max_channel - min_channel < 30)
            black_outline_mask[black_condition] = 255
        else:
            # Для темного фона: черные контуры менее заметны, но все равно ищем
            black_condition = (min_channel < 100) & (max_channel - min_channel < 40)
            black_outline_mask[black_condition] = 255
        
        # Объединяем gradient, color_mask и black_outline_mask
        mask_morph_gradient = cv2.bitwise_or(mask_gradient, color_mask)
        mask_morph_gradient = cv2.bitwise_or(mask_morph_gradient, black_outline_mask)
        
        # Объединяем все три ветки через OR
        combined = cv2.bitwise_or(mask_adaptive, mask_otsu)
        combined = cv2.bitwise_or(combined, mask_morph_gradient)
        
        # Ограничиваем областью YOLO
        result = cv2.bitwise_and(combined, yolo_mask)
        
        return result
    
    def _separate_text_from_glow(
        self,
        image: np.ndarray,
        yolo_mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Агрессивное разделение текста и glow эффекта
        Использует комбинацию K-Means, анализа градиентов и морфологии
        
        Returns:
            (text_mask, glow_mask) - маски для основного текста и glow эффекта
        """
        if not self.use_kmeans:
            return yolo_mask, np.zeros_like(yolo_mask)
        
        # Извлекаем пиксели внутри YOLO маски
        mask_indices = np.where(yolo_mask > 0)
        if len(mask_indices[0]) == 0:
            return yolo_mask, np.zeros_like(yolo_mask)
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        mask_area_gray = gray[yolo_mask > 0]
        mean_brightness = np.mean(mask_area_gray)
        is_dark_background = mean_brightness < 127
        
        # Получаем RGB значения пикселей
        pixels = image[mask_indices].reshape(-1, 3).astype(np.float32)
        
        # K-Means кластеризация
        kmeans = KMeans(n_clusters=self.kmeans_k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(pixels)
        centers = kmeans.cluster_centers_
        gray_centers = np.mean(centers, axis=1)
        
        # Определяем кластер текста (самый темный для черного текста, самый светлый для белого)
        if is_dark_background:
            text_cluster_idx = np.argmax(gray_centers)
        else:
            text_cluster_idx = np.argmin(gray_centers)
        
        # Создаем начальную маску текста только из самого темного/светлого кластера
        text_mask = np.zeros_like(yolo_mask)
        glow_mask = np.zeros_like(yolo_mask)
        
        text_pixel_indices = np.where(labels == text_cluster_idx)[0]
        for idx in text_pixel_indices:
            y, x = mask_indices[0][idx], mask_indices[1][idx]
            text_mask[y, x] = 255
        
        # Все остальные кластеры - это glow или фон
        for cluster_idx in range(self.kmeans_k):
            if cluster_idx == text_cluster_idx:
                continue
            
            cluster_pixel_indices = np.where(labels == cluster_idx)[0]
            for idx in cluster_pixel_indices:
                y, x = mask_indices[0][idx], mask_indices[1][idx]
                glow_mask[y, x] = 255
        
        # БАЛАНСИРОВКА: Еще более мягкие пороги для полного захвата glyph body
        # Только пиксели с яркостью близкой к текстовому кластеру считаются текстом
        text_brightness = gray_centers[text_cluster_idx]
        
        # Создаем маску текста на основе яркости (ЕЩЕ БОЛЕЕ МЯГКИЕ пороги)
        # Дополнительно ослаблены пороги для захвата краев и контуров
        strict_text_mask = np.zeros_like(yolo_mask)
        if is_dark_background:
            # Для белого текста: еще более мягкий порог для захвата полного текста
            # Ослаблено с 80% до 70% для захвата краев и контуров
            brightness_threshold = text_brightness * 0.70
            strict_text_mask[(gray >= brightness_threshold) & (yolo_mask > 0)] = 255
        else:
            # Для черного текста: еще более мягкий порог для захвата полного текста
            # Ослаблено с 120% до 130% для захвата краев и контуров
            brightness_threshold = text_brightness * 1.30
            strict_text_mask[(gray <= brightness_threshold) & (yolo_mask > 0)] = 255
        
        # Дополнительная фильтрация: анализ градиентов (как дополнительный сигнал)
        # Текст имеет резкие границы, glow - плавные
        # Используем Laplacian для обнаружения резких переходов
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        laplacian_abs = np.abs(laplacian)
        
        # Нормализуем градиенты
        if laplacian_abs.max() > 0:
            laplacian_norm = (laplacian_abs / laplacian_abs.max() * 255).astype(np.uint8)
            # Еще более низкий порог градиента для захвата всех краев текста
            gradient_threshold = 30  # Снижено с 50 до 30 для захвата большего количества краев
            gradient_mask = (laplacian_norm > gradient_threshold).astype(np.uint8) * 255
            # Объединяем с strict_text_mask через OR (дополнительный сигнал)
            # Это помогает восстановить пиксели с резкими границами
            strict_text_mask = cv2.bitwise_or(strict_text_mask, 
                                             cv2.bitwise_and(gradient_mask, yolo_mask))
        
        # МЯГКОЕ объединение: используем OR для сохранения всех пикселей текста
        # Это сохраняет полный glyph body, включая края, серпы и контуры
        text_mask = cv2.bitwise_or(text_mask, strict_text_mask)
        
        # УБРАНО: Морфологическое "сжатие" (erosion) - оно обрезает края букв
        # Вместо этого используем только закрытие для заполнения разрывов
        kernel_close = np.ones((2, 2), np.uint8)
        text_mask = cv2.morphologyEx(text_mask, cv2.MORPH_CLOSE, kernel_close, iterations=1)
        
        # ДОБАВЛЕНО: Легкое расширение для захвата краев и контуров
        # Это компенсирует возможную потерю пикселей на границах
        kernel_dilate = np.ones((2, 2), np.uint8)
        text_mask = cv2.dilate(text_mask, kernel_dilate, iterations=1)
        
        # Закрытие для заполнения небольших разрывов внутри текста
        kernel_close = np.ones((2, 2), np.uint8)
        text_mask = cv2.morphologyEx(text_mask, cv2.MORPH_CLOSE, kernel_close, iterations=1)
        
        # Обновляем glow_mask: все что в YOLO маске, но не в text_mask
        glow_mask = cv2.bitwise_and(yolo_mask, cv2.bitwise_not(text_mask))
        
        return text_mask, glow_mask
    
    def _crf_refinement(
        self,
        image: np.ndarray,
        initial_mask: np.ndarray,
        yolo_mask: np.ndarray
    ) -> np.ndarray:
        """Уточнение границ через Conditional Random Fields (CRF)"""
        if not DENSECRF_AVAILABLE:
            return self._grabcut_refinement(image, initial_mask, yolo_mask)
        
        try:
            h, w = image.shape[:2]
            
            # Создаем вероятностную карту из initial_mask
            # 0 = фон, 1 = текст
            prob_map = np.zeros((2, h, w), dtype=np.float32)
            prob_map[0] = (initial_mask == 0).astype(np.float32)  # Фон
            prob_map[1] = (initial_mask > 0).astype(np.float32)    # Текст
            
            # Нормализуем
            prob_map = prob_map / (prob_map.sum(axis=0) + 1e-8)
            
            # Создаем unary потенциал
            unary = unary_from_softmax(prob_map)
            
            # Создаем CRF
            d = dcrf.DenseCRF2D(w, h, 2)
            d.setUnaryEnergy(unary)
            
            # Добавляем pairwise потенциалы
            # Spatial (Gaussian)
            pairwise_gaussian = create_pairwise_gaussian(sdims=(self.crf_xy_std, self.crf_xy_std), shape=(h, w))
            d.addPairwiseEnergy(pairwise_gaussian, compat=self.crf_compat)
            
            # Bilateral (цвет + пространство)
            pairwise_bilateral = create_pairwise_bilateral(
                sdims=(self.crf_xy_std, self.crf_xy_std),
                schan=(self.crf_rgb_std, self.crf_rgb_std, self.crf_rgb_std),
                img=image,
                chdim=2
            )
            d.addPairwiseEnergy(pairwise_bilateral, compat=self.crf_compat)
            
            # Инференс
            Q = d.inference(self.crf_iterations)
            
            # Получаем результат
            refined = np.argmax(Q, axis=0).reshape((h, w))
            refined_mask = (refined * 255).astype(np.uint8)
            
            # Ограничиваем областью YOLO
            refined_mask = cv2.bitwise_and(refined_mask, yolo_mask)
            
            return refined_mask
            
        except Exception as e:
            print(f"[ManhwaTextRefiner] CRF refinement failed: {e}, falling back to GrabCut")
            return self._grabcut_refinement(image, initial_mask, yolo_mask)
    
    def _grabcut_refinement(
        self,
        image: np.ndarray,
        initial_mask: np.ndarray,
        yolo_mask: np.ndarray
    ) -> np.ndarray:
        """Уточнение границ через GrabCut с проверками и fallback"""
        try:
            # Создаем trimap для GrabCut
            # 0 = определенный фон (GC_BGD), 1 = определенный передний план (GC_FGD)
            # 2 = вероятный фон (GC_PR_BGD), 3 = вероятный передний план (GC_PR_FGD)
            trimap = np.zeros(initial_mask.shape, dtype=np.uint8)
            
            # Определенный передний план - это initial_mask
            fgd_pixels = initial_mask > 0
            trimap[fgd_pixels] = cv2.GC_FGD  # 1
            
            # Вероятный передний план - это расширенная область вокруг initial_mask
            kernel = np.ones((5, 5), np.uint8)
            dilated = cv2.dilate(initial_mask, kernel, iterations=2)
            probable_fg = cv2.bitwise_and(dilated, cv2.bitwise_not(initial_mask))
            trimap[probable_fg > 0] = cv2.GC_PR_FGD  # 3
            
            # Определенный фон - это область вне YOLO маски
            bgd_pixels = yolo_mask == 0
            trimap[bgd_pixels] = cv2.GC_BGD  # 0
            
            # Вероятный фон - это область внутри YOLO, но вне dilated initial_mask
            probable_bg = cv2.bitwise_and(yolo_mask, cv2.bitwise_not(dilated))
            trimap[probable_bg > 0] = cv2.GC_PR_BGD  # 2
            
            # КРИТИЧЕСКИ ВАЖНО: Проверяем, что есть достаточное количество пикселей
            # для инициализации GMM (Gaussian Mixture Models)
            num_fgd = np.sum((trimap == cv2.GC_FGD) | (trimap == cv2.GC_PR_FGD))
            num_bgd = np.sum((trimap == cv2.GC_BGD) | (trimap == cv2.GC_PR_BGD))
            
            # GrabCut требует минимум несколько пикселей для каждого класса
            min_samples = 10  # Минимальное количество образцов для GMM
            
            if num_fgd < min_samples or num_bgd < min_samples:
                # Недостаточно образцов - используем fallback
                print(f"[ManhwaTextRefiner] GrabCut: insufficient samples (FG: {num_fgd}, BG: {num_bgd}), using fallback")
                # Возвращаем initial_mask с морфологической очисткой
                refined_mask = self._morphological_cleanup(initial_mask)
                refined_mask = cv2.bitwise_and(refined_mask, yolo_mask)
                return refined_mask
            
            # Инициализируем модели для GrabCut
            bgd_model = np.zeros((1, 65), np.float64)
            fgd_model = np.zeros((1, 65), np.float64)
            
            # Запускаем GrabCut
            cv2.grabCut(
                image, trimap, None, bgd_model, fgd_model,
                self.grabcut_iterations, cv2.GC_INIT_WITH_MASK
            )
            
            # Получаем результат
            mask2 = np.where((trimap == cv2.GC_FGD) | (trimap == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
            
            # Ограничиваем областью YOLO
            refined_mask = cv2.bitwise_and(mask2, yolo_mask)
            
            return refined_mask
            
        except cv2.error as e:
            # Обработка ошибок OpenCV (включая ошибку с пустыми образцами)
            print(f"[ManhwaTextRefiner] GrabCut error: {e}, using fallback")
            # Fallback: возвращаем initial_mask с морфологической очисткой
            refined_mask = self._morphological_cleanup(initial_mask)
            refined_mask = cv2.bitwise_and(refined_mask, yolo_mask)
            return refined_mask
        except Exception as e:
            print(f"[ManhwaTextRefiner] GrabCut unexpected error: {e}, using fallback")
            # Fallback: возвращаем initial_mask с морфологической очисткой
            refined_mask = self._morphological_cleanup(initial_mask)
            refined_mask = cv2.bitwise_and(refined_mask, yolo_mask)
            return refined_mask
    
    def _morphological_cleanup(self, mask: np.ndarray) -> np.ndarray:
        """Морфологическая очистка для удаления шума"""
        if mask is None or mask.size == 0:
            return mask
        
        # Закрытие для заполнения небольших разрывов
        kernel_close = np.ones((self.morph_close_kernel, self.morph_close_kernel), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close, iterations=self.morph_close_iterations)
        
        # Открытие для удаления мелкого шума
        kernel_open = np.ones((self.noise_removal_size, self.noise_removal_size), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
        
        return mask
    
    def _remove_holes_in_letters(self, mask: np.ndarray) -> np.ndarray:
        """
        Удаляет заливку дырок в буквах (A, B, D, E, O, P, R)
        Использует иерархию контуров для заполнения только внешних контуров
        """
        if mask is None or mask.size == 0:
            return mask
        
        # Находим контуры с иерархией (RETR_CCOMP для внешних и внутренних контуров)
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        
        if len(contours) == 0:
            return mask
        
        # Создаем новую маску, заполняя только внешние контуры (без дырок)
        mask_no_holes = np.zeros_like(mask)
        
        for i, contour in enumerate(contours):
            # hierarchy[0][i][3] == -1 означает внешний контур (нет родителя)
            # Это контуры букв, а не дырки внутри них
            if hierarchy is not None and hierarchy[0][i][3] == -1:
                # Заполняем только внешний контур
                cv2.fillPoly(mask_no_holes, [contour], 255)
        
        # Если не нашли внешних контуров, используем исходную маску
        if np.sum(mask_no_holes) == 0:
            return mask
        
        return mask_no_holes
    
    def _separate_stuck_letters(self, mask: np.ndarray, min_width: int = 5) -> np.ndarray:
        """
        Разделяет слипшиеся буквы через анализ вертикальных проекций и узких перешейков
        
        Args:
            mask: Бинарная маска
            min_width: Минимальная ширина перешейка для разделения (в пикселях)
        """
        if mask is None or mask.size == 0:
            return mask
        
        # Находим контуры
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if len(contours) == 0:
            return mask
        
        # Создаем новую маску для разделенных букв
        separated_mask = np.zeros_like(mask)
        
        for contour in contours:
            # Вычисляем минимальную ограничивающую рамку
            x, y, w, h = cv2.boundingRect(contour)
            
            # Если контур слишком широкий, возможно это несколько слипшихся букв
            # Средняя ширина буквы обычно 10-20 пикселей, если контур шире 30 - возможно несколько букв
            if w > 30:
                # Вырезаем область контура из исходной маски
                roi = mask[y:y+h, x:x+w]
                
                # Анализируем вертикальные проекции для поиска узких перешейков
                vertical_projection = np.sum(roi, axis=0)
                
                if len(vertical_projection) > 0:
                    # Нормализуем проекцию
                    max_proj = np.max(vertical_projection)
                    if max_proj > 0:
                        normalized_proj = vertical_projection / max_proj
                        
                        # Ищем узкие места (где проекция меньше 40% от максимума)
                        # Это указывает на перешеек между буквами
                        threshold = 0.4
                        narrow_regions = normalized_proj < threshold
                        
                        # Находим непрерывные узкие регионы (перешейки)
                        # Используем морфологию для группировки близких точек
                        narrow_mask = (narrow_regions * 255).astype(np.uint8)
                        kernel = np.ones((3,), np.uint8)
                        narrow_mask = cv2.morphologyEx(narrow_mask, cv2.MORPH_CLOSE, kernel)
                        
                        # Находим контуры узких регионов
                        narrow_contours, _ = cv2.findContours(narrow_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        
                        # Для каждого узкого региона создаем разделительную линию
                        roi_separated = roi.copy()
                        for narrow_contour in narrow_contours:
                            nx, ny, nw, nh = cv2.boundingRect(narrow_contour)
                            # Если перешеек достаточно широкий для разделения
                            if nw >= min_width:
                                # Создаем вертикальную разделительную линию
                                gap_x = nx + nw // 2
                                # Удаляем пиксели в области перешейка (создаем зазор)
                                gap_width = min(3, nw // 2)  # Ширина зазора
                                roi_separated[:, max(0, gap_x - gap_width):min(roi_separated.shape[1], gap_x + gap_width)] = 0
                        
                        # Копируем обработанный ROI обратно
                        separated_mask[y:y+h, x:x+w] = np.maximum(separated_mask[y:y+h, x:x+w], roi_separated)
                    else:
                        # Если проекция пустая, просто копируем ROI
                        separated_mask[y:y+h, x:x+w] = np.maximum(separated_mask[y:y+h, x:x+w], roi)
                else:
                    # Если проекция пустая, просто копируем ROI
                    separated_mask[y:y+h, x:x+w] = np.maximum(separated_mask[y:y+h, x:x+w], roi)
            else:
                # Контур нормального размера - просто заполняем
                cv2.fillPoly(separated_mask, [contour], 255)
        
        # Если разделение не дало результата, возвращаем исходную маску
        if np.sum(separated_mask) == 0:
            return mask
        
        return separated_mask
    
    def refine_detection(
        self,
        image: np.ndarray,
        bbox: Tuple[int, int, int, int],
        yolo_mask: np.ndarray = None,
        detect_glow: bool = True
    ) -> np.ndarray:
        """
        Полный пайплайн рефайнмента для одной детекции
        
        Args:
            image: Полное изображение (BGR)
            bbox: Bounding box (x, y, w, h)
            yolo_mask: Маска от YOLO для этой детекции (опционально)
            detect_glow: Автоматически определять и отделять glow
            
        Returns:
            Улучшенная маска в координатах оригинального изображения
        """
        try:
            x, y, w, h = bbox
            img_h, img_w = image.shape[:2]
            
            # Вырезаем кроп с padding
            padding = max(w, h) * 0.2
            x1 = max(0, int(x - padding))
            y1 = max(0, int(y - padding))
            x2 = min(img_w, int(x + w + padding))
            y2 = min(img_h, int(y + h + padding))
            
            crop = image[y1:y2, x1:x2]
            
            if crop.size == 0 or crop.shape[0] < 10 or crop.shape[1] < 10:
                return None
            
            # Создаем маску YOLO для кропа
            if yolo_mask is not None:
                crop_yolo_mask = yolo_mask[y1:y2, x1:x2]
            else:
                crop_x = x - x1
                crop_y = y - y1
                crop_yolo_mask = np.zeros((crop.shape[0], crop.shape[1]), dtype=np.uint8)
                crop_yolo_mask[crop_y:crop_y+h, crop_x:crop_x+w] = 255
            
            # Применяем рефайнмент
            refined_crop = self.refine_with_glow_separation(crop, crop_yolo_mask, detect_glow)
            
            if refined_crop is None:
                return None
            
            # Создаем маску для всего изображения
            mask_full = np.zeros((img_h, img_w), dtype=np.uint8)
            crop_h, crop_w = refined_crop.shape
            mask_full[y1:y1+crop_h, x1:x1+crop_w] = refined_crop
            
            return mask_full
            
        except Exception as e:
            print(f"[ManhwaTextRefiner] Error refining detection: {e}")
            import traceback
            traceback.print_exc()
            return None


class ImageViewer:
    """
    Интерактивный просмотрщик изображений с зумом (Ctrl+колесико)
    """

    def __init__(self, window_name: str, image: np.ndarray):
        self.window_name = window_name
        self.original_image = image.copy()
        self.display_image = image.copy()

        # Параметры зума
        self.zoom_level = 1.0
        self.min_zoom = 0.1
        self.max_zoom = 5.0
        self.zoom_step = 0.1

        # Смещение для панорамирования
        self.offset_x = 0
        self.offset_y = 0

        # Позиция курсора
        self.mouse_x = 0
        self.mouse_y = 0

        # Создаем окно и устанавливаем callback
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window_name, self._mouse_callback)

        self.update_display()

    def _mouse_callback(self, event, x, y, flags, param):
        """Обработка событий мыши"""
        self.mouse_x = x
        self.mouse_y = y

        # Ctrl + колесико мыши для зума
        if event == cv2.EVENT_MOUSEWHEEL and (flags & cv2.EVENT_FLAG_CTRLKEY):
            # Направление прокрутки
            if flags > 0:  # Прокрутка вверх
                new_zoom = min(self.zoom_level + self.zoom_step, self.max_zoom)
            else:  # Прокрутка вниз
                new_zoom = max(self.zoom_level - self.zoom_step, self.min_zoom)

            if new_zoom != self.zoom_level:
                # Вычисляем позицию курсора в координатах оригинального изображения
                # до зума
                orig_x = (x - self.offset_x) / self.zoom_level
                orig_y = (y - self.offset_y) / self.zoom_level

                # Обновляем зум
                old_zoom = self.zoom_level
                self.zoom_level = new_zoom

                # Корректируем offset так, чтобы точка под курсором осталась на месте
                self.offset_x = x - (orig_x * self.zoom_level)
                self.offset_y = y - (orig_y * self.zoom_level)

                self.update_display()

    def update_display(self):
        """Обновить отображение с учетом зума и смещения"""
        h, w = self.original_image.shape[:2]

        if self.zoom_level == 1.0:
            # Без зума - показываем оригинал
            self.display_image = self.original_image.copy()
        else:
            # Масштабируем изображение
            new_w = int(w * self.zoom_level)
            new_h = int(h * self.zoom_level)

            zoomed = cv2.resize(self.original_image, (new_w, new_h),
                               interpolation=cv2.INTER_LINEAR if self.zoom_level > 1 else cv2.INTER_AREA)

            # Создаем canvas того же размера, что и оригинал
            canvas = np.zeros_like(self.original_image)

            # Вычисляем область для вставки с учетом offset
            src_x1 = max(0, -int(self.offset_x))
            src_y1 = max(0, -int(self.offset_y))
            src_x2 = min(new_w, w - int(self.offset_x))
            src_y2 = min(new_h, h - int(self.offset_y))

            dst_x1 = max(0, int(self.offset_x))
            dst_y1 = max(0, int(self.offset_y))
            dst_x2 = min(w, int(self.offset_x) + new_w)
            dst_y2 = min(h, int(self.offset_y) + new_h)

            # Копируем видимую часть
            if src_x2 > src_x1 and src_y2 > src_y1:
                canvas[dst_y1:dst_y2, dst_x1:dst_x2] = zoomed[src_y1:src_y2, src_x1:src_x2]

            self.display_image = canvas

        # Добавляем индикатор зума
        if self.zoom_level != 1.0:
            zoom_text = f"Zoom: {self.zoom_level:.1f}x (Ctrl+Wheel)"
            cv2.putText(self.display_image, zoom_text, (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else:
            help_text = "Ctrl+Wheel to zoom"
            cv2.putText(self.display_image, help_text, (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        cv2.imshow(self.window_name, self.display_image)

    def show(self) -> int:
        """
        Показать изображение и ждать нажатия клавиши

        Returns:
            Код нажатой клавиши
        """
        return cv2.waitKey(0) & 0xFF

    def destroy(self):
        """Закрыть окно"""
        cv2.destroyWindow(self.window_name)


class SegmentModelTuner:
    """
    Тюнер для сегментирующей модели YOLOv8-seg (Native API)
    Двухэтапная детекция: v4_medium (баблы) → сегментация (буквы)
    """

    def __init__(
        self,
        bubble_model_path: str,
        segment_model_path: str,
        test_images_dir: str,
        output_dir: str = "segment_tuning_results",
        use_algorithmic_refinement: bool = False,
        refinement_params: Dict = None,
        use_manhwa_refiner: bool = False,
        manhwa_refiner_params: Dict = None,
        use_paddle_refiner: bool = True,
        paddle_refiner_params: Dict = None
    ):
        self.bubble_model_path = bubble_model_path
        self.segment_model_path = segment_model_path
        self.test_images_dir = test_images_dir
        self.output_dir = output_dir

        # Приоритет: PaddleRefiner > ManhwaTextRefiner > AlgorithmicRefiner
        self.use_paddle_refiner = use_paddle_refiner
        self.use_algorithmic_refinement = use_algorithmic_refinement and not use_manhwa_refiner and not use_paddle_refiner
        self.use_manhwa_refiner = use_manhwa_refiner and not use_paddle_refiner

        os.makedirs(output_dir, exist_ok=True)

        # Инициализируем PaddleRefiner (нейросетевая сегментация через PaddleOCR)
        self.paddle_refiner = None
        if self.use_paddle_refiner:
            try:
                print(f"[Tuner] Initializing PaddleRefiner (PaddleOCR DBNet)...")
                params = paddle_refiner_params or {}
                self.paddle_refiner = PaddleRefiner(**params)
                if self.paddle_refiner.ocr is None:
                    print("[Tuner] PaddleRefiner failed to initialize, continuing without refinement")
                    self.use_paddle_refiner = False
                else:
                    print("[Tuner] PaddleRefiner initialized successfully")
            except Exception as e:
                print(f"[Tuner] Failed to initialize PaddleRefiner: {e}")
                import traceback
                traceback.print_exc()
                self.use_paddle_refiner = False

        # Инициализируем алгоритмический рефайнмент (если не используется PaddleRefiner или ManhwaTextRefiner)
        self.algorithmic_refiner = None
        if self.use_algorithmic_refinement:
            try:
                print(f"[Tuner] Initializing Algorithmic Refiner...")
                params = refinement_params or {}
                self.algorithmic_refiner = AlgorithmicRefiner(**params)
                print("[Tuner] Algorithmic Refiner initialized successfully")
            except Exception as e:
                print(f"[Tuner] Failed to initialize Algorithmic Refiner: {e}")
                import traceback
                traceback.print_exc()
                self.use_algorithmic_refinement = False

        # Инициализируем ManhwaTextRefiner (продвинутый рефайнмент с glow separation)
        self.manhwa_refiner = None
        if self.use_manhwa_refiner:
            try:
                print(f"[Tuner] Initializing ManhwaTextRefiner (with glow separation)...")
                params = manhwa_refiner_params or {}
                self.manhwa_refiner = ManhwaTextRefiner(**params)
                print("[Tuner] ManhwaTextRefiner initialized successfully")
            except Exception as e:
                print(f"[Tuner] Failed to initialize ManhwaTextRefiner: {e}")
                import traceback
                traceback.print_exc()
                self.use_manhwa_refiner = False

        print(f"[Tuner] Bubble Model (v4_medium): {bubble_model_path}")
        print(f"[Tuner] Segment Model: {segment_model_path}")
        print(f"[Tuner] Test images: {test_images_dir}")
        print(f"[Tuner] Output: {output_dir}")
        print(f"[Tuner] PaddleRefiner (PaddleOCR DBNet): {'Enabled' if self.use_paddle_refiner else 'Disabled'}")
        print(f"[Tuner] Algorithmic Refinement: {'Enabled' if self.use_algorithmic_refinement else 'Disabled'}")
        print(f"[Tuner] ManhwaTextRefiner (glow separation): {'Enabled' if self.use_manhwa_refiner else 'Disabled'}")

    def get_test_images(self) -> List[str]:
        """Получить список тестовых изображений"""
        extensions = ['.jpg', '.jpeg', '.png']
        images = []

        for ext in extensions:
            images.extend(Path(self.test_images_dir).glob(f"*{ext}"))

        images = [str(img) for img in images]
        print(f"[Tuner] Found {len(images)} test images")
        return images

    def slice_image(self, img: np.ndarray, slice_size: int = 640, overlap: float = 0.2) -> List[Tuple[np.ndarray, int, int]]:
        """
        Нарезать изображение на слайсы

        Args:
            img: Изображение
            slice_size: Размер слайса
            overlap: Коэффициент перекрытия (0-1)

        Returns:
            Список (slice, offset_x, offset_y)
        """
        img_h, img_w = img.shape[:2]
        step = int(slice_size * (1 - overlap))

        slices = []

        for y in range(0, img_h, step):
            for x in range(0, img_w, step):
                # Границы слайса
                x1 = x
                y1 = y
                x2 = min(x + slice_size, img_w)
                y2 = min(y + slice_size, img_h)

                # Вырезаем
                slice_img = img[y1:y2, x1:x2]

                # Если слайс меньше чем нужно - паддим
                if slice_img.shape[0] < slice_size or slice_img.shape[1] < slice_size:
                    padded = np.zeros((slice_size, slice_size, 3), dtype=np.uint8)
                    padded[:slice_img.shape[0], :slice_img.shape[1]] = slice_img
                    slice_img = padded

                slices.append((slice_img, x1, y1))

        return slices

    def process_image(
        self,
        image_path: str,
        bubble_model: YOLO,
        segment_model: YOLO,
        bubble_conf: float = 0.10,
        segment_conf: float = 0.05,  # Снижен с 0.25 до 0.1
        iou: float = 0.5,
        space_threshold: float = 1.5
    ) -> Dict:
        """
        Обработать изображение: детекция баблов → сегментация букв → слияние

        Args:
            image_path: Путь к изображению
            bubble_model: YOLO модель для детекции баблов (v4_medium)
            segment_model: YOLO модель для сегментации букв
            bubble_conf: Confidence threshold для баблов
            segment_conf: Confidence threshold для букв
            iou: NMS IoU threshold
            space_threshold: Множитель для определения пробела

        Returns:
            Результаты обработки
        """
        # Загружаем изображение
        img = cv2.imread(image_path)
        if img is None:
            return {'success': False, 'error': 'Failed to load image'}

        img_h, img_w = img.shape[:2]

        start_time = time.time()

        try:
            # ========== ЭТАП 1: Детекция баблов с v4_medium ==========
            print(f"[Stage 1] Detecting bubbles with v4_medium...")

            # Используем SAHI для больших изображений
            from sahi import AutoDetectionModel
            from sahi.predict import get_sliced_prediction

            # Определяем стратегию нарезки (как в основном detector.py)
            needs_downscale = img_w > 1280
            if needs_downscale:
                scale_factor = img_w / 1280.0
                new_width = 1280
                new_height = int(img_h / scale_factor)
                resized_img = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_AREA)
                temp_bubble_img = image_path + ".temp_bubble.jpg"
                cv2.imwrite(temp_bubble_img, resized_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                bubble_img_path = temp_bubble_img
                slice_size = 1280
            else:
                bubble_img_path = image_path
                scale_factor = 1.0
                slice_size = 1280

            # Загружаем v4_medium через SAHI
            bubble_sahi_model = AutoDetectionModel.from_pretrained(
                model_type='yolov8',
                model_path=self.bubble_model_path,
                confidence_threshold=bubble_conf,
                device='cuda:0',
            )

            # Детектируем баблы
            bubble_result = get_sliced_prediction(
                bubble_img_path,
                bubble_sahi_model,
                slice_height=slice_size,
                slice_width=slice_size,
                overlap_height_ratio=0.2,
                overlap_width_ratio=0.2,
                perform_standard_pred=False,
                verbose=0,
                postprocess_type="NMS",
                postprocess_match_threshold=0.45,
                postprocess_class_agnostic=True
            )

            # Собираем баблы
            bubbles = []
            for obj in bubble_result.object_prediction_list:
                bbox = obj.bbox
                x_scaled = int(bbox.minx)
                y_scaled = int(bbox.miny)
                w_scaled = int(bbox.maxx - bbox.minx)
                h_scaled = int(bbox.maxy - bbox.miny)

                # Масштабируем обратно к оригинальному размеру
                if needs_downscale:
                    x = int(x_scaled * scale_factor)
                    y = int(y_scaled * scale_factor)
                    w = int(w_scaled * scale_factor)
                    h = int(h_scaled * scale_factor)
                else:
                    x, y, w, h = x_scaled, y_scaled, w_scaled, h_scaled

                bubbles.append({
                    'x': x, 'y': y, 'w': w, 'h': h,
                    'confidence': obj.score.value
                })

            # Удаляем временный файл
            if needs_downscale and os.path.exists(temp_bubble_img):
                try:
                    os.remove(temp_bubble_img)
                except:
                    pass

            print(f"[Stage 1] Found {len(bubbles)} bubbles")

            # ========== ЭТАП 2: Сегментация букв в каждом бабле ==========
            print(f"[Stage 2] Segmenting characters in bubbles...")

            all_char_detections = []

            for bubble_idx, bubble in enumerate(bubbles):
                # Вырезаем область бабла
                x1 = max(0, bubble['x'])
                y1 = max(0, bubble['y'])
                x2 = min(img_w, bubble['x'] + bubble['w'])
                y2 = min(img_h, bubble['y'] + bubble['h'])

                bubble_crop = img[y1:y2, x1:x2]

                if bubble_crop.size == 0:
                    continue

                # Применяем сегментацию букв (модель обучена на 640x640)
                slices = self.slice_image(bubble_crop, slice_size=640, overlap=0.2)

                for slice_img, offset_x, offset_y in slices:
                    results = segment_model.predict(
                        slice_img,
                        conf=segment_conf,
                        iou=iou,
                        retina_masks=True,  # Высококачественные маски
                        verbose=False,
                        device='cuda:0'
                    )

                    for result in results:
                        if result.boxes is None:
                            continue

                        boxes = result.boxes.xyxy.cpu().numpy()
                        confidences = result.boxes.conf.cpu().numpy()
                        classes = result.boxes.cls.cpu().numpy()

                        # Получаем маски от YOLOv8 (если есть)
                        has_masks = result.masks is not None
                        masks_data = result.masks.data if has_masks else None
                        masks_xy = result.masks.xy if has_masks else None

                        # Фильтруем только класс 0 (текст/буквы)
                        for idx, (box, conf_val, cls_id) in enumerate(zip(boxes, confidences, classes)):
                            if int(cls_id) != 0:  # Пропускаем все классы кроме 0
                                continue
                            bx1, by1, bx2, by2 = box

                            # Координаты относительно оригинального изображения
                            char_x = int(x1 + offset_x + bx1)
                            char_y = int(y1 + offset_y + by1)
                            char_w = int(bx2 - bx1)
                            char_h = int(by2 - by1)

                            # Извлекаем маску от YOLOv8 (если есть)
                            yolo_mask = None
                            if has_masks and masks_data is not None and idx < len(masks_data):
                                try:
                                    # Получаем маску в координатах слайса
                                    mask_tensor = masks_data[idx]
                                    mask_np = mask_tensor.cpu().numpy()

                                    # Маска может быть в разных размерах, масштабируем до размера слайса
                                    if mask_np.shape != (slice_img.shape[0], slice_img.shape[1]):
                                        mask_resized = cv2.resize(mask_np, (slice_img.shape[1], slice_img.shape[0]))
                                    else:
                                        mask_resized = mask_np

                                    mask_binary = (mask_resized > 0.5).astype(np.uint8) * 255

                                    # Переводим в координаты оригинального изображения
                                    yolo_mask = np.zeros((img_h, img_w), dtype=np.uint8)

                                    # Вычисляем координаты маски в оригинальном изображении
                                    mask_x_start = x1 + offset_x
                                    mask_y_start = y1 + offset_y

                                    # Обрезаем маску по границам слайса
                                    mask_h, mask_w = mask_binary.shape
                                    crop_x1 = max(0, -mask_x_start)
                                    crop_y1 = max(0, -mask_y_start)
                                    crop_x2 = min(mask_w, img_w - mask_x_start)
                                    crop_y2 = min(mask_h, img_h - mask_y_start)

                                    if crop_x2 > crop_x1 and crop_y2 > crop_y1:
                                        img_x1 = max(0, mask_x_start)
                                        img_y1 = max(0, mask_y_start)
                                        img_x2 = img_x1 + (crop_x2 - crop_x1)
                                        img_y2 = img_y1 + (crop_y2 - crop_y1)

                                        yolo_mask[img_y1:img_y2, img_x1:img_x2] = \
                                            mask_binary[crop_y1:crop_y2, crop_x1:crop_x2]
                                except Exception as e:
                                    # Если не удалось извлечь маску - пропускаем
                                    yolo_mask = None

                            # Ресайз если > 640
                            if char_w > 640 or char_h > 640:
                                scale = 640.0 / max(char_w, char_h)
                                char_w = int(char_w * scale)
                                char_h = int(char_h * scale)

                            all_char_detections.append({
                                'x': char_x,
                                'y': char_y,
                                'w': char_w,
                                'h': char_h,
                                'confidence': float(conf_val),
                                'bubble_id': bubble_idx,
                                'yolo_mask': yolo_mask  # Маска от YOLOv8
                            })

            detection_time = time.time() - start_time

            # Удаляем дубликаты
            char_detections = self._remove_duplicates(all_char_detections, iou_threshold=0.5)

            print(f"[Stage 2] Found {len(char_detections)} characters")

            # ========== ЭТАП 3: Объединение букв в слова ==========
            merger = CharacterMerger(space_threshold_multiplier=space_threshold)
            merged_words = merger.merge_characters(char_detections)

            # ========== ЭТАП 4: Улучшение границ слов с помощью рефайнмента ==========
            if (self.use_paddle_refiner and self.paddle_refiner is not None) or \
               (self.use_manhwa_refiner and self.manhwa_refiner is not None) or \
               (self.use_algorithmic_refinement and self.algorithmic_refiner is not None):
                
                # Определяем имя рефайнера
                if self.use_paddle_refiner:
                    refiner_name = "PaddleRefiner (PaddleOCR DBNet)"
                elif self.use_manhwa_refiner:
                    refiner_name = "ManhwaTextRefiner (glow separation)"
                else:
                    refiner_name = "Algorithmic Refiner"
                
                print(f"[Stage 4] Refining word boundaries with {refiner_name}...")
                
                for word in merged_words:
                    try:
                        # Объединяем маски YOLO всех букв в слове
                        word_yolo_mask = None
                        word_bbox = (word['x'], word['y'], word['w'], word['h'])
                        
                        # Используем сохраненные буквы из слова (если есть)
                        word_chars = word.get('chars', [])
                        if not word_chars:
                            # Fallback: ищем буквы по bbox (старый метод)
                            for char in char_detections:
                                char_center_x = char['x'] + char['w'] // 2
                                char_center_y = char['y'] + char['h'] // 2
                                if (word['x'] <= char_center_x <= word['x'] + word['w'] and
                                    word['y'] <= char_center_y <= word['y'] + word['h']):
                                    word_chars.append(char)
                        
                        # Объединяем маски букв
                        for char in word_chars:
                            if char.get('yolo_mask') is not None:
                                if word_yolo_mask is None:
                                    word_yolo_mask = np.zeros((img_h, img_w), dtype=np.uint8)
                                # Объединяем маски через OR
                                word_yolo_mask = cv2.bitwise_or(word_yolo_mask, char['yolo_mask'])
                        
                        # Если не нашли маски букв, создаем простую маску из bbox
                        if word_yolo_mask is None:
                            word_yolo_mask = np.zeros((img_h, img_w), dtype=np.uint8)
                            x, y, w, h = word_bbox
                            word_yolo_mask[y:y+h, x:x+w] = 255
                        
                        # Применяем рефайнмент к объединенному слову
                        if self.use_paddle_refiner and self.paddle_refiner is not None:
                            # Используем PaddleRefiner (PaddleOCR DBNet)
                            refined_mask = self.paddle_refiner.refine_detection(
                                img, word_bbox, yolo_mask=word_yolo_mask
                            )
                            # Вычисляем обновленный bbox
                            if refined_mask is not None:
                                coords = np.column_stack(np.where(refined_mask > 0))
                                if len(coords) > 0:
                                    y_min, x_min = coords.min(axis=0)
                                    y_max, x_max = coords.max(axis=0)
                                    refined_bbox = (int(x_min), int(y_min), int(x_max - x_min), int(y_max - y_min))
                                else:
                                    refined_bbox = word_bbox
                            else:
                                # Если PaddleOCR ничего не нашел, используем исходный bbox
                                refined_bbox = word_bbox
                        elif self.use_manhwa_refiner and self.manhwa_refiner is not None:
                            # Используем ManhwaTextRefiner с glow separation
                            refined_mask = self.manhwa_refiner.refine_detection(
                                img, word_bbox, yolo_mask=word_yolo_mask, detect_glow=True
                            )
                            # Вычисляем обновленный bbox
                            if refined_mask is not None:
                                coords = np.column_stack(np.where(refined_mask > 0))
                                if len(coords) > 0:
                                    y_min, x_min = coords.min(axis=0)
                                    y_max, x_max = coords.max(axis=0)
                                    refined_bbox = (int(x_min), int(y_min), int(x_max - x_min), int(y_max - y_min))
                                else:
                                    refined_bbox = word_bbox
                            else:
                                refined_bbox = word_bbox
                        else:
                            # Используем AlgorithmicRefiner
                            refined_mask, refined_bbox = self.algorithmic_refiner.refine_detection_from_mask(
                                img, word_bbox, initial_mask=word_yolo_mask
                            )

                        if refined_mask is not None:
                            # Маска возвращается в размере оригинального изображения
                            # Убеждаемся, что маска в формате 0/255 (uint8)
                            if refined_mask.dtype == bool:
                                refined_mask = refined_mask.astype(np.uint8) * 255
                            elif refined_mask.dtype in [np.float32, np.float64]:
                                if refined_mask.max() <= 1.0:
                                    refined_mask = (refined_mask * 255).astype(np.uint8)
                                else:
                                    refined_mask = refined_mask.astype(np.uint8)
                            else:
                                refined_mask = refined_mask.astype(np.uint8)
                                if refined_mask.max() <= 1:
                                    refined_mask = refined_mask * 255

                            # Обновляем координаты на основе улучшенной маски (если bbox обновлен)
                            if refined_bbox is not None:
                                word['x'], word['y'], word['w'], word['h'] = refined_bbox

                            # Сохраняем улучшенную маску для слова (используем то же поле для совместимости)
                            word['sam_mask'] = refined_mask
                        else:
                            word['sam_mask'] = None

                    except Exception as e:
                        print(f"[AlgorithmicRefiner] Error processing word: {e}")
                        import traceback
                        traceback.print_exc()
                        word['sam_mask'] = None
            else:
                # Если рефайнмент не используется, добавляем None для совместимости
                for word in merged_words:
                    word['sam_mask'] = None

            return {
                'success': True,
                'num_bubbles': len(bubbles),
                'num_chars': len(char_detections),
                'num_words': len(merged_words),
                'detection_time': detection_time,
                'bubble_detections': bubbles,
                'char_detections': char_detections,
                'word_detections': merged_words,
                'avg_chars_per_word': len(char_detections) / len(merged_words) if merged_words else 0
            }

        except Exception as e:
            import traceback
            traceback.print_exc()
            return {
                'success': False,
                'error': str(e)
            }

    def _remove_duplicates(self, detections: List[Dict], iou_threshold: float = 0.5) -> List[Dict]:
        """Удалить дубликаты детекций по IoU"""
        if not detections:
            return []

        # Сортируем по confidence
        sorted_dets = sorted(detections, key=lambda d: d['confidence'], reverse=True)
        keep = []

        for det in sorted_dets:
            is_dup = False
            for kept in keep:
                iou = self._calc_iou(det, kept)
                if iou > iou_threshold:
                    is_dup = True
                    break

            if not is_dup:
                keep.append(det)

        print(f"[Tuner] Removed {len(detections) - len(keep)} duplicates ({len(detections)} -> {len(keep)})")
        return keep

    def _calc_iou(self, box1: Dict, box2: Dict) -> float:
        """Вычислить IoU двух боксов"""
        x1 = max(box1['x'], box2['x'])
        y1 = max(box1['y'], box2['y'])
        x2 = min(box1['x'] + box1['w'], box2['x'] + box2['w'])
        y2 = min(box1['y'] + box1['h'], box2['y'] + box2['h'])

        inter_w = max(0, x2 - x1)
        inter_h = max(0, y2 - y1)
        inter_area = inter_w * inter_h

        union_area = (box1['w'] * box1['h']) + (box2['w'] * box2['h']) - inter_area

        return inter_area / union_area if union_area > 0 else 0

    def visualize_results(
        self,
        image_path: str,
        bubble_dets: List[Dict],
        char_dets: List[Dict],
        word_dets: List[Dict]
    ) -> np.ndarray:
        """
        Визуализировать детекции баблов, букв и слов

        Args:
            image_path: Путь к изображению
            bubble_dets: Детекции баблов
            char_dets: Детекции букв
            word_dets: Детекции слов (объединенные)

        Returns:
            Изображение с визуализацией (3 варианта)
        """
        img = cv2.imread(image_path)
        if img is None:
            return None

        img_h, img_w = img.shape[:2]

        # Создаем три изображения: баблы, буквы, слова
        img_bubbles = img.copy()
        img_chars = img.copy()
        img_words = img.copy()

        # Рисуем баблы (синие)
        for bubble in bubble_dets:
            cv2.rectangle(img_bubbles,
                         (bubble['x'], bubble['y']),
                         (bubble['x'] + bubble['w'], bubble['y'] + bubble['h']),
                         (255, 0, 0), 1)

            # Confidence
            text = f"{bubble['confidence']:.2f}"
            cv2.putText(img_bubbles, text,
                       (bubble['x'], bubble['y'] - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

        # Рисуем буквы (красные)
        for char in char_dets:
            cv2.rectangle(img_chars,
                         (char['x'], char['y']),
                         (char['x'] + char['w'], char['y'] + char['h']),
                         (0, 0, 255), 1)

        # Рисуем слова (зеленые) - с поддержкой наклона
        for word in word_dets:
            if word.get('rotated_box') is not None:
                # Рисуем повернутый бокс (для наклонного текста)
                points = np.array(word['rotated_box'], dtype=np.int32)
                cv2.polylines(img_words, [points], True, (0, 255, 0), 1)

                # Подпись с количеством букв (в центре повернутого бокса)
                text = f"{word['num_chars']}ch"
                center_x = int(np.mean([pt[0] for pt in points]))
                center_y = int(np.mean([pt[1] for pt in points]))
                cv2.putText(img_words, text,
                           (center_x - 20, center_y - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            else:
                # Обычный прямоугольник
                cv2.rectangle(img_words,
                             (word['x'], word['y']),
                             (word['x'] + word['w'], word['y'] + word['h']),
                             (0, 255, 0), 1)

                # Подпись с количеством букв
                text = f"{word['num_chars']}ch"
                cv2.putText(img_words, text,
                           (word['x'], word['y'] - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Создаем горизонтальный canvas для трех изображений
        gap = 20
        header_h = 60
        canvas_w = img_w * 3 + gap * 4
        canvas_h = img_h + header_h + gap * 2
        canvas = np.ones((canvas_h, canvas_w, 3), dtype=np.uint8) * 240

        # Размещаем изображения
        y_offset = gap + header_h
        canvas[y_offset:y_offset+img_h, gap:gap+img_w] = img_bubbles
        canvas[y_offset:y_offset+img_h, gap*2+img_w:gap*2+img_w*2] = img_chars
        canvas[y_offset:y_offset+img_h, gap*3+img_w*2:gap*3+img_w*3] = img_words

        # Заголовки
        cv2.rectangle(canvas, (gap, gap), (gap+img_w, gap+header_h-10), (255, 255, 255), -1)
        cv2.putText(canvas, f"Bubbles: {len(bubble_dets)}", (gap+10, gap+40),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0), 2)

        cv2.rectangle(canvas, (gap*2+img_w, gap), (gap*2+img_w*2, gap+header_h-10), (255, 255, 255), -1)
        cv2.putText(canvas, f"Characters: {len(char_dets)}", (gap*2+img_w+10, gap+40),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

        cv2.rectangle(canvas, (gap*3+img_w*2, gap), (gap*3+img_w*3, gap+header_h-10), (255, 255, 255), -1)
        cv2.putText(canvas, f"Words: {len(word_dets)}", (gap*3+img_w*2+10, gap+40),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

        return canvas

    def visualize_masks(
        self,
        image_path: str,
        char_dets: List[Dict],
        word_dets: List[Dict]
    ) -> np.ndarray:
        """
        Визуализировать маски детекций: слева YOLOv8 (буквы), справа Algorithmic Refiner (слова)

        Args:
            image_path: Путь к изображению
            char_dets: Детекции букв с масками YOLOv8
            word_dets: Детекции слов с улучшенными масками от Algorithmic Refiner

        Returns:
            Изображение с визуализацией масок
        """
        img = cv2.imread(image_path)
        if img is None:
            return None

        img_h, img_w = img.shape[:2]

        # Создаем два изображения: YOLOv8 маски (буквы) и Algorithmic Refiner маски (слова)
        img_yolo = img.copy()
        img_refined = img.copy()

        # Создаем общие маски для всех детекций
        yolo_combined_mask = np.zeros((img_h, img_w), dtype=np.uint8)
        refined_combined_mask = np.zeros((img_h, img_w), dtype=np.uint8)

        yolo_count = 0
        refined_count = 0

        # Собираем маски YOLOv8 из букв
        for char in char_dets:
            # Маска от YOLOv8
            if char.get('yolo_mask') is not None:
                yolo_mask = char['yolo_mask']
                if yolo_mask.size > 0:
                    # Нормализуем маску если нужно
                    if yolo_mask.dtype == bool:
                        yolo_mask = yolo_mask.astype(np.uint8) * 255
                    elif yolo_mask.max() <= 1:
                        yolo_mask = (yolo_mask * 255).astype(np.uint8)
                    else:
                        yolo_mask = yolo_mask.astype(np.uint8)

                    # Проверяем размер
                    if yolo_mask.shape != (img_h, img_w):
                        yolo_mask = cv2.resize(yolo_mask, (img_w, img_h), interpolation=cv2.INTER_NEAREST)

                    if yolo_mask.shape == (img_h, img_w):
                        yolo_combined_mask = np.maximum(yolo_combined_mask, yolo_mask)
                        yolo_count += 1

        # Собираем маски Algorithmic Refiner из слов
        for word in word_dets:
            # Улучшенная маска от Algorithmic Refiner для слова
            if word.get('sam_mask') is not None:
                refined_mask = word['sam_mask']

                if refined_mask.size > 0:
                    # Нормализуем маску если нужно
                    if refined_mask.dtype == bool:
                        refined_mask = refined_mask.astype(np.uint8) * 255
                    elif refined_mask.max() <= 1:
                        refined_mask = (refined_mask * 255).astype(np.uint8)
                    else:
                        refined_mask = refined_mask.astype(np.uint8)

                    # Проверяем размер маски
                    if refined_mask.shape != (img_h, img_w):
                        refined_mask = cv2.resize(refined_mask, (img_w, img_h), interpolation=cv2.INTER_NEAREST)

                    # Проверяем, что маска не пустая
                    if np.sum(refined_mask > 0) > 0:
                        refined_combined_mask = np.maximum(refined_combined_mask, refined_mask)
                        refined_count += 1

        print(f"[Masks] Found {yolo_count} YOLOv8 masks (from letters) and {refined_count} Algorithmic Refiner masks (from words)")
        print(f"[Masks] Algorithmic Refinement enabled: {self.use_algorithmic_refinement}, refiner available: {self.algorithmic_refiner is not None if hasattr(self, 'algorithmic_refiner') else False}")

        # Показываем статистику по маскам
        if yolo_count > 0:
            yolo_pixels = np.sum(yolo_combined_mask > 0)
            print(f"[Masks] YOLOv8 (letters): {yolo_pixels} pixels in combined mask")
        if refined_count > 0:
            refined_pixels = np.sum(refined_combined_mask > 0)
            print(f"[Masks] Algorithmic Refiner (words): {refined_pixels} pixels in combined mask")

        # Убеждаемся, что маски в формате 0/255 (uint8)
        # YOLOv8 маска
        if yolo_count > 0:
            if yolo_combined_mask.max() <= 1:
                yolo_combined_mask = (yolo_combined_mask * 255).astype(np.uint8)
            else:
                yolo_combined_mask = yolo_combined_mask.astype(np.uint8)

        # Algorithmic Refiner маска
        if refined_count > 0:
            if refined_combined_mask.max() <= 1:
                refined_combined_mask = (refined_combined_mask * 255).astype(np.uint8)
            else:
                refined_combined_mask = refined_combined_mask.astype(np.uint8)

        # Отладочное сохранение масок
        debug_dir = os.path.join(self.output_dir, "debug_masks")
        os.makedirs(debug_dir, exist_ok=True)
        img_name_base = os.path.splitext(os.path.basename(image_path))[0]

        if yolo_count > 0:
            debug_yolo_path = os.path.join(debug_dir, f"{img_name_base}_yolo_mask.png")
            cv2.imwrite(debug_yolo_path, yolo_combined_mask)
            print(f"[Masks] Saved YOLOv8 mask to {debug_yolo_path}")

        if refined_count > 0:
            debug_refined_path = os.path.join(debug_dir, f"{img_name_base}_refined_mask.png")
            cv2.imwrite(debug_refined_path, refined_combined_mask)
            print(f"[Masks] Saved Algorithmic Refiner mask to {debug_refined_path}")
            print(f"[Masks] Algorithmic Refiner mask stats: min={refined_combined_mask.min()}, max={refined_combined_mask.max()}, sum={np.sum(refined_combined_mask > 0)}")

        # Упрощенная визуализация масок для оценки точности
        def draw_mask_simple(image, mask, color=(0, 0, 255)):
            """
            Простое отображение маски: тонкая полупрозрачная заливка + контур
            Позволяет видеть оригинальное изображение и оценить точность
            """
            if mask is None or mask.size == 0 or np.sum(mask > 0) == 0:
                return image

            out = image.copy()
            mask_binary = (mask > 0)

            # Тонкая полупрозрачная заливка (alpha=0.25 для лучшей видимости оригинала)
            colored_mask = np.zeros_like(image)
            colored_mask[mask_binary] = color
            out = cv2.addWeighted(out, 0.75, colored_mask, 0.25, 0)

            # Контур маски для четкого обозначения границ
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, contours, -1, color, 1)

            return out

        # Накладываем маски с упрощенной визуализацией
        if yolo_count > 0:
            img_yolo = draw_mask_simple(img_yolo, yolo_combined_mask, color=(0, 0, 255))
        else:
            print("[Masks] WARNING: No YOLOv8 masks to display")

        if refined_count > 0:
            img_refined = draw_mask_simple(img_refined, refined_combined_mask, color=(0, 255, 0))
        else:
            print("[Masks] WARNING: No Algorithmic Refiner masks to display")

        # Bbox убраны для лучшей визуализации масок - контуры масок показывают границы

        # Создаем горизонтальный canvas для двух изображений
        gap = 20
        header_h = 60
        canvas_w = img_w * 2 + gap * 3
        canvas_h = img_h + header_h + gap * 2
        canvas = np.ones((canvas_h, canvas_w, 3), dtype=np.uint8) * 240

        # Размещаем изображения
        y_offset = gap + header_h
        canvas[y_offset:y_offset+img_h, gap:gap+img_w] = img_yolo
        canvas[y_offset:y_offset+img_h, gap*2+img_w:gap*2+img_w*2] = img_refined

        # Заголовки
        cv2.rectangle(canvas, (gap, gap), (gap+img_w, gap+header_h-10), (255, 255, 255), -1)
        cv2.putText(canvas, f"YOLOv8 (Letters): {yolo_count}", (gap+10, gap+40),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

        cv2.rectangle(canvas, (gap*2+img_w, gap), (gap*2+img_w*2, gap+header_h-10), (255, 255, 255), -1)
        cv2.putText(canvas, f"Algorithmic Refiner (Words): {refined_count}", (gap*2+img_w+10, gap+40),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

        return canvas

    def run_tuning(self):
        """Запустить тюнинг с разными параметрами space_threshold"""
        print("\n" + "=" * 80)
        print("TWO-STAGE DETECTION: Bubbles (v4_medium) -> Characters (segment)")
        print("=" * 80)

        # Информация об Algorithmic Refinement
        if not self.use_algorithmic_refinement:
            print("\n[INFO] Algorithmic Refinement is DISABLED")
            print(f"[INFO] Algorithmic refinement uses Adaptive Threshold and morphology")
            print(f"[INFO] No external libraries required - pure OpenCV implementation")
            print("")

        # Получаем тестовые изображения
        test_images = self.get_test_images()
        if not test_images:
            print("[ERROR] No test images found!")
            return

        # Тестируем разные пороги для пробелов
        space_thresholds = [0.2, 0.4, 0.6, 0.8, 1, 1.2, 1.5, 2.0, 2.5]

        print(f"\n[Tuner] Testing {len(space_thresholds)} space thresholds on {len(test_images)} images")
        print(f"[Tuner] Space thresholds: {space_thresholds}")

        # Загружаем модели
        print(f"\n[Tuner] Loading models...")
        try:
            # Патчим torch.load для загрузки старых моделей (PyTorch 2.6+)
            import torch

            _original_torch_load = torch.load

            def patched_torch_load(*args, **kwargs):
                kwargs['weights_only'] = False
                return _original_torch_load(*args, **kwargs)

            torch.load = patched_torch_load
            print("[Tuner] Patched torch.load for old model compatibility")

            # Загружаем модель сегментации
            segment_model = YOLO(self.segment_model_path)
            print(f"[Tuner] Segment model loaded!")

            # Восстанавливаем оригинальный torch.load
            torch.load = _original_torch_load

            # v4_medium будет загружен через SAHI в process_image
            print(f"[Tuner] Models ready!")

        except Exception as e:
            print(f"[ERROR] Failed to load models: {e}")
            import traceback
            traceback.print_exc()
            return

        # Создаем фиктивную модель для v4_medium (будет загружена в process_image)
        bubble_model = None

        # Обрабатываем каждое изображение
        for img_idx, image_path in enumerate(test_images, 1):
            img_name = os.path.basename(image_path)
            print(f"\n{'-' * 80}")
            print(f"[{img_idx}/{len(test_images)}] Processing: {img_name}")
            print(f"{'-' * 80}")

            # Инициализируем переменные для окон
            viewer = None
            masks_viewer = None

            # Тестируем разные пороги
            for threshold in space_thresholds:
                print(f"  Testing space_threshold={threshold}...")

                result = self.process_image(
                    image_path,
                    bubble_model,  # не используется, загрузка внутри
                    segment_model,
                    bubble_conf=0.10,
                    segment_conf=0.1,  # Снижен для лучшей детекции
                    iou=0.5,
                    space_threshold=threshold
                )

                if result['success']:
                    print(f"    Bubbles: {result['num_bubbles']}, "
                          f"Characters: {result['num_chars']}, "
                          f"Words: {result['num_words']} "
                          f"({result['avg_chars_per_word']:.1f} chars/word), "
                          f"Time: {result['detection_time']:.2f}s")

                    # Визуализируем лучший вариант (1.0)
                    if threshold == 0.4:
                        canvas = self.visualize_results(
                            image_path,
                            result['bubble_detections'],
                            result['char_detections'],
                            result['word_detections']
                        )

                        if canvas is not None:
                            # Сохраняем
                            output_path = os.path.join(self.output_dir, f"seg_{img_name}")
                            cv2.imwrite(output_path, canvas)
                            print(f"    Saved visualization to {output_path}")

                            # Показываем с возможностью зума (Ctrl+Wheel)
                            window_name = f"Results: {img_name} (Ctrl+Wheel to zoom)"
                            viewer = ImageViewer(window_name, canvas)

                        # Визуализируем маски в отдельном окне (всегда, для отладки)
                        masks_canvas = self.visualize_masks(
                            image_path,
                            result['char_detections'],
                            result['word_detections']
                        )

                        if masks_canvas is not None:
                            # Сохраняем
                            masks_output_path = os.path.join(self.output_dir, f"masks_{img_name}")
                            cv2.imwrite(masks_output_path, masks_canvas)
                            print(f"    Saved masks visualization to {masks_output_path}")

                            # Показываем в отдельном окне
                            masks_window_name = f"Masks: {img_name} (Ctrl+Wheel to zoom)"
                            print(f"    Creating masks window: {masks_window_name}")
                            masks_viewer = ImageViewer(masks_window_name, masks_canvas)
                            print(f"    Masks window created successfully")
                        else:
                            print(f"    WARNING: Masks canvas is None, skipping masks visualization")
                else:
                    print(f"    ERROR: {result.get('error', 'Unknown')}")

            print(f"\n  Press any key to continue (or 'q' to quit)...")

            # Ждем нажатия клавиши (работает для всех открытых окон)
            key = cv2.waitKey(0) & 0xFF

            # Уничтожаем окна
            if viewer is not None:
                viewer.destroy()
            if masks_viewer is not None:
                masks_viewer.destroy()
            cv2.destroyAllWindows()

            if key == ord('q') or key == ord('Q'):
                print("\n[Tuner] Interrupted by user")
                break

        cv2.destroyAllWindows()
        print("\n[Tuner] Tuning complete!")


def main():
    """Main entry point"""
    BUBBLE_MODEL_PATH = r"C:\Users\1\PycharmProjects\ManhwaHelperUI\manhwa_models\manhwa_detect_v4_medium.pt"
    SEGMENT_MODEL_PATH = r"C:\Users\1\PycharmProjects\ManhwaHelperUI\manhwa_models\manhwa_segment_v1_large.pt"
    TEST_IMAGES_DIR = r"C:\Users\1\PycharmProjects\ManhwaHelperUI\dataset_updates\2025-12-24_train"
    OUTPUT_DIR = "segment_tuning_results"

    # Algorithmic Refinement - не требует внешних библиотек
    # Использует гибридный подход: Adaptive Threshold (для тонкого текста) + OTSU (для жирного текста)
    # Объединение через OR дает лучшее из двух миров:
    # - OTSU заполняет "дырки" внутри букв, которые создал Adaptive
    # - Adaptive восстанавливает тонкие "хвостики", которые съел OTSU
    # Автоматически определяет тип текста (темный/светлый) и поддерживает инвертированный текст
    # (белый текст на черном фоне, например, крики героя в темноте)

    # Проверяем наличие моделей
    if not os.path.exists(BUBBLE_MODEL_PATH):
        print(f"[ERROR] Bubble model not found: {BUBBLE_MODEL_PATH}")
        return

    if not os.path.exists(SEGMENT_MODEL_PATH):
        print(f"[ERROR] Segment model not found: {SEGMENT_MODEL_PATH}")
        return

    # Проверяем наличие тестовых изображений
    if not os.path.exists(TEST_IMAGES_DIR):
        print(f"[ERROR] Test images directory not found: {TEST_IMAGES_DIR}")
        return

    # ВАЖНО: Выберите тип рефайнмента (приоритет: PaddleRefiner > ManhwaTextRefiner > AlgorithmicRefiner)
    # use_paddle_refiner=True - использует PaddleOCR DBNet (нейросетевая сегментация, pixel-perfect)
    # use_manhwa_refiner=True - использует ManhwaTextRefiner с агрессивным разделением glow
    # use_manhwa_refiner=False - использует AlgorithmicRefiner (быстрее, но может захватывать glow)
    USE_PADDLE_REFINER = True   # РЕКОМЕНДУЕТСЯ для pixel-perfect сегментации (требует PaddleOCR)
    USE_MANHWA_REFINER = False  # РЕКОМЕНДУЕТСЯ для текста с glow эффектами (если PaddleRefiner отключен)
    
    # Параметры PaddleRefiner (используется если use_paddle_refiner=True)
    # Согласно документации PaddleOCR v3.x: https://www.paddleocr.ai/latest/en/version3.x/pipeline_usage/OCR.html
    paddle_refiner_params = {
        'use_gpu': True,                  # Использовать GPU для PaddleOCR
        'lang': 'korean',                     # Язык для детекции ('en', 'korean', и т.д.)
        'text_det_thresh': 0.3,          # Порог для пикселей детекции (новое имя в v3.x)
        'text_det_box_thresh': 0.6,      # Порог для боксов детекции (новое имя в v3.x, по умолчанию 0.6)
        'dilation_iter': 0,               # Количество итераций расширения (0 = максимальная точность, без расширения)
        'dilation_kernel_size': 3,       # Размер ядра для расширения
        'use_supersampling': True,       # Использовать суперсэмплинг для более точных краев (если use_hybrid_approach=False)
        'supersample_scale': 2,          # Масштаб суперсэмплинга (2-4, больше = точнее, но медленнее)
        'use_hybrid_approach': True,     # Гибридный подход: PaddleOCR ROI + пороговая обработка для точной маски пикселей
        'use_adaptive_threshold': True   # Использовать адаптивный порог (True) или Otsu (False) в гибридном подходе
    }
    
    # Параметры алгоритмического рефайнмента (используется если другие отключены)
    refinement_params = {
        'dilate_kernel_size': 5,
        'dilate_iterations': 4,
        'adaptive_block_size': 15,
        'adaptive_c': 8,
        'otsu_blur_size': 3,
        'clean_kernel_size': 2
    }
    
    # Параметры ManhwaTextRefiner (используется если use_manhwa_refiner=True и use_paddle_refiner=False)
    manhwa_refiner_params = {
        'use_kmeans': True,              # Включить K-Means для разделения glow
        'use_crf': True,                 # Использовать CRF (если доступен)
        'kmeans_k': 3,                    # 3 кластера: текст, glow, фон
        'crf_iterations': 5,
        'crf_xy_std': 3.0,
        'crf_rgb_std': 3.0,
        'crf_compat': 3.0,
        'grabcut_iterations': 5,
        'adaptive_block_size': 15,
        'adaptive_c': 8,
        'otsu_blur_size': 3,
        'morph_close_kernel': 3,
        'morph_close_iterations': 2,
        'noise_removal_size': 2
    }

    # Создаем тюнер с выбранным типом рефайнмента
    tuner = SegmentModelTuner(
        bubble_model_path=BUBBLE_MODEL_PATH,
        segment_model_path=SEGMENT_MODEL_PATH,
        test_images_dir=TEST_IMAGES_DIR,
        output_dir=OUTPUT_DIR,
        use_algorithmic_refinement=not USE_PADDLE_REFINER and not USE_MANHWA_REFINER,
        refinement_params=refinement_params,
        use_manhwa_refiner=USE_MANHWA_REFINER and not USE_PADDLE_REFINER,
        manhwa_refiner_params=manhwa_refiner_params,
        use_paddle_refiner=USE_PADDLE_REFINER,  # Включаем PaddleRefiner для pixel-perfect сегментации
        paddle_refiner_params=paddle_refiner_params
    )

    # Запускаем тюнинг
    tuner.run_tuning()


# ============================================================================
# Пример использования ManhwaTextRefiner:
# ============================================================================
"""
# Пример 1: Базовое использование
refiner = ManhwaTextRefiner(
    use_kmeans=True,      # Включить K-Means для разделения glow
    use_crf=True,         # Использовать CRF (если доступен)
    kmeans_k=3,          # 3 кластера: текст, glow, фон
    detect_glow=True      # Автоматически определять glow
)

# Пример 2: Рефайнмент одной детекции
image = cv2.imread("manga_page.jpg")
bbox = (x, y, w, h)  # Координаты от YOLO
yolo_mask = ...  # Маска от YOLOv8-seg

refined_mask = refiner.refine_detection(
    image=image,
    bbox=bbox,
    yolo_mask=yolo_mask,
    detect_glow=True
)

# Пример 3: Полный пайплайн с Bubble Detector и Text Segmenter
bubble_model = YOLO("bubble_detector.pt")
segment_model = YOLO("text_segmenter.pt")

# 1. Детекция баблов
bubbles = bubble_model(image)[0]

for bubble in bubbles.boxes:
    # 2. Кроп бабла
    x1, y1, x2, y2 = bubble.xyxy[0].cpu().numpy()
    bubble_crop = image[int(y1):int(y2), int(x1):int(x2)]
    
    # 3. Сегментация текста внутри бабла
    text_results = segment_model(bubble_crop, conf=0.1)[0]
    
    for i, mask in enumerate(text_results.masks.data):
        # 4. Рефайнмент с glow separation
        yolo_mask = (mask.cpu().numpy() * 255).astype(np.uint8)
        refined = refiner.refine_with_glow_separation(
            image=bubble_crop,
            yolo_mask=yolo_mask,
            detect_glow=True
        )
        
        # 5. Использование уточненной маски
        # refined содержит только glyph body, без glow эффекта
"""

# ============================================================================
# Пример использования PaddleRefiner:
# ============================================================================
"""
# Пример 1: Базовое использование PaddleRefiner (PaddleOCR v3.x)
refiner = PaddleRefiner(
    use_gpu=True,              # Использовать GPU для PaddleOCR
    lang='en',                 # Язык для детекции
    text_det_thresh=0.3,      # Порог для пикселей детекции (новое имя в v3.x)
    text_det_box_thresh=0.6,  # Порог для боксов детекции (новое имя в v3.x)
    dilation_iter=0,           # Количество итераций расширения (0 = максимальная точность)
    dilation_kernel_size=3,   # Размер ядра для расширения
    use_supersampling=True,    # Использовать суперсэмплинг для более точных краев (если use_hybrid_approach=False)
    supersample_scale=2,       # Масштаб суперсэмплинга (2-4)
    use_hybrid_approach=True, # Гибридный подход: PaddleOCR ROI + пороговая обработка для точной маски пикселей
    use_adaptive_threshold=True # Использовать адаптивный порог (True) или Otsu (False)
)

# Пример 2: Рефайнмент одной детекции
image = cv2.imread("manga_page.jpg")
bbox = (x, y, w, h)  # Координаты от YOLO

refined_mask = refiner.refine_detection(
    image=image,
    bbox=bbox
)

# Пример 3: Полный пайплайн с Bubble Detector и Text Segmenter
bubble_model = YOLO("bubble_detector.pt")
segment_model = YOLO("text_segmenter.pt")

# 1. Детекция баблов
bubbles = bubble_model(image)[0]

for bubble in bubbles.boxes:
    # 2. Кроп бабла
    x1, y1, x2, y2 = bubble.xyxy[0].cpu().numpy()
    bubble_crop = image[int(y1):int(y2), int(x1):int(x2)]
    
    # 3. Сегментация текста внутри бабла
    text_results = segment_model(bubble_crop, conf=0.1)[0]
    
    for i, box in enumerate(text_results.boxes):
        # 4. Рефайнмент с PaddleOCR DBNet
        x, y, w, h = box.xywh[0].cpu().numpy()
        refined = refiner.refine_detection(
            image=bubble_crop,
            bbox=(int(x), int(y), int(w), int(h))
        )
        
        # 5. Использование уточненной маски
        # refined содержит pixel-perfect маску текста от DBNet
"""


if __name__ == "__main__":
    main()
