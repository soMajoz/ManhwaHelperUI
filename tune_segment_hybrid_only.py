import os
import json
import html
from dataclasses import dataclass, field
from glob import glob
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path

import cv2
import numpy as np
try:
    from scipy import stats
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    print("[TextStyle] WARNING: scipy not available. Gradient detection will be disabled.")
try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.colors import rgb2lab
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("[Refiner] WARNING: matplotlib not available. Debug visualization will be limited.")

# Патчим ultralytics для загрузки старых моделей с кастомным лоссом (BCEDiceLoss и т.п.)
try:
    from legacy_loss_patch import patch_ultralytics_losses

    patch_ultralytics_losses()
except Exception as e:
    print(f"[Hybrid] WARNING: failed to apply legacy_loss_patch: {e}")

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None
    print("[Hybrid] WARNING: ultralytics not installed. Bubble/segmentation models will not work.")

try:
    from sahi import AutoDetectionModel
    from sahi.predict import get_sliced_prediction
    SAHI_AVAILABLE = True
except ImportError:
    AutoDetectionModel = None
    get_sliced_prediction = None
    SAHI_AVAILABLE = False
    print("[Hybrid] WARNING: sahi not installed. Bubble detection via slicing will be disabled.")


def _bgr_to_hex(b: float, g: float, r: float) -> str:
    return "#{:02x}{:02x}{:02x}".format(int(np.clip(r, 0, 255)), int(np.clip(g, 0, 255)), int(np.clip(b, 0, 255)))


class YOLOStyleAnalyzer:
    """
    Простой анализатор стилей текста на основе классов детекции YOLO сегментации.
    Логика:
    - Класс 0 = текст (основной)
    - Если детектируется класс обводки (обычно 1) - исключаем пересечения с текстом
    - Если детектируется класс свечения (обычно 2) - исключаем пересечения с текстом и обводкой
    """
    
    def __init__(self, gradient_threshold: float = 30.0):
        """
        Args:
            gradient_threshold: минимальная разница цветов для определения градиента
        """
        self.gradient_threshold = gradient_threshold
    
    def analyze_from_yolo_classes(
        self,
        image: np.ndarray,
        class_masks: Dict[int, np.ndarray],
    ) -> Dict[str, Any]:
        """
        Анализирует стили текста на основе классов детекции YOLO.
        
        Args:
            image: BGR изображение
            class_masks: словарь {class_id: mask} с масками для каждого класса
        
        Returns:
            dict с параметрами стиля: {'text': {...}, 'stroke': {...}, 'glow': {...}}
        """
        if image.shape[:2] != list(class_masks.values())[0].shape[:2] if class_masks else (0, 0):
            return {
                'text': {'exists': False},
                'stroke': {'exists': False},
                'glow': {'exists': False},
            }
        
        # Конвертируем в LAB для анализа цветов
        lab_image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        
        # Класс 0 = текст (обязательный)
        text_mask = class_masks.get(0, np.zeros(image.shape[:2], dtype=np.uint8))
        if np.sum(text_mask > 0) == 0:
            return {
                'text': {'exists': False},
                'stroke': {'exists': False},
                'glow': {'exists': False},
            }
        
        # Анализ текста
        text_analysis = self._analyze_text_colors(image, lab_image, text_mask)
        
        # Класс 1 = обводка (если есть)
        stroke_mask_raw = class_masks.get(1, None)
        stroke_analysis = {'exists': False}
        if stroke_mask_raw is not None and np.sum(stroke_mask_raw > 0) > 0:
            # Исключаем пересечения с текстом
            stroke_mask_clean = cv2.bitwise_and(stroke_mask_raw, cv2.bitwise_not(text_mask))
            if np.sum(stroke_mask_clean > 0) > 0:
                stroke_analysis = self._analyze_stroke_from_mask(image, lab_image, stroke_mask_clean, text_analysis)
        
        # Класс 2 = свечение (если есть)
        glow_mask_raw = class_masks.get(2, None)
        glow_analysis = {'exists': False}
        if glow_mask_raw is not None and np.sum(glow_mask_raw > 0) > 0:
            # Исключаем пересечения с текстом и обводкой
            combined_exclude = text_mask.copy()
            if stroke_mask_raw is not None:
                combined_exclude = cv2.bitwise_or(combined_exclude, stroke_mask_raw)
            glow_mask_clean = cv2.bitwise_and(glow_mask_raw, cv2.bitwise_not(combined_exclude))
            if np.sum(glow_mask_clean > 0) > 0:
                glow_analysis = self._analyze_glow_from_mask(image, lab_image, glow_mask_clean, text_mask)
        
        return {
            'text': text_analysis,
            'stroke': stroke_analysis,
            'glow': glow_analysis,
        }
    
    
    def _analyze_text_colors(
        self,
        image: np.ndarray,
        lab_image: np.ndarray,
        text_mask: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Анализирует цвета основного текста и определяет наличие градиента.
        """
        if cv2.countNonZero(text_mask) == 0:
            return {'exists': False}
        
        # Извлекаем пиксели текста
        text_pixels_bgr = image[text_mask > 0]
        text_pixels_lab = lab_image[text_mask > 0]
        
        if len(text_pixels_bgr) < 10:
            return {'exists': False}
        
        # Определяем основной цвет через медиану (устойчивее к выбросам)
        main_color_bgr = np.median(text_pixels_bgr, axis=0).astype(np.uint8)
        main_color_lab = np.median(text_pixels_lab, axis=0)
        
        # Проверка на градиент: анализируем распределение цветов по позиции
        has_gradient, gradient_info = self._detect_gradient(
            image, text_mask, text_pixels_lab, main_color_lab
        )
        
        result = {
            'exists': True,
            'main_color': main_color_bgr.tolist(),
            'main_color_lab': main_color_lab.tolist(),  # Сохраняем для проверки обводки
            'has_gradient': has_gradient,
        }
        
        if has_gradient:
            result['gradient_start'] = gradient_info['start_color']
            result['gradient_end'] = gradient_info['end_color']
            result['gradient_direction'] = gradient_info['direction']
        
        return result
    
    def _detect_gradient(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        lab_pixels: np.ndarray,
        main_color_lab: np.ndarray,
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        Определяет наличие градиента через анализ цветовых изменений по направлениям.
        Использует корреляционный анализ Пирсона.
        """
        if not SCIPY_AVAILABLE:
            return False, {}
        
        # Получаем координаты пикселей текста
        coords = np.column_stack(np.where(mask > 0))
        
        if len(coords) < 20:
            return False, {}
        
        # Нормализуем координаты к [0, 1]
        coords_norm = coords.astype(float)
        y_min, y_max = coords_norm[:, 0].min(), coords_norm[:, 0].max()
        x_min, x_max = coords_norm[:, 1].min(), coords_norm[:, 1].max()
        
        if y_max - y_min < 1e-6 or x_max - x_min < 1e-6:
            return False, {}
        
        coords_norm[:, 0] = (coords_norm[:, 0] - y_min) / (y_max - y_min + 1e-6)
        coords_norm[:, 1] = (coords_norm[:, 1] - x_min) / (x_max - x_min + 1e-6)
        
        # Проверяем корреляцию цвета с позицией в разных направлениях
        best_correlation = 0
        best_direction = None
        
        # Тестируем 4 основных направления
        directions = {
            'vertical': coords_norm[:, 0],
            'horizontal': coords_norm[:, 1],
            'diagonal_1': (coords_norm[:, 0] + coords_norm[:, 1]) / 2,
            'diagonal_2': (coords_norm[:, 0] - coords_norm[:, 1] + 1) / 2,
        }
        
        # Используем L-канал для анализа градиента (яркость)
        l_channel = lab_pixels[:, 0]
        
        for dir_name, dir_values in directions.items():
            try:
                correlation, _ = stats.pearsonr(dir_values, l_channel)
                if abs(correlation) > abs(best_correlation):
                    best_correlation = correlation
                    best_direction = dir_name
            except Exception:
                continue
        
        # Градиент существует, если корреляция > порога
        has_gradient = abs(best_correlation) > 0.5
        
        if not has_gradient:
            return False, {}
        
        # Определяем крайние цвета градиента
        direction_values = directions[best_direction]
        
        # Берём пиксели из верхних и нижних 10% по направлению градиента
        sorted_indices = np.argsort(direction_values)
        n_edge = max(len(sorted_indices) // 10, 1)
        
        start_indices = sorted_indices[:n_edge]
        end_indices = sorted_indices[-n_edge:]
        
        start_coords = coords[start_indices]
        end_coords = coords[end_indices]
        
        start_color = np.median(image[start_coords[:, 0], start_coords[:, 1]], axis=0).astype(np.uint8)
        end_color = np.median(image[end_coords[:, 0], end_coords[:, 1]], axis=0).astype(np.uint8)
        
        # Проверяем, что цвета действительно различаются
        color_diff = np.linalg.norm(start_color.astype(float) - end_color.astype(float))
        
        if color_diff < self.gradient_threshold:
            return False, {}
        
        return True, {
            'start_color': start_color.tolist(),
            'end_color': end_color.tolist(),
            'direction': best_direction,
            'correlation': float(best_correlation),
        }
    
    def _analyze_stroke_from_mask(
        self,
        image: np.ndarray,
        lab_image: np.ndarray,
        stroke_mask: np.ndarray,
        text_analysis: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Простой анализ обводки из маски класса YOLO (уже очищенной от пересечений с текстом).
        """
        if cv2.countNonZero(stroke_mask) < 10:
            return {'exists': False, 'reason': 'insufficient_pixels'}
        
        # Анализ цветов обводки
        stroke_pixels_bgr = image[stroke_mask > 0]
        stroke_pixels_lab = lab_image[stroke_mask > 0]
        
        if len(stroke_pixels_bgr) < 5:
            return {'exists': False, 'reason': 'insufficient_pixels'}
        
        # Основной цвет обводки
        stroke_color_bgr = np.median(stroke_pixels_bgr, axis=0).astype(np.uint8)
        stroke_color_lab = np.median(stroke_pixels_lab, axis=0)
        
        # Проверка контраста с текстом
        text_color_lab = text_analysis.get('main_color_lab', None)
        if text_color_lab is not None:
            text_color_lab = np.array(text_color_lab)
            color_distance = np.linalg.norm(text_color_lab - stroke_color_lab)
            if color_distance < 15:  # Обводка должна отличаться от текста
                return {'exists': False, 'reason': 'low_contrast_with_text'}
        else:
            color_distance = 50.0  # Если нет текста для сравнения, считаем что есть контраст
        
        # Оценка толщины
        stroke_thickness = self._estimate_stroke_thickness(stroke_mask)
        
        return {
            'exists': True,
            'color': stroke_color_bgr.tolist(),
            'thickness': float(stroke_thickness),
            'contrast': float(color_distance),
            'confidence': min(color_distance / 100.0, 1.0),
        }
    
    def _analyze_glow_from_mask(
        self,
        image: np.ndarray,
        lab_image: np.ndarray,
        glow_mask: np.ndarray,
        text_mask: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Простой анализ свечения из маски класса YOLO (уже очищенной от пересечений).
        """
        if cv2.countNonZero(glow_mask) < 20:
            return {'exists': False, 'reason': 'insufficient_area'}
        
        # Анализ цветов свечения
        glow_pixels_bgr = image[glow_mask > 0]
        glow_pixels_lab = lab_image[glow_mask > 0]
        
        if len(glow_pixels_bgr) < 10:
            return {'exists': False, 'reason': 'insufficient_pixels'}
        
        glow_color_bgr = np.median(glow_pixels_bgr, axis=0).astype(np.uint8)
        glow_color_lab = np.median(glow_pixels_lab, axis=0)
        
        # Определяем тип свечения по яркости
        glow_luminance = glow_color_lab[0]
        
        # Для простоты считаем, что если яркость < 50, это тень, иначе свечение
        glow_type = 'shadow' if glow_luminance < 50 else 'glow'
        
        # Интенсивность (нормализуем яркость к [0, 1])
        intensity = glow_luminance / 100.0
        
        return {
            'exists': True,
            'color': glow_color_bgr.tolist(),
            'type': glow_type,
            'intensity': float(intensity),
            'confidence': 0.8,  # Базовая уверенность, т.к. YOLO уже детектировал
        }
    
    def _check_stroke_circularity(self, stroke_mask: np.ndarray, text_core: np.ndarray) -> float:
        """
        Проверяет, равномерно ли обводка окружает текст.
        Реальная обводка должна быть со всех сторон букв.
        """
        # Находим центр масс текста
        moments = cv2.moments(text_core)
        if moments['m00'] == 0:
            return 0.0
        
        cx = int(moments['m10'] / moments['m00'])
        cy = int(moments['m01'] / moments['m00'])
        
        # Делим на 8 секторов (как компас) и проверяем наличие обводки в каждом
        sectors_filled = 0
        num_sectors = 8
        
        y_coords, x_coords = np.where(stroke_mask > 0)
        
        if len(x_coords) == 0:
            return 0.0
        
        # Вычисляем углы для каждого пикселя обводки
        angles = np.arctan2(y_coords - cy, x_coords - cx)
        angles = (angles + np.pi) / (2 * np.pi) * num_sectors  # Нормализуем к [0, 8]
        
        # Проверяем, заполнен ли каждый сектор
        for sector in range(num_sectors):
            sector_pixels = np.sum((angles >= sector) & (angles < sector + 1))
            if sector_pixels > 2:  # Снизил порог с 3 до 2
                sectors_filled += 1
        
        # Circularity = доля заполненных секторов
        return sectors_filled / num_sectors
    
    def _estimate_stroke_thickness(self, stroke_mask: np.ndarray) -> float:
        """
        Оценивает среднюю толщину обводки через distance transform.
        """
        dist_transform = cv2.distanceTransform(stroke_mask, cv2.DIST_L2, 5)
        mean_thickness = np.mean(dist_transform[stroke_mask > 0])
        return mean_thickness
    
    
    def analyze_and_print(
        self,
        image: np.ndarray,
        class_masks: Dict[int, np.ndarray],
        component_id: int = 0,
    ) -> None:
        """Полный анализ по классам YOLO и вывод в консоль."""
        result = self.analyze_from_yolo_classes(image, class_masks)
        
        # Вывод основного текста
        if result['text']['exists']:
            main_color = result['text']['main_color']
            print(f"  [Компонент {component_id}] 📝 ОСНОВНОЙ ТЕКСТ:")
            print(f"    Цвет (BGR): ({main_color[0]:.0f}, {main_color[1]:.0f}, {main_color[2]:.0f})  HEX: {_bgr_to_hex(main_color[0], main_color[1], main_color[2])}")
            
            if result['text'].get('has_gradient', False):
                print(f"    🎨 ГРАДИЕНТ обнаружен!")
                grad_info = result['text']
                start_col = grad_info['gradient_start']
                end_col = grad_info['gradient_end']
                print(f"      Начальный цвет (BGR): ({start_col[0]:.0f}, {start_col[1]:.0f}, {start_col[2]:.0f})  HEX: {_bgr_to_hex(start_col[0], start_col[1], start_col[2])}")
                print(f"      Конечный цвет (BGR): ({end_col[0]:.0f}, {end_col[1]:.0f}, {end_col[2]:.0f})  HEX: {_bgr_to_hex(end_col[0], end_col[1], end_col[2])}")
                print(f"      Направление: {grad_info['gradient_direction']}")
            else:
                print(f"    ✓ Однородный цвет (без градиента)")
        else:
            print(f"  [Компонент {component_id}] ✗ Текст не обнаружен")
        
        # Вывод обводки
        if result['stroke']['exists']:
            stroke_color = result['stroke']['color']
            thickness = result['stroke'].get('thickness', 0.0)
            conf = result['stroke'].get('confidence', 0.0)
            contrast = result['stroke'].get('contrast', 0.0)
            print(f"  [Компонент {component_id}] 🖊️ ОБВОДКА (класс 1 YOLO):")
            print(f"    Цвет (BGR): ({stroke_color[0]:.0f}, {stroke_color[1]:.0f}, {stroke_color[2]:.0f})  HEX: {_bgr_to_hex(stroke_color[0], stroke_color[1], stroke_color[2])}")
            if thickness > 0:
                print(f"    Толщина: {thickness:.1f}px")
            if contrast > 0:
                print(f"    Контраст с текстом: {contrast:.1f} (LAB)")
            print(f"    Уверенность: {conf*100:.1f}%")
        else:
            reason = result['stroke'].get('reason', 'класс 1 не детектирован')
            print(f"  [Компонент {component_id}] ✗ Обводка не обнаружена ({reason})")
        
        # Вывод свечения
        if result['glow']['exists']:
            glow_color = result['glow']['color']
            intensity = result['glow'].get('intensity', 0.0)
            conf = result['glow'].get('confidence', 0.0)
            glow_type = result['glow'].get('type', 'glow')
            
            type_emoji = "🌑" if glow_type == 'shadow' else "✨"
            type_name = "ТЕНЬ" if glow_type == 'shadow' else "СВЕЧЕНИЕ"
            print(f"  [Компонент {component_id}] {type_emoji} ВНЕШНЕЕ {type_name} (класс 2 YOLO):")
            print(f"    Цвет (BGR): ({glow_color[0]:.0f}, {glow_color[1]:.0f}, {glow_color[2]:.0f})  HEX: {_bgr_to_hex(glow_color[0], glow_color[1], glow_color[2])}")
            print(f"    Тип: {glow_type}")
            if intensity > 0:
                print(f"    Интенсивность: {intensity*100:.1f}%")
            print(f"    Уверенность: {conf*100:.1f}%")
        else:
            reason = result['glow'].get('reason', 'класс 2 не детектирован')
            print(f"  [Компонент {component_id}] ✗ Свечение не обнаружено ({reason})")


@dataclass
class SegmentationConfig:
    """Конфигурация для системы уточнения сегментации текста."""
    
    # Pre-processing: Core Letter Extraction
    pre_erode_kernel_size: int = 2
    pre_erode_iterations: int = 1  # Эрозия для получения "core letter" без краев бабла
    
    # Stage 1: Mask Smoothing (консервативные настройки для отдельных букв)
    smooth_close_kernel_size: int = 2
    smooth_close_iterations: int = 1
    smooth_open_kernel_size: int = 2
    smooth_open_iterations: int = 1
    smooth_gaussian_size: int = 3
    smooth_gaussian_sigma: float = 0.5
    smooth_threshold: int = 127
    
    # Stage 2: Adaptive Dilation (минимальное расширение для букв)
    dilation_base_kernel_size: int = 3
    dilation_scale_factor: float = 0.05  # очень маленький множитель для букв
    dilation_min_kernel: int = 2
    dilation_max_kernel: int = 5  # ограничиваем максимальный размер
    dilation_use_elliptical: bool = True
    dilation_per_component: bool = True
    
    # Stage 3: Effect Detection
    outline_color_diff_threshold: float = 30.0  # BGR color distance
    outline_std_threshold: float = 15.0  # color uniformity
    glow_gradient_threshold: float = 5.0  # intensity gradient per pixel
    glow_distance_decay: float = 0.8  # expected decay rate
    bubble_area_ratio_threshold: float = 10.0  # bubble area / text area
    bubble_gradient_strength_threshold: float = 2.0  # weaker than outline
    
    # Stage 4: Intelligent Expansion (консервативные настройки для букв)
    expansion_max_iterations: int = 3  # максимум 3 итерации для букв
    expansion_kernel_step: int = 1  # маленький шаг
    expansion_stop_color_change: float = 25.0  # более чувствительный стоп
    expansion_stop_gradient_weak: float = 2.0  # более высокий порог градиента
    
    # Growth Limiters (строгие ограничения для букв)
    expansion_max_area_multiplier: float = 1.5  # не больше 1.5x от исходной площади (очень консервативно)
    expansion_max_radius_increase: float = 0.2  # не больше +20% к диагонали bbox
    expansion_stop_color_shift: float = 3.0  # очень чувствительный детектор однородного фона
    expansion_stop_std_threshold: float = 8.0  # более строгий порог для std
    
    def to_dict(self) -> Dict[str, Any]:
        """Преобразовать конфигурацию в словарь для сохранения."""
        return {
            'pre_erode_kernel_size': self.pre_erode_kernel_size,
            'pre_erode_iterations': self.pre_erode_iterations,
            'smooth_close_kernel_size': self.smooth_close_kernel_size,
            'smooth_close_iterations': self.smooth_close_iterations,
            'smooth_open_kernel_size': self.smooth_open_kernel_size,
            'smooth_open_iterations': self.smooth_open_iterations,
            'smooth_gaussian_size': self.smooth_gaussian_size,
            'smooth_gaussian_sigma': self.smooth_gaussian_sigma,
            'smooth_threshold': self.smooth_threshold,
            'dilation_base_kernel_size': self.dilation_base_kernel_size,
            'dilation_scale_factor': self.dilation_scale_factor,
            'dilation_min_kernel': self.dilation_min_kernel,
            'dilation_max_kernel': self.dilation_max_kernel,
            'dilation_use_elliptical': self.dilation_use_elliptical,
            'dilation_per_component': self.dilation_per_component,
            'outline_color_diff_threshold': self.outline_color_diff_threshold,
            'outline_std_threshold': self.outline_std_threshold,
            'glow_gradient_threshold': self.glow_gradient_threshold,
            'glow_distance_decay': self.glow_distance_decay,
            'bubble_area_ratio_threshold': self.bubble_area_ratio_threshold,
            'bubble_gradient_strength_threshold': self.bubble_gradient_strength_threshold,
            'expansion_max_iterations': self.expansion_max_iterations,
            'expansion_kernel_step': self.expansion_kernel_step,
            'expansion_stop_color_change': self.expansion_stop_color_change,
            'expansion_stop_gradient_weak': self.expansion_stop_gradient_weak,
            'expansion_max_area_multiplier': self.expansion_max_area_multiplier,
            'expansion_max_radius_increase': self.expansion_max_radius_increase,
            'expansion_stop_color_shift': self.expansion_stop_color_shift,
            'expansion_stop_std_threshold': self.expansion_stop_std_threshold,
        }


@dataclass
class ComponentStats:
    """Статистика для одного компонента (буквы)."""
    component_id: int
    area: int
    letter_bgr_mean: Tuple[float, float, float]
    letter_bgr_std: Tuple[float, float, float]
    letter_brightness_mean: float
    letter_brightness_std: float
    has_outline: bool = False
    has_glow: bool = False
    outline_confidence: float = 0.0
    glow_confidence: float = 0.0
    expansion_iterations: int = 0
    final_area: int = 0
    effect_region_area: int = 0
    effect_bgr_mean: Optional[Tuple[float, float, float]] = None
    color_distance_to_letter: float = 0.0
    gradient_magnitude: float = 0.0
    stopped_by: str = "max_iterations"  # причина остановки расширения


class SegmentationRefiner:
    """
    Система уточнения границ сегментации текста для манги/манхвы.
    
    Полный пайплайн:
    1. Сглаживание маски (удаление джиттера)
    2. Адаптивная дилатация (расширение на основе размера букв)
    3. Детекция эффектов (обводка, свечение)
    4. Интеллектуальное расширение (до границ эффектов)
    """
    
    def __init__(self, config: Optional[SegmentationConfig] = None):
        """
        Args:
            config: Конфигурация параметров. Если None, используется дефолтная.
        """
        self.config = config or SegmentationConfig()
        self._debug_data: Dict[str, Any] = {}
    
    def refine(
        self,
        image: np.ndarray,
        letter_mask: np.ndarray,
        debugger: Optional['DebugVisualizer'] = None,
        save_prefix: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Основной метод уточнения маски.
        
        Args:
            image: Исходное BGR изображение
            letter_mask: Бинарная маска букв от модели (uint8, 0-255)
            debugger: Визуализатор для отладки (опционально)
            save_prefix: Префикс для сохранения отладочных файлов
            
        Returns:
            Словарь с результатами:
            - final_mask: итоговая уточненная маска
            - has_outline: список булевых значений для каждого компонента
            - has_glow: список булевых значений для каждого компонента
            - expansion_stats: список ComponentStats для каждого компонента
            - smoothed_mask: сглаженная маска (Stage 1)
            - dilated_mask: дилатированная маска (Stage 2)
        """
        if image is None or letter_mask is None:
            return {'final_mask': letter_mask, 'has_outline': [], 'has_glow': [], 'expansion_stats': []}
        
        if image.shape[:2] != letter_mask.shape[:2]:
            print(f"[Refiner] Warning: image shape {image.shape[:2]} != mask shape {letter_mask.shape}")
            return {'final_mask': letter_mask, 'has_outline': [], 'has_glow': [], 'expansion_stats': []}
        
        self._debug_data = {'image': image.copy(), 'raw_mask': letter_mask.copy()}
        
        # Pre-processing: Core Letter Extraction (эрозия для отрезания краев бабла)
        core_mask = self._preprocess_core_letter(letter_mask)
        self._debug_data['core_mask'] = core_mask.copy()
        
        # Stage 1: Mask Smoothing
        smoothed_mask = self._stage1_smooth_mask(core_mask)
        self._debug_data['smoothed_mask'] = smoothed_mask.copy()
        
        # Stage 2: Adaptive Dilation
        dilated_mask, component_stats = self._stage2_adaptive_dilation(image, smoothed_mask)
        self._debug_data['dilated_mask'] = dilated_mask.copy()
        self._debug_data['components'] = component_stats
        
        # Stage 3 & 4: Effect Detection and Intelligent Expansion
        final_mask, expansion_stats = self._stage3_4_detect_and_expand(
            image, smoothed_mask, dilated_mask, component_stats
        )
        self._debug_data['final_mask'] = final_mask.copy()
        self._debug_data['expansion_stats'] = expansion_stats
        
        # Debug visualization
        if debugger is not None:
            debugger.visualize_pipeline(
                image=image,
                raw_mask=letter_mask,
                smoothed_mask=smoothed_mask,
                dilated_mask=dilated_mask,
                final_mask=final_mask,
                component_stats=expansion_stats,
                save_prefix=save_prefix,
                core_mask=core_mask,
            )
        
        has_outline = [stat.has_outline for stat in expansion_stats]
        has_glow = [stat.has_glow for stat in expansion_stats]
        
        return {
            'final_mask': final_mask,
            'has_outline': has_outline,
            'has_glow': has_glow,
            'expansion_stats': expansion_stats,
            'smoothed_mask': smoothed_mask,
            'dilated_mask': dilated_mask,
            'core_mask': core_mask,
        }
    
    def _preprocess_core_letter(self, mask: np.ndarray) -> np.ndarray:
        """
        Предобработка: эрозия для получения "core letter" без краев бабла.
        
        Если входная маска уже содержит весь бабл, эрозия отрежет края
        и оставит только ядро буквы.
        """
        if self.config.pre_erode_iterations <= 0:
            return mask
        
        kernel = np.ones(
            (self.config.pre_erode_kernel_size, self.config.pre_erode_kernel_size),
            np.uint8
        )
        core_mask = cv2.erode(mask, kernel, iterations=self.config.pre_erode_iterations)
        
        return core_mask
    
    def _stage1_smooth_mask(self, mask: np.ndarray) -> np.ndarray:
        """Stage 1: Сглаживание маски для удаления джиттера."""
        # Morphological closing (заполнение мелких дырок)
        kernel_close = np.ones(
            (self.config.smooth_close_kernel_size, self.config.smooth_close_kernel_size),
            np.uint8
        )
        smoothed = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            kernel_close,
            iterations=self.config.smooth_close_iterations,
        )
        
        # Morphological opening (удаление шума)
        kernel_open = np.ones(
            (self.config.smooth_open_kernel_size, self.config.smooth_open_kernel_size),
            np.uint8
        )
        smoothed = cv2.morphologyEx(
            smoothed,
            cv2.MORPH_OPEN,
            kernel_open,
            iterations=self.config.smooth_open_iterations,
        )
        
        # Gaussian blur + threshold для сглаживания краев
        if self.config.smooth_gaussian_size > 0:
            blurred = cv2.GaussianBlur(
                smoothed,
                (self.config.smooth_gaussian_size, self.config.smooth_gaussian_size),
                self.config.smooth_gaussian_sigma,
            )
            _, smoothed = cv2.threshold(
                blurred,
                self.config.smooth_threshold,
                255,
                cv2.THRESH_BINARY,
            )
        
        return smoothed
    
    def _stage2_adaptive_dilation(
        self, image: np.ndarray, mask: np.ndarray
    ) -> Tuple[np.ndarray, List[ComponentStats]]:
        """Stage 2: Адаптивная дилатация на основе размера букв."""
        # Находим связные компоненты
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        
        component_stats: List[ComponentStats] = []
        dilated_mask = np.zeros_like(mask)
        
        if num_labels < 2:  # только фон
            return dilated_mask, component_stats
        
        # Вычисляем средний размер букв
        letter_areas = [stats[i, cv2.CC_STAT_AREA] for i in range(1, num_labels)]
        if letter_areas:
            avg_area = np.mean(letter_areas)
            avg_size = np.sqrt(avg_area)  # примерный размер стороны
        else:
            avg_size = 20.0  # дефолт
        
        # Обрабатываем каждый компонент отдельно
        for label_id in range(1, num_labels):
            component_mask = (labels == label_id).astype(np.uint8) * 255
            area = stats[label_id, cv2.CC_STAT_AREA]
            
            # Вычисляем адаптивный размер ядра
            component_size = np.sqrt(area)
            kernel_size = int(
                self.config.dilation_base_kernel_size
                + component_size * self.config.dilation_scale_factor
            )
            kernel_size = max(
                self.config.dilation_min_kernel,
                min(self.config.dilation_max_kernel, kernel_size),
            )
            
            # Создаем ядро (эллиптическое или прямоугольное)
            if self.config.dilation_use_elliptical:
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
            else:
                kernel = np.ones((kernel_size, kernel_size), np.uint8)
            
            # Дилатация компонента
            dilated_component = cv2.dilate(component_mask, kernel, iterations=1)
            dilated_mask = cv2.bitwise_or(dilated_mask, dilated_component)
            
            # Собираем статистику компонента
            letter_region = image[component_mask > 0]
            if letter_region.size > 0:
                bgr_mean = tuple(np.mean(letter_region.reshape(-1, 3), axis=0))
                bgr_std = tuple(np.std(letter_region.reshape(-1, 3), axis=0))
                gray_region = cv2.cvtColor(letter_region.reshape(-1, 1, 3), cv2.COLOR_BGR2GRAY)
                brightness_mean = float(np.mean(gray_region))
                brightness_std = float(np.std(gray_region))
            else:
                bgr_mean = (0.0, 0.0, 0.0)
                bgr_std = (0.0, 0.0, 0.0)
                brightness_mean = 0.0
                brightness_std = 0.0
            
            component_stats.append(
                ComponentStats(
                    component_id=label_id,
                    area=area,
                    letter_bgr_mean=bgr_mean,
                    letter_bgr_std=bgr_std,
                    letter_brightness_mean=brightness_mean,
                    letter_brightness_std=brightness_std,
                )
            )
        
        return dilated_mask, component_stats
    
    def _stage3_4_detect_and_expand(
        self,
        image: np.ndarray,
        original_mask: np.ndarray,
        dilated_mask: np.ndarray,
        component_stats: List[ComponentStats],
    ) -> Tuple[np.ndarray, List[ComponentStats]]:
        """Stage 3 & 4: Детекция эффектов и интеллектуальное расширение."""
        final_mask = original_mask.copy()
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(original_mask, connectivity=8)
        
        if num_labels < 2:
            return final_mask, component_stats
        
        expanded_stats = []
        
        for idx, stat in enumerate(component_stats):
            label_id = stat.component_id
            component_mask = (labels == label_id).astype(np.uint8) * 255
            
            # Область эффекта: между оригинальной и дилатированной маской
            effect_region = cv2.bitwise_and(
                dilated_mask,
                cv2.bitwise_not(original_mask),
            )
            effect_region = cv2.bitwise_and(effect_region, component_mask)  # только для этого компонента
            
            # Детекция эффектов
            has_outline, outline_conf = self._detect_outline(
                image, component_mask, effect_region, stat
            )
            has_glow, glow_conf = self._detect_glow(
                image, component_mask, effect_region, stat
            )
            
            stat.has_outline = has_outline
            stat.has_glow = has_glow
            stat.outline_confidence = outline_conf
            stat.glow_confidence = glow_conf
            
            # Интеллектуальное расширение
            expanded_component, expansion_info = self._intelligent_expansion(
                image, component_mask, stat
            )
            
            stat.expansion_iterations = expansion_info['iterations']
            stat.final_area = expansion_info['final_area']
            stat.effect_region_area = expansion_info['effect_area']
            stat.effect_bgr_mean = expansion_info.get('effect_bgr_mean')
            stat.color_distance_to_letter = expansion_info.get('color_distance', 0.0)
            stat.gradient_magnitude = expansion_info.get('gradient_mag', 0.0)
            stat.stopped_by = expansion_info.get('stopped_by', 'max_iterations')
            
            # Обновляем финальную маску
            final_mask = cv2.bitwise_or(final_mask, expanded_component)
            expanded_stats.append(stat)
        
        return final_mask, expanded_stats
    
    def _detect_outline(
        self,
        image: np.ndarray,
        letter_mask: np.ndarray,
        effect_region: np.ndarray,
        stat: ComponentStats,
    ) -> Tuple[bool, float]:
        """Детекция обводки вокруг буквы."""
        if np.sum(effect_region) == 0:
            return False, 0.0
        
        effect_pixels = image[effect_region > 0]
        if effect_pixels.size == 0:
            return False, 0.0
        
        # Цветовые характеристики области эффекта
        effect_bgr_mean = np.mean(effect_pixels.reshape(-1, 3), axis=0)
        effect_bgr_std = np.std(effect_pixels.reshape(-1, 3), axis=0)
        
        # Расстояние по цвету от буквы до эффекта
        letter_bgr = np.array(stat.letter_bgr_mean)
        color_distance = np.linalg.norm(effect_bgr_mean - letter_bgr)
        
        # Однородность цвета (низкое std = обводка)
        color_uniformity = np.mean(effect_bgr_std)
        
        # Проверка критериев обводки
        has_outline = (
            color_distance > self.config.outline_color_diff_threshold
            and color_uniformity < self.config.outline_std_threshold
        )
        
        confidence = min(1.0, color_distance / 100.0) if has_outline else 0.0
        
        return has_outline, confidence
    
    def _detect_glow(
        self,
        image: np.ndarray,
        letter_mask: np.ndarray,
        effect_region: np.ndarray,
        stat: ComponentStats,
    ) -> Tuple[bool, float]:
        """Детекция свечения вокруг буквы."""
        if np.sum(effect_region) == 0:
            return False, 0.0
        
        # Вычисляем градиент интенсивности
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Distance transform от буквы
        dist_transform = cv2.distanceTransform(
            cv2.bitwise_not(letter_mask),
            cv2.DIST_L2,
            5,
        )
        
        # Градиент интенсивности в области эффекта
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        
        effect_gradient = gradient_magnitude[effect_region > 0]
        if effect_gradient.size == 0:
            return False, 0.0
        
        avg_gradient = np.mean(effect_gradient)
        
        # Проверка критериев свечения
        has_glow = avg_gradient > self.config.glow_gradient_threshold
        
        confidence = min(1.0, avg_gradient / 20.0) if has_glow else 0.0
        
        return has_glow, confidence
    
    def _intelligent_expansion(
        self,
        image: np.ndarray,
        component_mask: np.ndarray,
        stat: ComponentStats,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Интеллектуальное расширение маски до границ эффектов.
        
        Включает жесткие ограничители роста для предотвращения раздувания до размера бабла.
        """
        current_mask = component_mask.copy()
        kernel_size = self.config.dilation_base_kernel_size
        
        # === ОГРАНИЧИТЕЛИ РОСТА ===
        initial_area = int(np.sum(component_mask > 0))
        max_area = int(initial_area * self.config.expansion_max_area_multiplier)
        
        # Вычисляем bounding box и диагональ для ограничения по радиусу
        coords = np.where(component_mask > 0)
        if len(coords[0]) > 0:
            y_min, y_max = coords[0].min(), coords[0].max()
            x_min, x_max = coords[1].min(), coords[1].max()
            bbox_width = x_max - x_min
            bbox_height = y_max - y_min
            bbox_diagonal = np.sqrt(bbox_width**2 + bbox_height**2)
            max_diagonal = bbox_diagonal * (1.0 + self.config.expansion_max_radius_increase)
        else:
            max_diagonal = float('inf')
        
        expansion_info = {
            'iterations': 0,
            'final_area': initial_area,
            'effect_area': 0,
            'effect_bgr_mean': None,
            'color_distance': 0.0,
            'gradient_mag': 0.0,
            'stopped_by': 'max_iterations',
        }
        
        letter_bgr = np.array(stat.letter_bgr_mean)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        prev_ring_pixels = None
        
        for iteration in range(self.config.expansion_max_iterations):
            # === ПРОВЕРКА ОГРАНИЧИТЕЛЕЙ ПЕРЕД РАСШИРЕНИЕМ ===
            current_area = int(np.sum(current_mask > 0))
            if current_area >= max_area:
                expansion_info['stopped_by'] = 'max_area'
                break
            
            # Проверка по радиусу (диагонали bbox)
            coords_current = np.where(current_mask > 0)
            if len(coords_current[0]) > 0:
                y_min_c, y_max_c = coords_current[0].min(), coords_current[0].max()
                x_min_c, x_max_c = coords_current[1].min(), coords_current[1].max()
                current_diagonal = np.sqrt((x_max_c - x_min_c)**2 + (y_max_c - y_min_c)**2)
                if current_diagonal >= max_diagonal:
                    expansion_info['stopped_by'] = 'max_radius'
                    break
            
            # Создаем ядро для расширения
            if self.config.dilation_use_elliptical:
                kernel = cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE,
                    (kernel_size, kernel_size),
                )
            else:
                kernel = np.ones((kernel_size, kernel_size), np.uint8)
            
            # Расширяем маску
            expanded = cv2.dilate(current_mask, kernel, iterations=1)
            new_region = cv2.bitwise_and(
                expanded,
                cv2.bitwise_not(current_mask),
            )
            
            if np.sum(new_region) == 0:
                expansion_info['stopped_by'] = 'no_new_region'
                break
            
            # Анализируем новую область (кольцо)
            new_pixels = image[new_region > 0]
            if new_pixels.size == 0:
                break
            
            new_pixels_reshaped = new_pixels.reshape(-1, 3)
            new_bgr_mean = np.mean(new_pixels_reshaped, axis=0)
            new_bgr_std = np.std(new_pixels_reshaped, axis=0)
            new_std_mean = np.mean(new_bgr_std)
            
            # Расстояние по цвету от буквы до нового кольца
            color_distance = np.linalg.norm(new_bgr_mean - letter_bgr)
            
            # Градиент в новой области
            grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            gradient_mag = np.sqrt(grad_x**2 + grad_y**2)
            avg_gradient = np.mean(gradient_mag[new_region > 0])
            
            # === УЛУЧШЕННЫЕ СТОП-УСЛОВИЯ ===
            should_stop = False
            
            # 1. Сравнение с предыдущим кольцом (если есть)
            if prev_ring_pixels is not None and prev_ring_pixels.size > 0:
                prev_bgr_mean = np.mean(prev_ring_pixels.reshape(-1, 3), axis=0)
                color_shift = np.linalg.norm(new_bgr_mean - prev_bgr_mean)
                
                # Если цвет почти не меняется и дисперсия низкая -> однородный фон бабла
                if color_shift < self.config.expansion_stop_color_shift and new_std_mean < self.config.expansion_stop_std_threshold:
                    should_stop = True
                    expansion_info['stopped_by'] = 'uniform_background'
            
            # 2. Классические условия для обводки и свечения
            if not should_stop:
                if stat.has_outline:
                    # Для обводки: останавливаемся при резком изменении цвета
                    if color_distance > self.config.expansion_stop_color_change:
                        should_stop = True
                        expansion_info['stopped_by'] = 'outline_color_change'
                
                if stat.has_glow:
                    # Для свечения: останавливаемся при слабом градиенте
                    if avg_gradient < self.config.expansion_stop_gradient_weak:
                        should_stop = True
                        expansion_info['stopped_by'] = 'glow_gradient_weak'
            
            # 3. Проверка площади после расширения
            expanded_area = int(np.sum(expanded > 0))
            if expanded_area >= max_area:
                should_stop = True
                expansion_info['stopped_by'] = 'max_area_after_expansion'
            
            if should_stop:
                break
            
            # Обновляем маску и сохраняем текущее кольцо для следующей итерации
            current_mask = expanded
            prev_ring_pixels = new_pixels
            expansion_info['iterations'] = iteration + 1
            expansion_info['final_area'] = expanded_area
            expansion_info['effect_bgr_mean'] = tuple(new_bgr_mean)
            expansion_info['color_distance'] = float(color_distance)
            expansion_info['gradient_mag'] = float(avg_gradient)
            
            kernel_size += self.config.expansion_kernel_step
        
        # Вычисляем финальную область эффекта
        effect_region = cv2.bitwise_and(
            current_mask,
            cv2.bitwise_not(component_mask),
        )
        expansion_info['effect_area'] = int(np.sum(effect_region > 0))
        
        return current_mask, expansion_info


class DebugVisualizer:
    """
    Система визуализации и отладки для пайплайна уточнения сегментации.
    
    Создает:
    - Много-панельные matplotlib фигуры с промежуточными результатами
    - Сохранение всех масок как отдельных изображений
    - HTML отчеты с метриками
    - Числовые логи для каждого компонента
    """
    
    def __init__(self, enabled: bool = True, output_dir: str = "debug_output"):
        """
        Args:
            enabled: Включить/выключить визуализацию
            output_dir: Директория для сохранения отладочных файлов
        """
        self.enabled = enabled and MATPLOTLIB_AVAILABLE
        self.output_dir = Path(output_dir)
        if self.enabled:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            self.output_dir.joinpath("masks").mkdir(exist_ok=True)
            self.output_dir.joinpath("figures").mkdir(exist_ok=True)
            self.output_dir.joinpath("reports").mkdir(exist_ok=True)
    
    def visualize_pipeline(
        self,
        image: np.ndarray,
        raw_mask: np.ndarray,
        smoothed_mask: np.ndarray,
        dilated_mask: np.ndarray,
        final_mask: np.ndarray,
        component_stats: List[ComponentStats],
        save_prefix: Optional[str] = None,
        core_mask: Optional[np.ndarray] = None,
    ) -> None:
        """Создает полную визуализацию пайплайна."""
        if not self.enabled:
            return
        
        prefix = save_prefix or "debug"
        
        # Сохраняем отдельные маски
        self._save_masks(
            prefix=prefix,
            raw_mask=raw_mask,
            core_mask=core_mask,
            smoothed_mask=smoothed_mask,
            dilated_mask=dilated_mask,
            final_mask=final_mask,
        )
        
        # Создаем много-панельную фигуру
        self._create_multi_panel_figure(
            image=image,
            raw_mask=raw_mask,
            smoothed_mask=smoothed_mask,
            dilated_mask=dilated_mask,
            final_mask=final_mask,
            component_stats=component_stats,
            prefix=prefix,
        )
        
        # Генерируем HTML отчет
        self._generate_html_report(
            image=image,
            raw_mask=raw_mask,
            smoothed_mask=smoothed_mask,
            dilated_mask=dilated_mask,
            final_mask=final_mask,
            component_stats=component_stats,
            prefix=prefix,
        )
        
        # Выводим числовые метрики
        self._log_numerical_metrics(component_stats, prefix)
    
    def _save_masks(
        self,
        prefix: str,
        raw_mask: np.ndarray,
        smoothed_mask: np.ndarray,
        dilated_mask: np.ndarray,
        final_mask: np.ndarray,
        core_mask: Optional[np.ndarray] = None,
    ) -> None:
        """Сохраняет все промежуточные маски."""
        masks_dir = self.output_dir / "masks"
        cv2.imwrite(str(masks_dir / f"{prefix}_01_raw.png"), raw_mask)
        if core_mask is not None:
            cv2.imwrite(str(masks_dir / f"{prefix}_01b_core.png"), core_mask)
        cv2.imwrite(str(masks_dir / f"{prefix}_02_smoothed.png"), smoothed_mask)
        cv2.imwrite(str(masks_dir / f"{prefix}_03_dilated.png"), dilated_mask)
        cv2.imwrite(str(masks_dir / f"{prefix}_04_final.png"), final_mask)
    
    def _create_multi_panel_figure(
        self,
        image: np.ndarray,
        raw_mask: np.ndarray,
        smoothed_mask: np.ndarray,
        dilated_mask: np.ndarray,
        final_mask: np.ndarray,
        component_stats: List[ComponentStats],
        prefix: str,
    ) -> None:
        """Создает много-панельную matplotlib фигуру."""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle(f"Segmentation Refinement Pipeline: {prefix}", fontsize=16)
        
        # Панель 1: Original image
        axes[0, 0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        axes[0, 0].set_title("Original Image")
        axes[0, 0].axis('off')
        
        # Панель 2: Raw model output
        overlay_raw = image.copy()
        overlay_raw[raw_mask > 0] = (0, 255, 0)
        axes[0, 1].imshow(cv2.cvtColor(overlay_raw, cv2.COLOR_BGR2RGB))
        axes[0, 1].set_title("Raw Model Output (Green)")
        axes[0, 1].axis('off')
        
        # Панель 3: Smoothed mask
        overlay_smooth = image.copy()
        overlay_smooth[smoothed_mask > 0] = (255, 255, 0)
        axes[0, 2].imshow(cv2.cvtColor(overlay_smooth, cv2.COLOR_BGR2RGB))
        axes[0, 2].set_title("Stage 1: Smoothed (Yellow)")
        axes[0, 2].axis('off')
        
        # Панель 4: Dilated mask
        overlay_dilated = image.copy()
        overlay_dilated[dilated_mask > 0] = (255, 165, 0)
        axes[1, 0].imshow(cv2.cvtColor(overlay_dilated, cv2.COLOR_BGR2RGB))
        axes[1, 0].set_title("Stage 2: Dilated (Orange)")
        axes[1, 0].axis('off')
        
        # Панель 5: Effect region (colored by type)
        effect_region = cv2.bitwise_and(dilated_mask, cv2.bitwise_not(smoothed_mask))
        overlay_effect = image.copy()
        for stat in component_stats:
            if stat.has_outline:
                # Outline = blue
                pass  # TODO: выделить конкретный компонент
            if stat.has_glow:
                # Glow = magenta
                pass  # TODO: выделить конкретный компонент
        overlay_effect[effect_region > 0] = (255, 0, 255)  # Magenta for now
        axes[1, 1].imshow(cv2.cvtColor(overlay_effect, cv2.COLOR_BGR2RGB))
        axes[1, 1].set_title("Effect Region (Magenta)")
        axes[1, 1].axis('off')
        
        # Панель 6: Final result
        overlay_final = image.copy()
        overlay_final[final_mask > 0] = (0, 0, 255)
        axes[1, 2].imshow(cv2.cvtColor(overlay_final, cv2.COLOR_BGR2RGB))
        axes[1, 2].set_title("Final Result (Red)")
        axes[1, 2].axis('off')
        
        plt.tight_layout()
        figures_dir = self.output_dir / "figures"
        plt.savefig(figures_dir / f"{prefix}_pipeline.png", dpi=150, bbox_inches='tight')
        plt.close()
    
    def _generate_html_report(
        self,
        image: np.ndarray,
        raw_mask: np.ndarray,
        smoothed_mask: np.ndarray,
        dilated_mask: np.ndarray,
        final_mask: np.ndarray,
        component_stats: List[ComponentStats],
        prefix: str,
    ) -> None:
        """Генерирует HTML отчет с метриками."""
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Segmentation Refinement Report: {prefix}</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
                th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                th {{ background-color: #4CAF50; color: white; }}
                tr:nth-child(even) {{ background-color: #f2f2f2; }}
                .metric {{ margin: 10px 0; }}
                .warning {{ color: orange; font-weight: bold; }}
                .error {{ color: red; font-weight: bold; }}
            </style>
        </head>
        <body>
            <h1>Segmentation Refinement Report: {prefix}</h1>
            
            <h2>Summary</h2>
            <div class="metric">Total Components: {len(component_stats)}</div>
            <div class="metric">Components with Outline: {sum(1 for s in component_stats if s.has_outline)}</div>
            <div class="metric">Components with Glow: {sum(1 for s in component_stats if s.has_glow)}</div>
            
            <h2>Component Statistics</h2>
            <table>
                <tr>
                    <th>ID</th>
                    <th>Initial Area</th>
                    <th>Final Area</th>
                    <th>Area Ratio</th>
                    <th>Stopped By</th>
                    <th>Has Outline</th>
                    <th>Has Glow</th>
                    <th>Expansion Iter</th>
                    <th>Color Distance</th>
                    <th>Gradient Mag</th>
                </tr>
        """
        
        for stat in component_stats:
            area_ratio = stat.final_area / stat.area if stat.area > 0 else 0.0
            ratio_class = "error" if area_ratio > 3.0 else ("warning" if area_ratio > 2.0 else "")
            html_content += f"""
                <tr class="{ratio_class}">
                    <td>{stat.component_id}</td>
                    <td>{stat.area}</td>
                    <td>{stat.final_area}</td>
                    <td>{area_ratio:.2f}x</td>
                    <td>{stat.stopped_by}</td>
                    <td>{'Yes' if stat.has_outline else 'No'}</td>
                    <td>{'Yes' if stat.has_glow else 'No'}</td>
                    <td>{stat.expansion_iterations}</td>
                    <td>{stat.color_distance_to_letter:.2f}</td>
                    <td>{stat.gradient_magnitude:.2f}</td>
                </tr>
            """
        
        html_content += """
            </table>
            
            <h2>Images</h2>
            <p><img src="../masks/""" + f"{prefix}_01_raw.png" + """ alt="Raw Mask" style="max-width: 800px;"></p>
            <p><img src="../masks/""" + f"{prefix}_02_smoothed.png" + """ alt="Smoothed Mask" style="max-width: 800px;"></p>
            <p><img src="../masks/""" + f"{prefix}_03_dilated.png" + """ alt="Dilated Mask" style="max-width: 800px;"></p>
            <p><img src="../masks/""" + f"{prefix}_04_final.png" + """ alt="Final Mask" style="max-width: 800px;"></p>
            <p><img src="../figures/""" + f"{prefix}_pipeline.png" + """ alt="Pipeline Visualization" style="max-width: 1200px;"></p>
        </body>
        </html>
        """
        
        reports_dir = self.output_dir / "reports"
        with open(reports_dir / f"{prefix}_report.html", 'w', encoding='utf-8') as f:
            f.write(html_content)
    
    def _log_numerical_metrics(self, component_stats: List[ComponentStats], prefix: str) -> None:
        """Выводит числовые метрики в консоль и файл."""
        log_lines = [f"\n=== Numerical Metrics for {prefix} ===\n"]
        
        for stat in component_stats:
            area_ratio = stat.final_area / stat.area if stat.area > 0 else 0.0
            log_lines.append(f"Component {stat.component_id}:")
            log_lines.append(f"  Initial Area: {stat.area} px")
            log_lines.append(f"  Final Area: {stat.final_area} px")
            log_lines.append(f"  Area Ratio (Final/Initial): {area_ratio:.2f}x")
            log_lines.append(f"  Stopped By: {stat.stopped_by}")
            log_lines.append(f"  Letter BGR Mean: {stat.letter_bgr_mean}")
            log_lines.append(f"  Letter BGR Std: {stat.letter_bgr_std}")
            log_lines.append(f"  Brightness Mean: {stat.letter_brightness_mean:.2f}")
            log_lines.append(f"  Brightness Std: {stat.letter_brightness_std:.2f}")
            log_lines.append(f"  Has Outline: {stat.has_outline} (conf: {stat.outline_confidence:.2f})")
            log_lines.append(f"  Has Glow: {stat.has_glow} (conf: {stat.glow_confidence:.2f})")
            log_lines.append(f"  Expansion Iterations: {stat.expansion_iterations}")
            log_lines.append(f"  Effect Region Area: {stat.effect_region_area} px")
            if stat.effect_bgr_mean:
                log_lines.append(f"  Effect BGR Mean: {stat.effect_bgr_mean}")
            log_lines.append(f"  Color Distance: {stat.color_distance_to_letter:.2f}")
            log_lines.append(f"  Gradient Magnitude: {stat.gradient_magnitude:.2f}")
            log_lines.append("")
        
        log_text = "\n".join(log_lines)
        print(log_text)
        
        # Сохраняем в файл
        log_file = self.output_dir / "reports" / f"{prefix}_metrics.txt"
        with open(log_file, 'w', encoding='utf-8') as f:
            f.write(log_text)


def _iou_boxes(box1: Dict, box2: Dict) -> float:
    """IoU двух боксов (x, y, w, h)."""
    x1 = max(box1["x"], box2["x"])
    y1 = max(box1["y"], box2["y"])
    x2 = min(box1["x"] + box1["w"], box2["x"] + box2["w"])
    y2 = min(box1["y"] + box1["h"], box2["y"] + box2["h"])
    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    inter_area = inter_w * inter_h
    union_area = (box1["w"] * box1["h"]) + (box2["w"] * box2["h"]) - inter_area
    return inter_area / union_area if union_area > 0 else 0.0


def _inter_over_smaller(box1: Dict, box2: Dict) -> float:
    """Доля пересечения относительно площади меньшего бокса (0–1). При вложенности ≈ 1."""
    x1 = max(box1["x"], box2["x"])
    y1 = max(box1["y"], box2["y"])
    x2 = min(box1["x"] + box1["w"], box2["x"] + box2["w"])
    y2 = min(box1["y"] + box1["h"], box2["y"] + box2["h"])
    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    inter_area = inter_w * inter_h
    a1 = box1["w"] * box1["h"]
    a2 = box2["w"] * box2["h"]
    smaller = min(a1, a2)
    return inter_area / smaller if smaller > 0 else 0.0


def _gap_between_boxes(box1: Dict, box2: Dict) -> float:
    """Минимальный зазор между двумя боксами (0 если пересекаются)."""
    # Пересекаются по x?
    x_overlap = min(box1["x"] + box1["w"], box2["x"] + box2["w"]) - max(box1["x"], box2["x"])
    y_overlap = min(box1["y"] + box1["h"], box2["y"] + box2["h"]) - max(box1["y"], box2["y"])
    if x_overlap > 0 and y_overlap > 0:
        return 0.0
    if x_overlap > 0:
        return max(0, -y_overlap)
    if y_overlap > 0:
        return max(0, -x_overlap)
    # Нет перекрытия: считаем расстояние между ближайшими углам
    dx = max(0, max(box1["x"], box2["x"]) - min(box1["x"] + box1["w"], box2["x"] + box2["w"]))
    dy = max(0, max(box1["y"], box2["y"]) - min(box1["y"] + box1["h"], box2["y"] + box2["h"]))
    return np.sqrt(dx * dx + dy * dy)


def _union_box(box1: Dict, box2: Dict) -> Dict:
    """Объединить два бокса в один (минимальный охватывающий прямоугольник). Сохраняем ключи из box1."""
    min_x = min(box1["x"], box2["x"])
    min_y = min(box1["y"], box2["y"])
    max_x = max(box1["x"] + box1["w"], box2["x"] + box2["w"])
    max_y = max(box1["y"] + box1["h"], box2["y"] + box2["h"])
    out = dict(box1)
    out["x"] = min_x
    out["y"] = min_y
    out["w"] = max_x - min_x
    out["h"] = max_y - min_y
    out["confidence"] = max(box1.get("confidence", 0.0), box2.get("confidence", 0.0))
    return out


def filter_isolated_detections(
    detections: List[Dict],
    isolation_multiplier: float = 3.0,
) -> List[Dict]:
    """
    Фильтрует одиночные ложные детекции (шум) на основе расстояния до ближайшего соседа.
    
    Логика:
    - Для каждого бокса находим расстояние до ближайшего соседа (центр-центр).
    - Если расстояние > isolation_multiplier * высота_бокса, считаем бокс изолированным шумом.
    - Удаляем изолированные боксы.
    
    Args:
        detections: Список детекций с ключами x, y, w, h.
        isolation_multiplier: Множитель высоты для порога изоляции (например, 3.0).
    
    Returns:
        Список детекций без одиночных шумовых боксов.
    """
    if len(detections) <= 1:
        return detections
    
    # Вычисляем центры всех боксов
    centers = []
    for det in detections:
        cx = det["x"] + det["w"] / 2.0
        cy = det["y"] + det["h"] / 2.0
        centers.append((cx, cy))
    
    # Для каждого бокса находим расстояние до ближайшего соседа
    keep = []
    for i, det in enumerate(detections):
        min_dist = float('inf')
        for j, other in enumerate(detections):
            if i == j:
                continue
            dx = centers[i][0] - centers[j][0]
            dy = centers[i][1] - centers[j][1]
            dist = np.sqrt(dx * dx + dy * dy)
            if dist < min_dist:
                min_dist = dist
        
        # Динамический порог: isolation_multiplier * высота бокса
        threshold = isolation_multiplier * det["h"]
        
        if min_dist <= threshold:
            keep.append(det)
        # else: изолированный шум, не добавляем
    
    if len(keep) < len(detections):
        print(f"[Filter] Removed {len(detections) - len(keep)} isolated detections (threshold={isolation_multiplier}x height)")
    
    return keep


def merge_overlapping_detections(
    detections: List[Dict],
    iou_threshold: float = 0.1,
    containment_ratio: float = 0.35,
    small_adjacent_ratio: float = 0.2,
    small_adjacent_gap_px: float = 4.0,
) -> List[Dict]:
    """
    Объединить перекрывающиеся детекции в одну (union bbox).
    Устраняет случаи, когда одна детекция накладывается на другую (например,
    компоненты корейских букв: основной символ + отдельные джамо), но остаются
    отдельными боксами вместо одного.

    Объединение выполняется если:
    - IoU > iou_threshold, или
    - пересечение/площадь_меньшего >= containment_ratio (малый бокс внутри большого), или
    - малый бокс (площадь < small_adjacent_ratio от большего) и зазор <= small_adjacent_gap_px.

    Args:
        detections: Список детекций с ключами x, y, w, h, confidence.
        iou_threshold: Порог IoU для объединения.
        containment_ratio: Порог «вложенности»: доля меньшего бокса в пересечении.
        small_adjacent_ratio: Поглощать малый бокс, если его площадь < этой доли от большего.
        small_adjacent_gap_px: Максимальный зазор (px) для поглощения малого прилегающего бокса.

    Returns:
        Список детекций после объединения перекрывающихся.
    """
    if not detections:
        return []

    current = list(detections)
    while True:
        merged_any = False
        for i in range(len(current)):
            for j in range(i + 1, len(current)):
                b1, b2 = current[i], current[j]
                a1 = b1["w"] * b1["h"]
                a2 = b2["w"] * b2["h"]
                iou = _iou_boxes(b1, b2)
                inter_small = _inter_over_smaller(b1, b2)
                gap = _gap_between_boxes(b1, b2)
                smaller_ratio = min(a1, a2) / max(a1, a2) if max(a1, a2) > 0 else 0.0

                should_merge = (
                    iou > iou_threshold
                    or inter_small >= containment_ratio
                    or (smaller_ratio <= small_adjacent_ratio and gap <= small_adjacent_gap_px)
                )
                if should_merge:
                    new_box = _union_box(b1, b2)
                    current = [current[k] for k in range(len(current)) if k != i and k != j] + [new_box]
                    merged_any = True
                    break
            if merged_any:
                break
        if not merged_any:
            break

    if len(current) < len(detections):
        print(f"[Merger] Merged overlapping detections: {len(detections)} -> {len(current)} (iou>={iou_threshold}, containment>={containment_ratio}, small_adjacent gap<={small_adjacent_gap_px}px)")
    return current


class CharacterMerger:
    """
    Объединяет детектированные буквы в слова (скопировано из tune_segment_model_native.py).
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
        Объединить буквы в слова.

        Args:
            detections: Список детекций букв с координатами

        Returns:
            Список объединенных слов (боксов)
        """
        if not detections:
            return []

        # Вычисляем среднюю ширину символа для определения пробелов
        avg_char_width = np.mean([d["w"] for d in detections])
        space_threshold = avg_char_width * self.space_threshold_multiplier

        print(f"[Merger] Avg char width: {avg_char_width:.1f}px, space threshold: {space_threshold:.1f}px")

        # Сортируем детекции по строкам (Y), затем по позиции в строке (X)
        sorted_dets = sorted(detections, key=lambda d: (d["y"], d["x"]))

        # Группируем по строкам (близкие по Y)
        lines: List[List[Dict]] = []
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
        merged_words: List[Dict] = []

        for line_idx, line in enumerate(lines):
            # Сортируем буквы в строке слева направо
            line = sorted(line, key=lambda d: d["x"])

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
                    distance = char["x"] - (word_char["x"] + word_char["w"])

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
        y1_min = box1["y"]
        y1_max = box1["y"] + box1["h"]
        y2_min = box2["y"]
        y2_max = box2["y"] + box2["h"]

        overlap_start = max(y1_min, y2_min)
        overlap_end = min(y1_max, y2_max)
        overlap_height = max(0, overlap_end - overlap_start)

        min_height = min(box1["h"], box2["h"])

        return overlap_height / min_height if min_height > 0 else 0.0

    def _calc_horizontal_overlap(self, box1: Dict, box2: Dict) -> float:
        """Вычислить горизонтальное перекрытие двух боксов (0-1)"""
        x1_min = box1["x"]
        x1_max = box1["x"] + box1["w"]
        x2_min = box2["x"]
        x2_max = box2["x"] + box2["w"]

        overlap_start = max(x1_min, x2_min)
        overlap_end = min(x1_max, x2_max)
        overlap_width = max(0, overlap_end - overlap_start)

        min_width = min(box1["w"], box2["w"])

        return overlap_width / min_width if min_width > 0 else 0.0

    def _merge_chars_to_bbox(self, chars: List[Dict], line_idx: int) -> Dict:
        """Объединить список букв в один bbox с поддержкой наклона"""
        if not chars:
            return None

        # Находим границы объединенного бокса
        min_x = min(c["x"] for c in chars)
        min_y = min(c["y"] for c in chars)
        max_x = max(c["x"] + c["w"] for c in chars)
        max_y = max(c["y"] + c["h"] for c in chars)

        # Усредняем confidence
        avg_conf = float(np.mean([c["confidence"] for c in chars]))

        # Вычисляем rotated bbox для всего слова на основе углов обычных bbox букв
        rotated_box = None
        angle = 0.0

        # Собираем все углы обычных bbox букв
        all_points = []
        for char in chars:
            # 4 угла обычного bbox
            x, y, w, h = char["x"], char["y"], char["w"], char["h"]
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
            except Exception:
                # Если не удалось - используем обычный bbox
                rotated_box = None

        return {
            "x": min_x,
            "y": min_y,
            "w": max_x - min_x,
            "h": max_y - min_y,
            "confidence": avg_conf,
            "num_chars": len(chars),
            "line_idx": line_idx,
            "rotated_box": rotated_box,
            "angle": angle,
            "chars": chars,
        }


def run_hybrid_pipeline(
    scans_dir: str,
    bubble_model_path: str,
    segment_model_path: str,
    output_dir: str,
    bubble_conf: float = 0.10,
    segment_conf: float = 0.05,
    space_threshold: float = 0.3,
    merge_overlap_iou: float = 0.2,
    isolation_multiplier: float = 3.0,
) -> None:
    """
    Полный пайплайн:
    - сканы из директории,
    - SAHI-нарезка + YOLO-модель баблов,
    - YOLO-сегментация букв внутри баблов,
    - объединение букв в слова,
    - доводка границ слов гибридной системой (Adaptive+Otsu).
    """
    if YOLO is None:
        print("[Hybrid] YOLO not available, aborting.")
        return
    if not SAHI_AVAILABLE:
        print("[Hybrid] SAHI not available, aborting.")
        return

    os.makedirs(output_dir, exist_ok=True)

    print(f"[Hybrid] Loading bubble model: {bubble_model_path}")
    bubble_sahi_model = AutoDetectionModel.from_pretrained(
        model_type="yolov8",
        model_path=bubble_model_path,
        confidence_threshold=bubble_conf,
        device="cuda:0",
    )

    print(f"[Hybrid] Loading segment model: {segment_model_path}")
    segment_model = YOLO(segment_model_path)

    merger = CharacterMerger(space_threshold_multiplier=space_threshold)

    image_paths = []
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        image_paths.extend(glob(os.path.join(scans_dir, ext)))
    image_paths.sort()

    print(f"[Hybrid] Found {len(image_paths)} images in {scans_dir}")

    for img_path in image_paths:
        print(f"\n[Hybrid] Processing: {img_path}")
        img = cv2.imread(img_path)
        if img is None:
            print("[Hybrid] Failed to load image, skipping.")
            continue
        img_h, img_w = img.shape[:2]

        # === Stage 1: Bubble detection via SAHI+YOLO ===
        slice_size = 1280
        needs_downscale = img_w > slice_size
        if needs_downscale:
            scale_factor = img_w / float(slice_size)
            new_w = slice_size
            new_h = int(img_h / scale_factor)
            resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
            tmp_path = img_path + ".bubble_tmp.jpg"
            cv2.imwrite(tmp_path, resized, [cv2.IMWRITE_JPEG_QUALITY, 95])
            bubble_img_path = tmp_path
        else:
            bubble_img_path = img_path
            scale_factor = 1.0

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
            postprocess_class_agnostic=True,
        )

        bubbles: List[Tuple[int, int, int, int]] = []
        for obj in bubble_result.object_prediction_list:
            bbox = obj.bbox
            x_scaled = int(bbox.minx)
            y_scaled = int(bbox.miny)
            w_scaled = int(bbox.maxx - bbox.minx)
            h_scaled = int(bbox.maxy - bbox.miny)
            if needs_downscale:
                x = int(x_scaled * scale_factor)
                y = int(y_scaled * scale_factor)
                w = int(w_scaled * scale_factor)
                h = int(h_scaled * scale_factor)
            else:
                x, y, w, h = x_scaled, y_scaled, w_scaled, h_scaled
            bubbles.append((x, y, w, h))

        print(f"[Hybrid] Bubbles detected: {len(bubbles)}")

        # === Stage 2: Segmentation inside bubbles (с пиксельными масками YOLO-seg) ===
        chars: List[Dict] = []
        all_class_detections = {}  # {class_id: [detections]} - все классы для анализа стилей
        for (bx, by, bw, bh) in bubbles:
            x1 = max(0, bx)
            y1 = max(0, by)
            x2 = min(img_w, bx + bw)
            y2 = min(img_h, by + bh)
            bubble_crop = img[y1:y2, x1:x2]
            if bubble_crop.size == 0:
                continue

            # retina_masks=True — маски в разрешении входа, форма буквы, а не квадрат
            seg_results = segment_model(
                bubble_crop,
                conf=segment_conf,
                verbose=False,
                retina_masks=True,
            )
            if not seg_results:
                continue
            res = seg_results[0]
            if res.boxes is None or len(res.boxes) == 0:
                continue

            has_masks = res.masks is not None and res.masks.data is not None
            masks_data = res.masks.data if has_masks else None
            bch, bcw = bubble_crop.shape[:2]

            # Собираем все классы детекции (не только класс 0)
            for idx, box in enumerate(res.boxes):
                cls_id = int(box.cls[0].item()) if box.cls is not None else 0
                conf = float(box.conf[0].item()) if box.conf is not None else 1.0
                x1b, y1b, x2b, y2b = box.xyxy[0].tolist()
                x1b_i = int(x1b) + x1
                y1b_i = int(y1b) + y1
                x2b_i = int(x2b) + x1
                y2b_i = int(y2b) + y1
                w_i = max(1, x2b_i - x1b_i)
                h_i = max(1, y2b_i - y1b_i)

                # Пиксельная маска (в координатах бабла)
                mask_crop = None
                if has_masks and idx < len(masks_data):
                    try:
                        mask_t = masks_data[idx].cpu().numpy()
                        if mask_t.shape != (bch, bcw):
                            mask_crop = (cv2.resize(mask_t, (bcw, bch), interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.uint8) * 255
                        else:
                            mask_crop = (mask_t > 0.5).astype(np.uint8) * 255
                    except Exception:
                        mask_crop = None

                # Сохраняем только класс 0 (текст) для объединения в слова
                if cls_id == 0:
                    chars.append(
                        {
                            "x": x1b_i,
                            "y": y1b_i,
                            "w": w_i,
                            "h": h_i,
                            "confidence": conf,
                            "mask_crop": mask_crop,
                            "bubble_x1": x1,
                            "bubble_y1": y1,
                            "bubble_w": bcw,
                            "bubble_h": bch,
                            "class_id": cls_id,
                        }
                    )
                
                # Сохраняем все классы для анализа стилей
                if cls_id not in all_class_detections:
                    all_class_detections[cls_id] = []
                all_class_detections[cls_id].append({
                    "x": x1b_i,
                    "y": y1b_i,
                    "w": w_i,
                    "h": h_i,
                    "confidence": conf,
                    "mask_crop": mask_crop,
                    "bubble_x1": x1,
                    "bubble_y1": y1,
                    "bubble_w": bcw,
                    "bubble_h": bch,
                })

        print(f"[Hybrid] Characters detected: {len(chars)}")
        print(f"[Hybrid] All classes detected: {sorted(all_class_detections.keys())}")
        for cls_id, detections in all_class_detections.items():
            print(f"[Hybrid] Class {cls_id}: {len(detections)} detections")

        # === Stage 2.5: Merge overlapping detections (одна детекция накладывается на другую) ===
        chars = merge_overlapping_detections(chars, iou_threshold=merge_overlap_iou)
        print(f"[Hybrid] After merging overlapping: {len(chars)} character detections")
        
        # === Stage 2.6: Filter isolated noise detections (одиночные ложные детекции) ===
        chars = filter_isolated_detections(chars, isolation_multiplier=isolation_multiplier)
        print(f"[Hybrid] After filtering isolated: {len(chars)} character detections")

        # === Stage 3: Merge characters into words ===
        words = merger.merge_characters(chars)
        print(f"[Hybrid] Words merged: {len(words)}")

        # === First comparison window: bubbles / raw segmentation / merged words ===
        left_bubbles = img.copy()
        for (bx, by, bw, bh) in bubbles:
            cv2.rectangle(left_bubbles, (bx, by), (bx + bw, by + bh), (0, 255, 255), 2)

        mid_chars = img.copy()
        for ch in chars:
            cv2.rectangle(
                mid_chars,
                (ch["x"], ch["y"]),
                (ch["x"] + ch["w"], ch["y"] + ch["h"]),
                (0, 255, 0),
                1,
            )

        right_words = img.copy()
        for w in words:
            cv2.rectangle(
                right_words,
                (w["x"], w["y"]),
                (w["x"] + w["w"], w["y"] + w["h"]),
                (0, 0, 255),
                2,
            )

        first_window = np.hstack([left_bubbles, mid_chars, right_words])
        cv2.imshow("Stage1: Bubbles | Char detections (cls 0) | Merged words", first_window)
        print("[Hybrid] Stage1 window shown. Press any key to continue to global refinement...")
        cv2.waitKey(0)

        # === Собираем глобальные маски для каждого класса ===
        class_masks_global = {}  # {class_id: global_mask}
        for cls_id, detections in all_class_detections.items():
            mask_global = np.zeros((img_h, img_w), dtype=np.uint8)
            for det in detections:
                mask_crop = det.get("mask_crop")
                bx1, by1 = det.get("bubble_x1", 0), det.get("bubble_y1", 0)
                bw, bh = det.get("bubble_w", 0), det.get("bubble_h", 0)
                if mask_crop is not None and mask_crop.size > 0 and bw > 0 and bh > 0:
                    y1_ = max(0, by1)
                    y2_ = min(img_h, by1 + bh)
                    x1_ = max(0, bx1)
                    x2_ = min(img_w, bx1 + bw)
                    h_, w_ = y2_ - y1_, x2_ - x1_
                    cy_off, cx_off = y1_ - by1, x1_ - bx1
                    if h_ > 0 and w_ > 0 and cy_off >= 0 and cx_off >= 0 and cy_off + h_ <= mask_crop.shape[0] and cx_off + w_ <= mask_crop.shape[1]:
                        mask_global[y1_:y2_, x1_:x2_] = np.maximum(
                            mask_global[y1_:y2_, x1_:x2_],
                            mask_crop[cy_off : cy_off + h_, cx_off : cx_off + w_],
                        )
                else:
                    cx, cy, cw, ch_h = det["x"], det["y"], det["w"], det["h"]
                    mask_global[cy : cy + ch_h, cx : cx + cw] = 255
            class_masks_global[cls_id] = mask_global

        # Анализ по связным компонентам класса 0 (текст)
        text_mask_global = class_masks_global.get(0, np.zeros((img_h, img_w), dtype=np.uint8))
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(text_mask_global, connectivity=8)
        analyzer = YOLOStyleAnalyzer(gradient_threshold=30)
        print("\n" + "=" * 60)
        print(f"[Анализ текста] Изображение: {os.path.basename(img_path)}")
        print(f"[Анализ текста] Обнаруженные классы: {sorted(all_class_detections.keys())}")
        print(f"[Анализ текста] Связных компонентов текста (класс 0): {num_labels - 1}")
        # Отладочная информация о масках классов
        for cls_id, mask in class_masks_global.items():
            pixel_count = np.sum(mask > 0)
            print(f"[DEBUG] Класс {cls_id}: {pixel_count} пикселей в глобальной маске")
        print("=" * 60)
        for label_id in range(1, num_labels):
            component_mask = (labels == label_id).astype(np.uint8) * 255
            area = stats[label_id, cv2.CC_STAT_AREA]
            if area < 5:
                continue
            
            # Собираем маски классов для этого компонента
            # Важно: обводка и свечение находятся ВНЕ области текста, поэтому нужно
            # использовать bounding box компонента с большим отступом
            component_class_masks = {}
            
            # Для класса 0 (текст) берем только компонент
            if 0 in class_masks_global:
                component_class_masks[0] = component_mask
            
            # Получаем bounding box компонента текста
            x_min = stats[label_id, cv2.CC_STAT_LEFT]
            y_min = stats[label_id, cv2.CC_STAT_TOP]
            width = stats[label_id, cv2.CC_STAT_WIDTH]
            height = stats[label_id, cv2.CC_STAT_HEIGHT]
            
            # Расширяем bounding box с большим отступом (50-100 пикселей) для захвата обводки/свечения
            margin = 100
            x_expanded_min = max(0, x_min - margin)
            y_expanded_min = max(0, y_min - margin)
            x_expanded_max = min(img_w, x_min + width + margin)
            y_expanded_max = min(img_h, y_min + height + margin)
            
            # Создаем маску расширенной области
            expanded_region = np.zeros((img_h, img_w), dtype=np.uint8)
            expanded_region[y_expanded_min:y_expanded_max, x_expanded_min:x_expanded_max] = 255
            
            # Для остальных классов (обводка, свечение) берем маски в расширенной области
            for cls_id, global_mask in class_masks_global.items():
                if cls_id == 0:
                    continue  # Уже обработали выше
                
                # Берем маску класса в расширенной области
                component_class_mask = cv2.bitwise_and(global_mask, expanded_region)
                
                # Исключаем пересечение с текстом (для обводки и свечения)
                if cls_id == 1:  # Обводка - исключаем текст
                    component_class_mask = cv2.bitwise_and(component_class_mask, cv2.bitwise_not(component_mask))
                elif cls_id == 2:  # Свечение - исключаем текст и обводку
                    component_class_mask = cv2.bitwise_and(component_class_mask, cv2.bitwise_not(component_mask))
                    if 1 in component_class_masks:
                        component_class_mask = cv2.bitwise_and(component_class_mask, cv2.bitwise_not(component_class_masks[1]))
                
                pixel_count = np.sum(component_class_mask > 0)
                if pixel_count > 0:
                    component_class_masks[cls_id] = component_class_mask
                    print(f"[DEBUG] Компонент {label_id}, класс {cls_id}: {pixel_count} пикселей после обработки")
            
            # Отладочная информация перед анализом
            if len(component_class_masks) > 0:
                print(f"[DEBUG] Компонент {label_id}: переданы классы {sorted(component_class_masks.keys())}")
            
            analyzer.analyze_and_print(img, component_class_masks, component_id=label_id)
        print("=" * 60 + "\n")

        # Визуализация: маски всех классов
        if np.sum(text_mask_global) > 0:
            overlay = img.copy()
            # Класс 0 (текст) - зелёный
            overlay[text_mask_global > 0] = (0, 255, 0)
            # Класс 1 (обводка) - синий
            if 1 in class_masks_global:
                overlay[class_masks_global[1] > 0] = (255, 0, 0)
            # Класс 2 (свечение) - красный
            if 2 in class_masks_global:
                overlay[class_masks_global[2] > 0] = (0, 0, 255)
            cv2.imshow("Stage2: маски YOLO (0=зелёный, 1=синий, 2=красный)", overlay)
            print("[Hybrid] Stage2: маски классов YOLO. Press any key to continue...")
            cv2.waitKey(0)

        cv2.destroyAllWindows()

if __name__ == "__main__":
    """
    Локальный стенд без аргументов командной строки.
    Просто правишь пути ниже под свои модели и директорию со сканами — и запускаешь файл.
    """

    SCANS_DIR = r"C:\Users\1\PycharmProjects\ManhwaHelperUI\dataset_updates\2026-01-29_train"  # директория со сканами (jpg/png)
    BUBBLE_MODEL_PATH = r"C:\Users\1\PycharmProjects\ManhwaHelperUI\manhwa_models\manhwa_detect_v4_medium.pt"  # YOLO-модель баблов
    SEGMENT_MODEL_PATH = r"C:\Users\1\PycharmProjects\ManhwaHelperUI\manhwa_models\manhwa_segment_v1_large.pt"  # YOLO-сегментатор букв
    OUTPUT_DIR = r"C:\Users\1\PycharmProjects\ManhwaHelperUI\tuning_results"

    run_hybrid_pipeline(
        scans_dir=SCANS_DIR,
        bubble_model_path=BUBBLE_MODEL_PATH,
        segment_model_path=SEGMENT_MODEL_PATH,
        output_dir=OUTPUT_DIR,
    )

