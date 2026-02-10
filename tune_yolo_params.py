# -*- coding: utf-8 -*-
"""
YOLO Parameters Tuning Script
Тестирует различные комбинации параметров для оптимизации детекции текста в манхве
"""

import os
import sys
import time
import json
import itertools
from pathlib import Path
from typing import Dict, List, Tuple
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
import cv2
import numpy as np


class ImageViewer:
    """
    Интерактивный просмотрщик изображений с зумом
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


class YOLOParamsTuner:
    """
    Класс для тестирования различных комбинаций параметров YOLO
    """
    
    def __init__(self, model_path: str, test_images_dir: str, output_dir: str = "tuning_results"):
        """
        Args:
            model_path: Путь к модели YOLO
            test_images_dir: Папка с тестовыми изображениями
            output_dir: Папка для сохранения результатов
        """
        self.model_path = model_path
        self.test_images_dir = test_images_dir
        self.output_dir = output_dir
        
        # Создаем папку для результатов
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"[Tuner] Model: {model_path}")
        print(f"[Tuner] Test images: {test_images_dir}")
        print(f"[Tuner] Output: {output_dir}")
    
    def get_test_images(self) -> List[str]:
        """Получить список тестовых изображений"""
        extensions = ['.jpg', '.jpeg', '.png']
        images = []
        
        for ext in extensions:
            images.extend(Path(self.test_images_dir).glob(f"*{ext}"))
        
        images = [str(img) for img in images]
        print(f"[Tuner] Found {len(images)} test images")
        return images
    
    def create_param_combinations(self) -> List[Dict]:
        """
        Создать комбинации параметров для тестирования
        
        Returns:
            Список словарей с параметрами
        """
        # Параметры для тестирования
        conf_values = [0.15, 0.20, 0.25, 0.30]
        iou_values = [0.4, 0.5, 0.6, 0.7]
        agnostic_nms_values = [True, False]
        augment_values = [True, False]  # TTA
        half_values = [True, False]  # FP16
        
        combinations = []
        
        # Генерируем все комбинации (будет много!)
        for conf, iou, agnostic, augment, half in itertools.product(
            conf_values, iou_values, agnostic_nms_values, augment_values, half_values
        ):
            combinations.append({
                'conf': conf,
                'iou': iou,
                'agnostic_nms': agnostic,
                'augment': augment,
                'half': half,
                'imgsz': 1280  # Фиксированный размер
            })
        
        print(f"[Tuner] Generated {len(combinations)} parameter combinations")
        return combinations
    
    def create_smart_combinations(self) -> List[Dict]:
        """
        Создать умные комбинации (меньше вариантов, но более осмысленные)
        """
        combinations = [
            # Baseline (дефолтные настройки)
            {
                'name': 'baseline',
                'conf': 0.25,
                'iou': 0.7,
                'agnostic_nms': False,
                'augment': False,
                'half': False,
                'imgsz': 1280
            },
            # Optimized for small text (низкий conf, низкий iou)
            {
                'name': 'small_text_optimized',
                'conf': 0.15,
                'iou': 0.4,
                'agnostic_nms': True,
                'augment': False,
                'half': True,
                'imgsz': 1280
            },
            # High quality (TTA enabled)
            {
                'name': 'high_quality_tta',
                'conf': 0.20,
                'iou': 0.5,
                'agnostic_nms': True,
                'augment': True,  # TTA - медленно, но точно
                'half': True,
                'imgsz': 1280
            },
            # Fast inference (FP16, no TTA)
            {
                'name': 'fast_inference',
                'conf': 0.20,
                'iou': 0.5,
                'agnostic_nms': True,
                'augment': False,
                'half': True,  # FP16 - быстрее в 2 раза
                'imgsz': 1280
            },
            # Aggressive detection (catch everything)
            {
                'name': 'aggressive',
                'conf': 0.10,
                'iou': 0.3,
                'agnostic_nms': True,
                'augment': False,
                'half': True,
                'imgsz': 1280
            },
            # Conservative detection (only confident boxes)
            {
                'name': 'conservative',
                'conf': 0.30,
                'iou': 0.6,
                'agnostic_nms': True,
                'augment': False,
                'half': True,
                'imgsz': 1280
            },
        ]
        
        print(f"[Tuner] Created {len(combinations)} smart combinations")
        return combinations
    
    def test_combination(
        self, 
        image_path: str, 
        params: Dict,
        model: AutoDetectionModel
    ) -> Dict:
        """
        Тестировать одну комбинацию параметров на одном изображении
        
        Args:
            image_path: Путь к изображению
            params: Параметры для тестирования
            model: SAHI модель
            
        Returns:
            Результаты тестирования
        """
        # Загружаем изображение для получения размеров
        img = cv2.imread(image_path)
        if img is None:
            return None
        
        img_h, img_w = img.shape[:2]
        
        # Применяем SAHI стратегию (как в detector.py)
        needs_downscale = img_w > 1280
        scale_factor = 1.0
        temp_image_path = image_path
        
        if needs_downscale:
            scale_factor = img_w / 1280.0
            new_width = 1280
            new_height = int(img_h / scale_factor)
            resized_img = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_AREA)
            temp_image_path = image_path + ".temp_tuning.jpg"
            cv2.imwrite(temp_image_path, resized_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        
        # Обновляем параметры модели
        model.confidence_threshold = params['conf']
        
        # Запускаем детекцию с таймингом
        start_time = time.time()
        
        try:
            result = get_sliced_prediction(
                temp_image_path,
                model,
                slice_height=1280,
                slice_width=1280,
                overlap_height_ratio=0.2,
                overlap_width_ratio=0.2,
                perform_standard_pred=False,
                verbose=0,
                # Параметры пост-процессинга
                postprocess_type="NMS",
                postprocess_match_threshold=params['iou'],
                postprocess_class_agnostic=params['agnostic_nms']
            )
            
            inference_time = time.time() - start_time
            
            # Подсчитываем детекции
            num_detections = len(result.object_prediction_list)
            
            # Анализируем размеры боксов
            box_sizes = []
            confidences = []
            
            for obj in result.object_prediction_list:
                bbox = obj.bbox
                w = bbox.maxx - bbox.minx
                h = bbox.maxy - bbox.miny
                
                # Масштабируем обратно если нужно
                if needs_downscale:
                    w *= scale_factor
                    h *= scale_factor
                
                box_sizes.append(w * h)
                confidences.append(obj.score.value)
            
            # Удаляем временный файл
            if needs_downscale and os.path.exists(temp_image_path):
                try:
                    os.remove(temp_image_path)
                except:
                    pass
            
            return {
                'success': True,
                'num_detections': num_detections,
                'inference_time': inference_time,
                'avg_confidence': np.mean(confidences) if confidences else 0,
                'min_confidence': min(confidences) if confidences else 0,
                'max_confidence': max(confidences) if confidences else 0,
                'avg_box_size': np.mean(box_sizes) if box_sizes else 0,
                'min_box_size': min(box_sizes) if box_sizes else 0,
                'max_box_size': max(box_sizes) if box_sizes else 0,
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def visualize_detections(self, image_path: str, results_dict: Dict) -> np.ndarray:
        """
        Визуализировать детекции для трех вариантов
        
        Args:
            image_path: Путь к изображению
            results_dict: Словарь с результатами для каждого варианта
            
        Returns:
            Изображение с визуализацией
        """
        # Загружаем оригинальное изображение
        original_img = cv2.imread(image_path)
        if original_img is None:
            return None
        
        img_h, img_w = original_img.shape[:2]
        
        # Создаем 3 копии для визуализации
        variants = ['baseline', 'small_text_optimized', 'aggressive']
        colors = {
            'baseline': (0, 255, 0),          # Зеленый
            'small_text_optimized': (255, 0, 0),  # Синий
            'aggressive': (0, 165, 255)        # Оранжевый
        }
        
        # Размер для отображения (масштабируем если слишком большое)
        max_display_width = 600
        if img_w > max_display_width:
            scale = max_display_width / img_w
            display_w = max_display_width
            display_h = int(img_h * scale)
        else:
            scale = 1.0
            display_w = img_w
            display_h = img_h
        
        # Создаем холст для 3 изображений (горизонтально)
        canvas_h = display_h + 60  # +60 для текста снизу
        canvas_w = display_w * 3 + 40  # +40 для отступов
        canvas = np.ones((canvas_h, canvas_w, 3), dtype=np.uint8) * 240  # Светло-серый фон
        
        x_offset = 10
        
        for idx, variant in enumerate(variants):
            if variant not in results_dict:
                continue
            
            result = results_dict[variant]
            
            # Копируем и масштабируем изображение
            img_copy = original_img.copy()
            
            # Рисуем боксы
            if 'detections' in result:
                for det in result['detections']:
                    x, y, w, h = det['x'], det['y'], det['w'], det['h']
                    conf = det['confidence']
                    
                    # Рисуем прямоугольник
                    cv2.rectangle(img_copy, (x, y), (x + w, y + h), colors[variant], 2)
                    
                    # Рисуем confidence
                    text = f"{conf:.2f}"
                    cv2.putText(img_copy, text, (x, y - 5), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors[variant], 2)
            
            # Масштабируем для отображения
            if scale != 1.0:
                img_display = cv2.resize(img_copy, (display_w, display_h))
            else:
                img_display = img_copy
            
            # Размещаем на холсте
            canvas[10:10+display_h, x_offset:x_offset+display_w] = img_display
            
            # Добавляем подпись снизу
            label = f"{variant}"
            stats = f"{result.get('num_detections', 0)} det, {result.get('inference_time', 0):.2f}s"
            
            # Фон для текста
            cv2.rectangle(canvas, 
                         (x_offset, display_h + 10), 
                         (x_offset + display_w, display_h + 55),
                         (255, 255, 255), -1)
            
            # Текст
            cv2.putText(canvas, label, 
                       (x_offset + 5, display_h + 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
            cv2.putText(canvas, stats, 
                       (x_offset + 5, display_h + 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)
            
            x_offset += display_w + 10
        
        return canvas
    
    def test_combination_with_detections(
        self, 
        image_path: str, 
        params: Dict,
        model: AutoDetectionModel
    ) -> Dict:
        """
        Тестировать комбинацию и вернуть детекции для визуализации
        """
        result = self.test_combination(image_path, params, model)
        
        if not result or not result['success']:
            return result
        
        # Загружаем изображение для получения детекций
        img = cv2.imread(image_path)
        if img is None:
            return result
        
        img_h, img_w = img.shape[:2]
        needs_downscale = img_w > 1280
        scale_factor = 1.0
        temp_image_path = image_path
        
        if needs_downscale:
            scale_factor = img_w / 1280.0
            new_width = 1280
            new_height = int(img_h / scale_factor)
            resized_img = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_AREA)
            temp_image_path = image_path + ".temp_tuning.jpg"
            cv2.imwrite(temp_image_path, resized_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        
        # Обновляем параметры модели
        model.confidence_threshold = params['conf']
        
        # Запускаем детекцию
        sahi_result = get_sliced_prediction(
            temp_image_path,
            model,
            slice_height=1280,
            slice_width=1280,
            overlap_height_ratio=0.2,
            overlap_width_ratio=0.2,
            perform_standard_pred=False,
            verbose=0,
            postprocess_type="NMS",
            postprocess_match_threshold=params['iou'],
            postprocess_class_agnostic=params['agnostic_nms']
        )
        
        # Собираем детекции
        detections = []
        for obj in sahi_result.object_prediction_list:
            bbox = obj.bbox
            x = int(bbox.minx)
            y = int(bbox.miny)
            w = int(bbox.maxx - bbox.minx)
            h = int(bbox.maxy - bbox.miny)
            
            # Масштабируем обратно
            if needs_downscale:
                x = int(x * scale_factor)
                y = int(y * scale_factor)
                w = int(w * scale_factor)
                h = int(h * scale_factor)
            
            detections.append({
                'x': x,
                'y': y,
                'w': w,
                'h': h,
                'confidence': obj.score.value
            })
        
        # Удаляем временный файл
        if needs_downscale and os.path.exists(temp_image_path):
            try:
                os.remove(temp_image_path)
            except:
                pass
        
        result['detections'] = detections
        return result
    
    def run_tuning(self, use_smart_combinations: bool = True):
        """
        Запустить процесс тюнинга с визуализацией
        Обрабатывает каждое изображение по 3 критериям и показывает результаты
        """
        print("\n" + "=" * 80)
        print("YOLO PARAMETERS TUNING WITH VISUALIZATION")
        print("=" * 80)
        
        # Получаем тестовые изображения
        test_images = self.get_test_images()
        if not test_images:
            print("[ERROR] No test images found!")
            return
        
        # Используем только 3 ключевых варианта
        key_combinations = [
            {
                'name': 'baseline',
                'conf': 0.25,
                'iou': 0.7,
                'agnostic_nms': False,
                'augment': False,
                'half': False,
                'imgsz': 1280
            },
            {
                'name': 'small_text_optimized',
                'conf': 0.15,
                'iou': 0.4,
                'agnostic_nms': True,
                'augment': False,
                'half': True,
                'imgsz': 1280
            },
            {
                'name': 'aggressive',
                'conf': 0.10,
                'iou': 0.45,
                'agnostic_nms': True,
                'augment': False,
                'half': True,
                'imgsz': 1280
            },
        ]
        
        print(f"\n[Tuner] Testing 3 key combinations on {len(test_images)} images")
        print(f"[Tuner] Combinations:")
        for combo in key_combinations:
            print(f"  - {combo['name']}: conf={combo['conf']}, iou={combo['iou']}, "
                  f"agnostic={combo['agnostic_nms']}, half={combo['half']}")
        
        # Загружаем базовую модель
        print(f"\n[Tuner] Loading YOLO model...")
        base_model = AutoDetectionModel.from_pretrained(
            model_type='yolov8',
            model_path=self.model_path,
            confidence_threshold=0.25,
            device='cuda:0',
        )
        
        # Хранилище результатов
        all_results = {combo['name']: {'params': combo, 'images': []} 
                      for combo in key_combinations}
        
        # Обрабатываем каждое изображение
        for img_idx, image_path in enumerate(test_images, 1):
            img_name = os.path.basename(image_path)
            print(f"\n{'-' * 80}")
            print(f"[{img_idx}/{len(test_images)}] Processing: {img_name}")
            print(f"{'-' * 80}")
            
            # Результаты для текущего изображения
            image_results = {}
            
            # Тестируем все 3 варианта
            for combo in key_combinations:
                combo_name = combo['name']
                print(f"  Testing {combo_name}...", end=" ", flush=True)
                
                result = self.test_combination_with_detections(image_path, combo, base_model)
                
                if result and result['success']:
                    print(f"✓ {result['num_detections']} det, {result['inference_time']:.2f}s, "
                          f"avg_conf={result['avg_confidence']:.2f}")
                    
                    all_results[combo_name]['images'].append({
                        'image': img_name,
                        **result
                    })
                    
                    image_results[combo_name] = result
                else:
                    print(f"✗ Error: {result.get('error', 'Unknown') if result else 'None'}")
            
            # Визуализируем результаты
            if len(image_results) == 3:
                print(f"  Creating visualization...", end=" ", flush=True)
                
                canvas = self.visualize_detections(image_path, image_results)
                
                if canvas is not None:
                    # Сохраняем визуализацию
                    output_path = os.path.join(self.output_dir, f"viz_{img_name}")
                    cv2.imwrite(output_path, canvas)
                    print(f"✓ Saved to {output_path}")
                    
                    # Показываем окно с интерактивным зумом
                    window_name = f"Tuning Results: {img_name}"
                    viewer = ImageViewer(window_name, canvas)
                    
                    print(f"\n  Controls:")
                    print(f"    - Ctrl+Wheel: Zoom in/out at cursor position")
                    print(f"    - Any key: Next image")
                    print(f"    - Q: Quit")
                    
                    key = viewer.show()
                    viewer.destroy()
                    
                    if key == ord('q') or key == ord('Q'):
                        print("\n[Tuner] Interrupted by user")
                        break
                else:
                    print(f"✗ Visualization failed")
        
        cv2.destroyAllWindows()
        
        # Вычисляем средние метрики
        print("\n" + "=" * 80)
        print("SUMMARY")
        print("=" * 80)
        
        for combo_name, combo_data in all_results.items():
            if combo_data['images']:
                combo_data['summary'] = {
                    'avg_detections': np.mean([r['num_detections'] for r in combo_data['images']]),
                    'avg_time': np.mean([r['inference_time'] for r in combo_data['images']]),
                    'avg_confidence': np.mean([r['avg_confidence'] for r in combo_data['images']]),
                    'total_detections': sum([r['num_detections'] for r in combo_data['images']])
                }
                
                print(f"\n{combo_name}:")
                print(f"  Avg detections: {combo_data['summary']['avg_detections']:.1f}/image")
                print(f"  Avg time: {combo_data['summary']['avg_time']:.2f}s/image")
                print(f"  Avg confidence: {combo_data['summary']['avg_confidence']:.2f}")
                print(f"  Total detections: {combo_data['summary']['total_detections']}")
        
        # Сохраняем результаты
        results_list = list(all_results.values())
        self.save_results(results_list)
        self.print_best_combinations(results_list)
    
    def save_results(self, results: List[Dict]):
        """Сохранить результаты в JSON"""
        output_file = os.path.join(self.output_dir, "tuning_results.json")
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"\n[Tuner] Results saved to: {output_file}")
    
    def print_best_combinations(self, results: List[Dict]):
        """Вывести лучшие комбинации по различным критериям"""
        print("\n" + "=" * 80)
        print("BEST COMBINATIONS")
        print("=" * 80)
        
        # Фильтруем комбинации с результатами
        valid_results = [r for r in results if 'summary' in r]
        
        if not valid_results:
            print("No valid results!")
            return
        
        # Лучшая по количеству детекций
        best_detections = max(valid_results, key=lambda r: r['summary']['avg_detections'])
        print("\n1. Most Detections:")
        print(f"   Name: {best_detections['params'].get('name', 'N/A')}")
        print(f"   Params: conf={best_detections['params']['conf']}, iou={best_detections['params']['iou']}, "
              f"agnostic={best_detections['params']['agnostic_nms']}")
        print(f"   Detections: {best_detections['summary']['avg_detections']:.1f}/image")
        print(f"   Time: {best_detections['summary']['avg_time']:.2f}s/image")
        
        # Лучшая по скорости
        best_speed = min(valid_results, key=lambda r: r['summary']['avg_time'])
        print("\n2. Fastest:")
        print(f"   Name: {best_speed['params'].get('name', 'N/A')}")
        print(f"   Params: conf={best_speed['params']['conf']}, iou={best_speed['params']['iou']}, "
              f"agnostic={best_speed['params']['agnostic_nms']}")
        print(f"   Time: {best_speed['summary']['avg_time']:.2f}s/image")
        print(f"   Detections: {best_speed['summary']['avg_detections']:.1f}/image")
        
        # Лучший баланс (много детекций + быстро)
        for r in valid_results:
            r['balance_score'] = r['summary']['avg_detections'] / r['summary']['avg_time']
        
        best_balance = max(valid_results, key=lambda r: r['balance_score'])
        print("\n3. Best Balance (detections/time):")
        print(f"   Name: {best_balance['params'].get('name', 'N/A')}")
        print(f"   Params: conf={best_balance['params']['conf']}, iou={best_balance['params']['iou']}, "
              f"agnostic={best_balance['params']['agnostic_nms']}")
        print(f"   Score: {best_balance['balance_score']:.2f} detections/second")
        print(f"   Detections: {best_balance['summary']['avg_detections']:.1f}/image")
        print(f"   Time: {best_balance['summary']['avg_time']:.2f}s/image")
        
        print("\n" + "=" * 80)


def main():
    """Main entry point"""
    # Настройки
    MODEL_PATH = r"C:\Users\1\PycharmProjects\ManhwaHelperUI\manhwa_models\manhwa_detect_v4_medium.pt"  # Путь к вашей модели
    TEST_IMAGES_DIR = r"C:\Users\1\PycharmProjects\ManhwaHelperUI\dataset_updates\2025-12-24_train"  # Папка с тестовыми изображениями
    OUTPUT_DIR = "tuning_results"
    
    # Проверяем наличие модели
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Model not found: {MODEL_PATH}")
        print("Please specify correct model path in the script.")
        return
    
    # Проверяем наличие тестовых изображений
    if not os.path.exists(TEST_IMAGES_DIR):
        print(f"[ERROR] Test images directory not found: {TEST_IMAGES_DIR}")
        print("Please create 'test_images' folder and add some manhwa pages for testing.")
        return
    
    # Создаем тюнер
    tuner = YOLOParamsTuner(
        model_path=MODEL_PATH,
        test_images_dir=TEST_IMAGES_DIR,
        output_dir=OUTPUT_DIR
    )
    
    # Запускаем тюнинг (используем умные комбинации для быстроты)
    tuner.run_tuning(use_smart_combinations=True)


if __name__ == "__main__":
    main()
