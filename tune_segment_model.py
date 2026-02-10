# -*- coding: utf-8 -*-
"""
YOLOv8 Segmentation Model Tuning Script
Тестирует модель сегментации букв и объединяет их в слова
"""

import os
import sys
import time
import json
from pathlib import Path
from typing import Dict, List, Tuple
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
import cv2
import numpy as np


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
            # Проверяем вертикальное перекрытие с предыдущей буквой
            prev = current_line[-1]
            
            # Вычисляем перекрытие по Y
            y_overlap = self._calc_vertical_overlap(prev, det)
            
            # Если перекрытие > 50% высоты - это та же строка
            if y_overlap > 0.5:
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
                prev_char = current_word[-1]
                
                # Расстояние между буквами (горизонтальное)
                distance = char['x'] - (prev_char['x'] + prev_char['w'])
                
                # Если расстояние меньше порога - это одно слово
                if distance < space_threshold:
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
    
    def _merge_chars_to_bbox(self, chars: List[Dict], line_idx: int) -> Dict:
        """Объединить список букв в один bbox"""
        if not chars:
            return None
        
        # Находим границы объединенного бокса
        min_x = min(c['x'] for c in chars)
        min_y = min(c['y'] for c in chars)
        max_x = max(c['x'] + c['w'] for c in chars)
        max_y = max(c['y'] + c['h'] for c in chars)
        
        # Усредняем confidence
        avg_conf = np.mean([c['confidence'] for c in chars])
        
        return {
            'x': min_x,
            'y': min_y,
            'w': max_x - min_x,
            'h': max_y - min_y,
            'confidence': avg_conf,
            'num_chars': len(chars),
            'line_idx': line_idx
        }


class SegmentModelTuner:
    """
    Тюнер для сегментирующей модели YOLOv8-seg
    """
    
    def __init__(self, model_path: str, test_images_dir: str, output_dir: str = "segment_tuning_results"):
        self.model_path = model_path
        self.test_images_dir = test_images_dir
        self.output_dir = output_dir
        
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"[Tuner] Segment Model: {model_path}")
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
    
    def process_image(
        self,
        image_path: str,
        model: AutoDetectionModel,
        conf: float = 0.25,
        iou: float = 0.5,
        space_threshold: float = 1.5
    ) -> Dict:
        """
        Обработать изображение: детекция → слияние букв
        
        Args:
            image_path: Путь к изображению
            model: SAHI модель
            conf: Confidence threshold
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
        
        # Обновляем параметры модели
        model.confidence_threshold = conf
        
        # Запускаем детекцию (модель обучена на 640x640!)
        start_time = time.time()
        
        try:
            result = get_sliced_prediction(
                image_path,
                model,
                slice_height=640,  # Для seg модели!
                slice_width=640,
                overlap_height_ratio=0.2,
                overlap_width_ratio=0.2,
                perform_standard_pred=False,
                verbose=0,
                postprocess_type="NMS",
                postprocess_match_threshold=iou,
                postprocess_class_agnostic=True
            )
            
            detection_time = time.time() - start_time
            
            # Собираем детекции букв
            char_detections = []
            
            for obj in result.object_prediction_list:
                bbox = obj.bbox
                x = int(bbox.minx)
                y = int(bbox.miny)
                w = int(bbox.maxx - bbox.minx)
                h = int(bbox.maxy - bbox.miny)
                
                # Проверяем размер детекции (если > 640 → ресайзим)
                if w > 640 or h > 640:
                    # Пропорциональный ресайз
                    scale = 640.0 / max(w, h)
                    w = int(w * scale)
                    h = int(h * scale)
                
                char_detections.append({
                    'x': x,
                    'y': y,
                    'w': w,
                    'h': h,
                    'confidence': obj.score.value
                })
            
            # Объединяем буквы в слова
            merger = CharacterMerger(space_threshold_multiplier=space_threshold)
            merged_words = merger.merge_characters(char_detections)
            
            return {
                'success': True,
                'num_chars': len(char_detections),
                'num_words': len(merged_words),
                'detection_time': detection_time,
                'char_detections': char_detections,
                'word_detections': merged_words,
                'avg_chars_per_word': len(char_detections) / len(merged_words) if merged_words else 0
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def visualize_results(
        self,
        image_path: str,
        char_dets: List[Dict],
        word_dets: List[Dict]
    ) -> np.ndarray:
        """
        Визуализировать детекции букв и слов
        
        Args:
            image_path: Путь к изображению
            char_dets: Детекции букв
            word_dets: Детекции слов (объединенные)
            
        Returns:
            Изображение с визуализацией
        """
        img = cv2.imread(image_path)
        if img is None:
            return None
        
        img_h, img_w = img.shape[:2]
        
        # Масштабируем для отображения
        max_display_width = 800
        if img_w > max_display_width:
            scale = max_display_width / img_w
            display_w = max_display_width
            display_h = int(img_h * scale)
        else:
            scale = 1.0
            display_w = img_w
            display_h = img_h
        
        # Создаем два изображения: буквы и слова
        img_chars = img.copy()
        img_words = img.copy()
        
        # Рисуем буквы (красные)
        for char in char_dets:
            cv2.rectangle(img_chars, 
                         (char['x'], char['y']), 
                         (char['x'] + char['w'], char['y'] + char['h']),
                         (0, 0, 255), 2)
        
        # Рисуем слова (зеленые)
        for word in word_dets:
            cv2.rectangle(img_words,
                         (word['x'], word['y']),
                         (word['x'] + word['w'], word['y'] + word['h']),
                         (0, 255, 0), 3)
            
            # Подпись с количеством букв
            text = f"{word['num_chars']}ch"
            cv2.putText(img_words, text,
                       (word['x'], word['y'] - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Масштабируем
        if scale != 1.0:
            img_chars = cv2.resize(img_chars, (display_w, display_h))
            img_words = cv2.resize(img_words, (display_w, display_h))
        
        # Создаем canvas для двух изображений
        canvas_h = display_h + 60
        canvas_w = display_w * 2 + 30
        canvas = np.ones((canvas_h, canvas_w, 3), dtype=np.uint8) * 240
        
        # Размещаем изображения
        canvas[10:10+display_h, 10:10+display_w] = img_chars
        canvas[10:10+display_h, 20+display_w:20+display_w*2] = img_words
        
        # Подписи
        cv2.rectangle(canvas, (10, display_h+10), (10+display_w, display_h+55), (255, 255, 255), -1)
        cv2.putText(canvas, f"Characters: {len(char_dets)}", (15, display_h+35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        cv2.rectangle(canvas, (20+display_w, display_h+10), (20+display_w*2, display_h+55), (255, 255, 255), -1)
        cv2.putText(canvas, f"Words: {len(word_dets)}", (25+display_w, display_h+35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        return canvas
    
    def run_tuning(self):
        """Запустить тюнинг с разными параметрами space_threshold"""
        print("\n" + "=" * 80)
        print("SEGMENT MODEL TUNING - CHARACTER MERGING")
        print("=" * 80)
        
        # Получаем тестовые изображения
        test_images = self.get_test_images()
        if not test_images:
            print("[ERROR] No test images found!")
            return
        
        # Тестируем разные пороги для пробелов
        space_thresholds = [1.2, 1.5, 2.0, 2.5]
        
        print(f"\n[Tuner] Testing {len(space_thresholds)} space thresholds on {len(test_images)} images")
        print(f"[Tuner] Space thresholds: {space_thresholds}")
        
        # Загружаем модель
        print(f"\n[Tuner] Loading YOLOv8-seg model...")
        model = AutoDetectionModel.from_pretrained(
            model_type='yolov8',
            model_path=self.model_path,
            confidence_threshold=0.25,
            device='cuda:0',
        )
        
        # Обрабатываем каждое изображение
        for img_idx, image_path in enumerate(test_images, 1):
            img_name = os.path.basename(image_path)
            print(f"\n{'-' * 80}")
            print(f"[{img_idx}/{len(test_images)}] Processing: {img_name}")
            print(f"{'-' * 80}")
            
            # Тестируем разные пороги
            for threshold in space_thresholds:
                print(f"  Testing space_threshold={threshold}...", end=" ", flush=True)
                
                result = self.process_image(image_path, model, 
                                           conf=0.25, iou=0.5, 
                                           space_threshold=threshold)
                
                if result['success']:
                    print(f"✓ {result['num_chars']} chars → {result['num_words']} words "
                          f"({result['avg_chars_per_word']:.1f} chars/word), "
                          f"{result['detection_time']:.2f}s")
                    
                    # Визуализируем лучший вариант (1.5)
                    if threshold == 1.5:
                        canvas = self.visualize_results(
                            image_path,
                            result['char_detections'],
                            result['word_detections']
                        )
                        
                        if canvas is not None:
                            window_name = f"Segment Results: {img_name}"
                            cv2.imshow(window_name, canvas)
                            
                            # Сохраняем
                            output_path = os.path.join(self.output_dir, f"seg_{img_name}")
                            cv2.imwrite(output_path, canvas)
                else:
                    print(f"✗ Error: {result.get('error', 'Unknown')}")
            
            print(f"\n  Press any key to continue (or 'q' to quit)...")
            key = cv2.waitKey(0) & 0xFF
            cv2.destroyAllWindows()
            
            if key == ord('q') or key == ord('Q'):
                print("\n[Tuner] Interrupted by user")
                break
        
        cv2.destroyAllWindows()
        print("\n[Tuner] Tuning complete!")


def main():
    """Main entry point"""
    MODEL_PATH = r"C:\Users\1\PycharmProjects\ManhwaHelperUI\manhwa_models\manhwa_segment_v1_large.pt"
    TEST_IMAGES_DIR = r"C:\Users\1\PycharmProjects\ManhwaHelperUI\dataset_updates\2025-12-24_train"
    OUTPUT_DIR = "segment_tuning_results"
    
    # Проверяем наличие модели
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Model not found: {MODEL_PATH}")
        return
    
    # Проверяем наличие тестовых изображений
    if not os.path.exists(TEST_IMAGES_DIR):
        print(f"[ERROR] Test images directory not found: {TEST_IMAGES_DIR}")
        return
    
    # Создаем тюнер
    tuner = SegmentModelTuner(
        model_path=MODEL_PATH,
        test_images_dir=TEST_IMAGES_DIR,
        output_dir=OUTPUT_DIR
    )
    
    # Запускаем тюнинг
    tuner.run_tuning()


if __name__ == "__main__":
    main()
