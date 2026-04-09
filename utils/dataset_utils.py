# -*- coding: utf-8 -*-
"""
Утилиты для автоматического сохранения удаленных детекций в dataset_updates
Для дальнейшего обучения/дообучения модели YOLO
"""

import copy
import os
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Tuple, Optional

import cv2
import numpy as np

from utils.types_struct import BubbleData


class DatasetSaver:
    """
    Класс для автоматического сохранения удаленных/отклоненных детекций
    """
    
    CROP_SIZE = 1280  # Размер квадратного кропа
    
    def __init__(self, base_path: str = "dataset_updates"):
        """
        Args:
            base_path: Базовая папка для сохранения датасета
        """
        self.base_path = Path(base_path)
        self.base_path.mkdir(exist_ok=True)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dataset_updates")
    
    def get_today_folder(self) -> Path:
        """Возвращает путь к папке текущего дня в формате YYYY-MM-DD_train"""
        today = datetime.now().strftime("%Y-%m-%d")
        folder = self.base_path / f"{today}_train"
        folder.mkdir(exist_ok=True)
        return folder
    
    def create_centered_crop(self, image: np.ndarray, bubble: BubbleData) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        """
        Создает квадратный кроп 1280x1280 с детекцией в центре
        
        Args:
            image: Исходное изображение
            bubble: Данные детекции
            
        Returns:
            crop: Вырезанное изображение 1280x1280
            bbox_in_crop: (x, y, w, h) координаты bbox относительно кропа
        """
        img_h, img_w = image.shape[:2]
        
        # Центр детекции
        bubble_cx = bubble.x + bubble.w // 2
        bubble_cy = bubble.y + bubble.h // 2
        
        # Центр кропа (используем int для стабильного размера 1280x1280)
        crop_x1 = int(bubble_cx) - self.CROP_SIZE // 2
        crop_y1 = int(bubble_cy) - self.CROP_SIZE // 2
        crop_x2 = crop_x1 + self.CROP_SIZE
        crop_y2 = crop_y1 + self.CROP_SIZE

        
        # Паддинг если кроп выходит за границы изображения (кастуем в int для OpenCV)
        pad_left = int(max(0, -crop_x1))
        pad_top = int(max(0, -crop_y1))
        pad_right = int(max(0, crop_x2 - img_w))
        pad_bottom = int(max(0, crop_y2 - img_h))

        
        # Корректируем координаты кропа
        crop_x1 = max(0, crop_x1)
        crop_y1 = max(0, crop_y1)
        crop_x2 = min(img_w, crop_x2)
        crop_y2 = min(img_h, crop_y2)
        
        # Вырезаем (кастуем в int для слайсинга numpy)
        ix1, iy1, ix2, iy2 = int(crop_x1), int(crop_y1), int(crop_x2), int(crop_y2)
        crop = image[iy1:iy2, ix1:ix2].copy()

        
        # Добавляем паддинг если нужно
        if pad_left > 0 or pad_top > 0 or pad_right > 0 or pad_bottom > 0:
            crop = cv2.copyMakeBorder(
                crop, 
                pad_top, pad_bottom, pad_left, pad_right,
                cv2.BORDER_CONSTANT, 
                value=(114, 114, 114)  # Серый цвет как в YOLO
            )
        
        # Координаты bbox относительно кропа
        bbox_x_in_crop = bubble.x - crop_x1 + pad_left
        bbox_y_in_crop = bubble.y - crop_y1 + pad_top
        bbox_w_in_crop = bubble.w
        bbox_h_in_crop = bubble.h
        
        return crop, (bbox_x_in_crop, bbox_y_in_crop, bbox_w_in_crop, bbox_h_in_crop)
    
    def save_detection(self, 
                      image: np.ndarray, 
                      bubble: BubbleData, 
                      original_filename: str,
                      reason: str = "deleted") -> bool:
        """
        Сохраняет удаленную детекцию в dataset_updates
        
        Args:
            image: Исходное изображение
            bubble: Данные детекции
            original_filename: Имя оригинального файла (без расширения)
            reason: Причина сохранения (deleted, rejected, conflict)
            
        Returns:
            True если сохранено успешно
        """
        try:
            # Создаем кроп
            crop, (bbox_x, bbox_y, bbox_w, bbox_h) = self.create_centered_crop(image, bubble)
            
            # Папка для сохранения
            save_folder = self.get_today_folder()
            
            # Генерируем уникальное имя файла
            timestamp = datetime.now().strftime("%H-%M-%S")
            base_name = f"crop_{timestamp}_x{bubble.x}_y{bubble.y}"
            
            # Сохраняем изображение
            img_path = save_folder / f"{base_name}.jpg"
            cv2.imwrite(str(img_path), crop)
            
            # Сохраняем txt с координатами bbox в формате YOLO
            # Формат: class_id center_x center_y width height (нормализованные 0-1)
            txt_path = save_folder / f"{base_name}.txt"
            
            # Нормализуем координаты bbox относительно кропа
            center_x_norm = (bbox_x + bbox_w / 2) / self.CROP_SIZE
            center_y_norm = (bbox_y + bbox_h / 2) / self.CROP_SIZE
            width_norm = bbox_w / self.CROP_SIZE
            height_norm = bbox_h / self.CROP_SIZE
            
            # Записываем в формате YOLO
            with open(txt_path, 'w', encoding='utf-8') as f:
                f.write(f"{bubble.class_id} {center_x_norm:.6f} {center_y_norm:.6f} {width_norm:.6f} {height_norm:.6f}\n")
            
            # Консоль + файл-лог, чтобы видеть порядок операций при падениях
            print(f"[DatasetSaver] Saved deleted detection: {base_name}.jpg")
            print(f"[DatasetSaver]   Class: {bubble.class_name} (ID: {bubble.class_id})")
            print(f"[DatasetSaver]   Original: {original_filename}")
            print(f"[DatasetSaver]   Reason: {reason}")
            try:
                from utils.debug_log import debug_log
                debug_log(
                    "DatasetSaver",
                    f"saved base_name={base_name}.jpg class={bubble.class_name}({bubble.class_id}) "
                    f"orig={original_filename} reason={reason} "
                    f"bbox=({bubble.x},{bubble.y},{bubble.w},{bubble.h})"
                )
            except Exception:
                pass
            
            return True
            
        except Exception as e:
            print(f"[DatasetSaver] ERROR saving detection: {e}")
            import traceback
            traceback.print_exc()
            return False

    def save_detection_from_path(
        self,
        image_path: str,
        bubble: BubbleData,
        original_filename: str,
        reason: str = "deleted",
    ) -> bool:
        """Загрузить исходное изображение с диска и сохранить detection в dataset_updates."""
        if not image_path or not os.path.exists(image_path):
            return False
        full_img = cv2.imread(image_path)
        if full_img is None:
            return False
        return self.save_detection(full_img, bubble, original_filename, reason=reason)

    def save_detection_async(
        self,
        image: np.ndarray,
        bubble: BubbleData,
        original_filename: str,
        reason: str = "deleted",
    ) -> Future:
        """Сохранить detection в фоне, не блокируя UI."""
        image_copy = image.copy()
        bubble_copy = copy.deepcopy(bubble)
        return self._executor.submit(
            self.save_detection,
            image_copy,
            bubble_copy,
            original_filename,
            reason,
        )

    def save_detection_from_path_async(
        self,
        image_path: str,
        bubble: BubbleData,
        original_filename: str,
        reason: str = "deleted",
    ) -> Future:
        """Загрузить изображение и сохранить detection в фоне, не блокируя UI."""
        bubble_copy = copy.deepcopy(bubble)
        return self._executor.submit(
            self.save_detection_from_path,
            str(image_path),
            bubble_copy,
            original_filename,
            reason,
        )
    
    def save_conflict_rejected(self,
                               image: np.ndarray,
                               rejected_bubbles: list,
                               original_filename: str) -> int:
        """
        Сохраняет несколько отклоненных детекций из конфликта
        
        Returns:
            Количество успешно сохраненных детекций
        """
        saved_count = 0
        for bubble in rejected_bubbles:
            if self.save_detection(image, bubble, original_filename, reason="conflict_rejected"):
                saved_count += 1
        return saved_count


# Глобальный экземпляр для использования в UI
_dataset_saver = None

def get_dataset_saver() -> DatasetSaver:
    """Возвращает глобальный экземпляр DatasetSaver (singleton)"""
    global _dataset_saver
    if _dataset_saver is None:
        _dataset_saver = DatasetSaver()
    return _dataset_saver
