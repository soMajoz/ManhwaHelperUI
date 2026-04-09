# -*- coding: utf-8 -*-
"""
YOLO Detector Adapter
Адаптирует существующий BubbleDetector к интерфейсу IDetector
Принцип: Adapter Pattern - делает несовместимые интерфейсы совместимыми
"""

from typing import List
from utils.detector import BubbleDetector
from utils.types_struct import BubbleData
from core.interfaces import IDetector, DetectionException


class YOLODetectorAdapter:
    """
    Адаптер для BubbleDetector, реализующий интерфейс IDetector.
    Позволяет использовать старый класс с новой архитектурой.
    """
    
    def __init__(self, model_path: str, confidence_threshold: float = 0.25):
        """
        Args:
            model_path: Путь к модели YOLO
            confidence_threshold: Порог уверенности
        """
        try:
            self._detector = BubbleDetector(model_path)
            self._model_path = model_path
            self._confidence_threshold = confidence_threshold
        except Exception as e:
            raise DetectionException(f"Failed to initialize YOLO detector: {e}")
    
    def detect(self, image_path: str) -> List[BubbleData]:
        """
        Обнаружить текстовые пузыри на изображении
        
        Args:
            image_path: Путь к изображению
            
        Returns:
            Список обнаруженных пузырей
        """
        try:
            bubbles = self._detector.detect(image_path)
            return bubbles
        except Exception as e:
            raise DetectionException(f"Detection failed: {e}")
    
    @property
    def model_name(self) -> str:
        """Имя используемой модели"""
        import os
        return os.path.basename(self._model_path)
    
    @property
    def confidence_threshold(self) -> float:
        """Порог уверенности для детекции"""
        return self._confidence_threshold
    
    def set_confidence_threshold(self, threshold: float) -> None:
        """Установить порог уверенности"""
        if not (0.0 <= threshold <= 1.0):
            raise ValueError(f"Threshold must be between 0.0 and 1.0, got: {threshold}")
        self._confidence_threshold = threshold

    def set_filter_logos(self, enabled: bool) -> None:
        """Включить/выключить фильтрацию логотипов"""
        if hasattr(self._detector, 'set_filter_logos'):
            self._detector.set_filter_logos(enabled)
        else:
             print("[YOLODetectorAdapter] Warning: underlying detector does not support set_filter_logos")
