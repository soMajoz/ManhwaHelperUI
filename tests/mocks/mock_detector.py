# -*- coding: utf-8 -*-
"""
Mock Detector для тестирования
Реализует интерфейс IDetector без реальной детекции
"""

from typing import List
from utils.types_struct import BubbleData


class MockDetector:
    """Mock реализация IDetector для unit тестов"""
    
    def __init__(self, return_bubbles: List[BubbleData] = None):
        """
        Args:
            return_bubbles: Список bubbles для возврата при вызове detect()
        """
        self._return_bubbles = return_bubbles or []
        self._confidence_threshold = 0.5
        self._detect_called = False
        self._last_image_path = None
    
    def detect(self, image_path: str) -> List[BubbleData]:
        """Mock детекция - возвращает предустановленные bubbles"""
        self._detect_called = True
        self._last_image_path = image_path
        return self._return_bubbles.copy()
    
    @property
    def model_name(self) -> str:
        return "MockYOLO"
    
    @property
    def confidence_threshold(self) -> float:
        return self._confidence_threshold
    
    def set_confidence_threshold(self, threshold: float) -> None:
        self._confidence_threshold = threshold
    
    # === TEST HELPERS ===
    
    def was_detect_called(self) -> bool:
        """Проверка что detect() был вызван"""
        return self._detect_called
    
    def get_last_image_path(self) -> str:
        """Получить путь последнего вызова detect()"""
        return self._last_image_path
    
    def set_return_bubbles(self, bubbles: List[BubbleData]) -> None:
        """Установить bubbles для возврата"""
        self._return_bubbles = bubbles
