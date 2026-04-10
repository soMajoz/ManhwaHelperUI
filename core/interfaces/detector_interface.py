# -*- coding: utf-8 -*-
"""
Detector Interface (Protocol)
Определяет контракт для детекторов (YOLO, etc)
Принцип: Open/Closed (OCP) - открыт для расширения, закрыт для модификации
"""

from typing import Protocol, runtime_checkable, List
from utils.types_struct import BubbleData


@runtime_checkable
class IDetector(Protocol):
    """
    Интерфейс для детектора объектов (text bubbles).
    Позволяет заменить YOLO на любую другую модель без изменения кода.
    """
    
    def detect(self, image_path: str) -> List[BubbleData]:
        """
        Обнаружить текстовые пузыри на изображении
        
        Args:
            image_path: Путь к изображению
            
        Returns:
            Список обнаруженных пузырей
            
        Raises:
            DetectionException: При ошибке детекции
        """
        ...
    
    @property
    def model_name(self) -> str:
        """Имя используемой модели"""
        ...
    
    @property
    def confidence_threshold(self) -> float:
        """Порог уверенности для детекции"""
        ...
    
    def set_confidence_threshold(self, threshold: float) -> None:
        """Установить порог уверенности (0.0 - 1.0)"""
        ...

    def set_filter_logos(self, enabled: bool) -> None:
        """Включить/выключить фильтрацию логотипов"""
        ...


class DetectionException(Exception):
    """Базовое исключение для ошибок детекции"""
    pass
