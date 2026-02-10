# -*- coding: utf-8 -*-
"""
OCR Provider Interface (Protocol)
Определяет контракт для всех OCR провайдеров (Paddle, Easy, Manga)
Принцип: Dependency Inversion (DIP) - зависимость от абстракции, а не от конкретных реализаций
"""

from typing import Protocol, runtime_checkable
from dataclasses import dataclass
import numpy as np


@dataclass
class OCRResult:
    """Результат распознавания текста"""
    text: str
    confidence: float
    language: str
    invalid_detection: bool = False  # True: детекция недействительна, удалить bubble
    
    def is_valid(self, min_confidence: float = 0.5) -> bool:
        """Проверка валидности результата"""
        if self.invalid_detection:
            return False
        return bool(self.text.strip()) and self.confidence >= min_confidence


@runtime_checkable
class IOCRProvider(Protocol):
    """
    Интерфейс для OCR провайдера.
    Все реализации OCR должны следовать этому контракту.
    """
    
    def recognize(self, image: np.ndarray) -> OCRResult:
        """
        Распознать текст на изображении
        
        Args:
            image: Изображение в формате numpy array (BGR)
            
        Returns:
            OCRResult с распознанным текстом
            
        Raises:
            OCRException: При ошибке распознавания
        """
        ...
    
    def set_language(self, lang: str) -> None:
        """
        Установить язык распознавания
        
        Args:
            lang: Код языка ('korean', 'ch', 'en', 'ru', 'japan')
        """
        ...
    
    def cleanup(self) -> None:
        """Освободить ресурсы (GPU память, модели)"""
        ...
    
    @property
    def current_language(self) -> str:
        """Текущий язык распознавания"""
        ...
    
    @property
    def is_initialized(self) -> bool:
        """Инициализирован ли провайдер"""
        ...


class OCRException(Exception):
    """Базовое исключение для ошибок OCR"""
    pass
