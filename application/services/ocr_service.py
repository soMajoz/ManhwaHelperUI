# -*- coding: utf-8 -*-
"""
OCR Service (Application Layer)
Координирует распознавание текста с fallback механизмом
Принцип: Strategy Pattern + Composite Pattern для множественных провайдеров
"""

from typing import List, Optional
import numpy as np
from core.interfaces import IOCRProvider, OCRResult, OCRException


class OCRService:
    """
    Сервис для распознавания текста.
    Поддерживает несколько OCR провайдеров с fallback логикой.
    """
    
    def __init__(
        self,
        providers: List[IOCRProvider],
        min_confidence: float = 0.5
    ):
        """
        Args:
            providers: Список OCR провайдеров (по приоритету)
            min_confidence: Минимальная confidence для принятия результата
        """
        if not providers:
            raise ValueError("At least one OCR provider is required")
        
        self._providers = providers
        self._min_confidence = min_confidence
        self._current_provider_index = 0
    
    def recognize(self, image: np.ndarray) -> OCRResult:
        """
        Распознать текст (один провайдер — PaddleOCR).
        Возвращает результат как есть; при пустом/невалидном тексте вызывающий код
        удаляет бабл с сохранением для дообучения.
        """
        provider = self._providers[0]
        try:
            result = provider.recognize(image)
            if getattr(result, 'invalid_detection', False):
                print(f"[OCRService] Invalid detection, returning for removal")
            elif not result.is_valid(self._min_confidence):
                if not str(result.text or "").strip():
                    print(f"[OCRService] Found no text, returning for removal")
            return result
        except Exception as e:
            print(f"[OCRService] Provider failed: {e}")
            return OCRResult(text="", confidence=0.0, language=getattr(provider, "current_language", "unknown"))
    
    def recognize_batch(self, images: List[np.ndarray]) -> List[OCRResult]:
        """
        Распознать несколько изображений.
        """
        return [self.recognize(image) for image in images]
    
    def set_language(self, lang: str) -> None:
        """Установить язык для всех провайдеров"""
        for provider in self._providers:
            try:
                provider.set_language(lang)
            except Exception as e:
                print(f"[OCRService] Failed to set language for provider: {e}")
    
    def cleanup(self) -> None:
        """Освободить ресурсы всех провайдеров"""
        for provider in self._providers:
            try:
                provider.cleanup()
            except Exception as e:
                print(f"[OCRService] Cleanup error: {e}")
    
    @property
    def current_provider(self) -> IOCRProvider:
        """Получить текущий активный провайдер"""
        return self._providers[self._current_provider_index]
