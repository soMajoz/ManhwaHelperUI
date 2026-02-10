# -*- coding: utf-8 -*-
"""
Mock OCR Provider для тестирования
Реализует интерфейс IOCRProvider без реального OCR
"""

import numpy as np
from core.interfaces import OCRResult


class MockOCRProvider:
    """Mock реализация IOCRProvider для unit тестов"""
    
    def __init__(self, return_text: str = "Mock Text", confidence: float = 0.9):
        """
        Args:
            return_text: Текст для возврата при recognize()
            confidence: Confidence score
        """
        self._return_text = return_text
        self._confidence = confidence
        self._current_lang = "mock_lang"
        self._is_initialized = True
        self._recognize_count = 0
    
    def recognize(self, image: np.ndarray) -> OCRResult:
        """Mock распознавание - возвращает предустановленный текст"""
        self._recognize_count += 1
        return OCRResult(
            text=self._return_text,
            confidence=self._confidence,
            language=self._current_lang
        )
    
    def set_language(self, lang: str) -> None:
        """Установить язык"""
        self._current_lang = lang
    
    def cleanup(self) -> None:
        """Cleanup - ничего не делает в mock"""
        pass
    
    @property
    def current_language(self) -> str:
        return self._current_lang
    
    @property
    def is_initialized(self) -> bool:
        return self._is_initialized
    
    # === TEST HELPERS ===
    
    def get_recognize_count(self) -> int:
        """Количество вызовов recognize()"""
        return self._recognize_count
    
    def set_return_text(self, text: str, confidence: float = 0.9) -> None:
        """Установить текст для возврата"""
        self._return_text = text
        self._confidence = confidence
