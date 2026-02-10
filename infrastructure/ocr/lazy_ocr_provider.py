# -*- coding: utf-8 -*-
"""
Lazy OCR Provider - Отложенная инициализация OCR
Принцип: Proxy Pattern для ленивой загрузки тяжелых моделей
"""

from typing import Callable, Optional
import numpy as np
from core.interfaces import IOCRProvider, OCRResult, OCRException


class LazyOCRProvider(IOCRProvider):
    """
    Wrapper для отложенной инициализации OCR провайдера.
    Реальный провайдер создается только при первом вызове recognize().
    """
    
    def __init__(
        self,
        provider_factory: Callable[[], IOCRProvider],
        provider_name: str = "OCR"
    ):
        """
        Args:
            provider_factory: Фабрика для создания реального провайдера
            provider_name: Имя провайдера (для логов)
        """
        self._provider_factory = provider_factory
        self._provider_name = provider_name
        self._real_provider: Optional[IOCRProvider] = None
        self._is_initializing = False
    
    def _ensure_initialized(self) -> IOCRProvider:
        """Гарантировать что провайдер инициализирован"""
        if self._real_provider is None:
            if self._is_initializing:
                raise OCRException(f"Recursive initialization of {self._provider_name}")
            
            try:
                self._is_initializing = True
                print(f"[LazyOCR] Initializing {self._provider_name}... (this may take a few seconds)")
                self._real_provider = self._provider_factory()
                print(f"[LazyOCR] ✓ {self._provider_name} initialized successfully")
            except Exception as e:
                print(f"[LazyOCR] ✗ Failed to initialize {self._provider_name}: {e}")
                raise OCRException(f"Failed to initialize {self._provider_name}: {e}")
            finally:
                self._is_initializing = False
        
        return self._real_provider
    
    def recognize(self, image: np.ndarray) -> OCRResult:
        """Распознать текст (с ленивой инициализацией)"""
        provider = self._ensure_initialized()
        return provider.recognize(image)
    
    def set_language(self, lang: str) -> None:
        """Установить язык (с ленивой инициализацией)"""
        provider = self._ensure_initialized()
        provider.set_language(lang)
    
    def cleanup(self) -> None:
        """Освободить ресурсы"""
        if self._real_provider is not None:
            try:
                self._real_provider.cleanup()
            except Exception as e:
                print(f"[LazyOCR] Cleanup error: {e}")
            finally:
                self._real_provider = None
    
    @property
    def is_initialized(self) -> bool:
        """Проверка что провайдер уже инициализирован"""
        return self._real_provider is not None
