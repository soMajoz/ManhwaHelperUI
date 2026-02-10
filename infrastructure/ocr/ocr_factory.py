# -*- coding: utf-8 -*-
"""
OCR Factory
Фабрика для создания OCR провайдеров
Принцип: Factory Pattern - централизованное создание объектов
"""

from typing import List
from core.interfaces import IOCRProvider, OCRException
from .paddle_ocr_adapter import PaddleOCRAdapter


class OCRFactory:
    """
    Фабрика для создания OCR провайдеров.
    Следует Factory Pattern для инкапсуляции логики создания.
    """
    
    # Поддерживаемые типы провайдеров
    PROVIDER_TYPES = {
        'paddle': 'Paddle OCR (GPU optimized)',
        'easy': 'Easy OCR (Multi-language)',
        'manga': 'Manga OCR (Japanese specialized)',
    }
    
    @staticmethod
    def create(
        provider_type: str,
        lang: str = 'korean',
        use_gpu: bool = True
    ) -> IOCRProvider:
        """
        Создать OCR провайдер по типу
        
        Args:
            provider_type: Тип провайдера ('paddle', 'easy', 'manga')
            lang: Язык распознавания
            use_gpu: Использовать GPU
            
        Returns:
            Экземпляр IOCRProvider
            
        Raises:
            OCRException: Если тип провайдера не поддерживается
            
        Example:
            >>> ocr = OCRFactory.create('paddle', 'korean', use_gpu=True)
        """
        provider_type = provider_type.lower()
        
        if provider_type == 'paddle':
            return PaddleOCRAdapter(lang=lang, use_gpu=use_gpu)
        
        elif provider_type == 'easy':
            # TODO: Создать EasyOCRAdapter когда будет реализован
            raise OCRException(
                "EasyOCR adapter not implemented yet. "
                "Create infrastructure/ocr/easy_ocr_adapter.py"
            )
        
        elif provider_type == 'manga':
            # TODO: Создать MangaOCRAdapter когда будет реализован
            raise OCRException(
                "MangaOCR adapter not implemented yet. "
                "Create infrastructure/ocr/manga_ocr_adapter.py"
            )
        
        else:
            supported = ", ".join(OCRFactory.PROVIDER_TYPES.keys())
            raise OCRException(
                f"Unknown OCR provider type: '{provider_type}'. "
                f"Supported types: {supported}"
            )
    
    @staticmethod
    def create_multi(
        provider_types: List[str],
        lang: str = 'korean',
        use_gpu: bool = True
    ) -> List[IOCRProvider]:
        """
        Создать несколько OCR провайдеров для fallback
        
        Args:
            provider_types: Список типов провайдеров (по приоритету)
            lang: Язык
            use_gpu: GPU
            
        Returns:
            Список IOCRProvider (в порядке приоритета)
            
        Example:
            >>> providers = OCRFactory.create_multi(['paddle', 'easy'], 'korean')
            >>> ocr_service = OCRService(providers=providers)
        """
        providers = []
        
        for ptype in provider_types:
            try:
                provider = OCRFactory.create(ptype, lang, use_gpu)
                providers.append(provider)
                print(f"[OCRFactory] Created: {ptype}")
            except OCRException as e:
                print(f"[OCRFactory] Skipped {ptype}: {e}")
        
        if not providers:
            raise OCRException("Failed to create any OCR providers")
        
        return providers
    
    @staticmethod
    def get_available_providers() -> List[str]:
        """
        Получить список доступных типов провайдеров
        
        Returns:
            Список ключей провайдеров
        """
        return list(OCRFactory.PROVIDER_TYPES.keys())
    
    @staticmethod
    def get_provider_info() -> dict:
        """
        Получить информацию о всех провайдерах
        
        Returns:
            Словарь {type: description}
        """
        return OCRFactory.PROVIDER_TYPES.copy()
