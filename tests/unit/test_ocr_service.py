# -*- coding: utf-8 -*-
"""
Unit тесты для OCRService
Демонстрирует fallback логику и Strategy Pattern
"""

import pytest
import numpy as np
from application.services import OCRService
from core.interfaces import OCRResult, OCRException
from tests.mocks import MockOCRProvider


class TestOCRService:
    """Тесты для OCRService"""
    
    def test_recognize_with_single_provider(self):
        """Тест распознавания с одним провайдером"""
        # Arrange
        mock_provider = MockOCRProvider(return_text="Hello World", confidence=0.9)
        service = OCRService(providers=[mock_provider])
        test_image = np.zeros((100, 100, 3), dtype=np.uint8)
        
        # Act
        result = service.recognize(test_image)
        
        # Assert
        assert result.text == "Hello World"
        assert result.confidence == 0.9
        assert mock_provider.get_recognize_count() == 1
    
    def test_fallback_to_second_provider(self):
        """Тест fallback на второй провайдер"""
        # Arrange
        # Первый провайдер возвращает низкий confidence
        provider1 = MockOCRProvider(return_text="Bad Result", confidence=0.3)
        # Второй провайдер - хороший результат
        provider2 = MockOCRProvider(return_text="Good Result", confidence=0.9)
        
        service = OCRService(providers=[provider1, provider2], min_confidence=0.5)
        test_image = np.zeros((100, 100, 3), dtype=np.uint8)
        
        # Act
        result = service.recognize(test_image)
        
        # Assert
        assert result.text == "Good Result"  # Должен использовать второй провайдер
        assert provider1.get_recognize_count() == 1
        assert provider2.get_recognize_count() == 1
    
    def test_set_language_all_providers(self):
        """Тест установки языка для всех провайдеров"""
        # Arrange
        provider1 = MockOCRProvider()
        provider2 = MockOCRProvider()
        service = OCRService(providers=[provider1, provider2])
        
        # Act
        service.set_language("korean")
        
        # Assert
        assert provider1.current_language == "korean"
        assert provider2.current_language == "korean"
    
    def test_cleanup_all_providers(self):
        """Тест cleanup всех провайдеров"""
        # Arrange
        provider1 = MockOCRProvider()
        provider2 = MockOCRProvider()
        service = OCRService(providers=[provider1, provider2])
        
        # Act
        service.cleanup()
        
        # Assert (в mock cleanup ничего не делает, но вызов не должен падать)
        assert True
    
    def test_all_providers_fail(self):
        """Тест когда все провайдеры возвращают плохие результаты"""
        # Arrange
        provider1 = MockOCRProvider(return_text="", confidence=0.1)
        provider2 = MockOCRProvider(return_text="", confidence=0.2)
        service = OCRService(providers=[provider1, provider2], min_confidence=0.5)
        test_image = np.zeros((100, 100, 3), dtype=np.uint8)
        
        # Act & Assert
        with pytest.raises(OCRException):
            service.recognize(test_image)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
