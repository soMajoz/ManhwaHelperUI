# -*- coding: utf-8 -*-
"""
Unit tests for OCRService.
"""

import numpy as np

from application.services import OCRService
from core.interfaces import OCRResult
from tests.mocks import MockOCRProvider


class TestOCRService:
    """Tests for OCRService."""

    def test_recognize_with_single_provider(self):
        mock_provider = MockOCRProvider(return_text="Hello World", confidence=0.9)
        service = OCRService(providers=[mock_provider])
        test_image = np.zeros((100, 100, 3), dtype=np.uint8)

        result = service.recognize(test_image)

        assert result.text == "Hello World"
        assert result.confidence == 0.9
        assert mock_provider.get_recognize_count() == 1

    def test_low_confidence_result_is_returned_without_fallback(self):
        provider1 = MockOCRProvider(return_text="Bad Result", confidence=0.3)
        provider2 = MockOCRProvider(return_text="Good Result", confidence=0.9)

        service = OCRService(providers=[provider1, provider2], min_confidence=0.5)
        test_image = np.zeros((100, 100, 3), dtype=np.uint8)

        result = service.recognize(test_image)

        assert result.text == "Bad Result"
        assert provider1.get_recognize_count() == 1
        assert provider2.get_recognize_count() == 0

    def test_set_language_all_providers(self):
        provider1 = MockOCRProvider()
        provider2 = MockOCRProvider()
        service = OCRService(providers=[provider1, provider2])

        service.set_language("korean")

        assert provider1.current_language == "korean"
        assert provider2.current_language == "korean"

    def test_cleanup_all_providers(self):
        provider1 = MockOCRProvider()
        provider2 = MockOCRProvider()
        service = OCRService(providers=[provider1, provider2])

        service.cleanup()

    def test_invalid_first_provider_result_is_returned_for_caller_filtering(self):
        provider1 = MockOCRProvider(return_text="", confidence=0.1)
        provider2 = MockOCRProvider(return_text="", confidence=0.2)
        service = OCRService(providers=[provider1, provider2], min_confidence=0.5)
        test_image = np.zeros((100, 100, 3), dtype=np.uint8)

        result = service.recognize(test_image)

        assert result.text == ""
        assert result.confidence == 0.1
        assert provider1.get_recognize_count() == 1
        assert provider2.get_recognize_count() == 0


if __name__ == "__main__":
    import pytest

    pytest.main([__file__, "-v"])
