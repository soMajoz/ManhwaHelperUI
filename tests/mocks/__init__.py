# Mock implementations for testing
from .mock_detector import MockDetector
from .mock_ocr_provider import MockOCRProvider
from .mock_photoshop_bridge import MockPhotoshopBridge
from .mock_repository import MockBubbleRepository

__all__ = [
    'MockDetector',
    'MockOCRProvider',
    'MockPhotoshopBridge',
    'MockBubbleRepository',
]
