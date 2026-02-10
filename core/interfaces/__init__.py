# Core interfaces (Protocol classes for DIP)
from .ocr_interface import IOCRProvider, OCRResult, OCRException
from .photoshop_interface import IPhotoshopBridge, PhotoshopException
from .detector_interface import IDetector, DetectionException
from .repository_interface import IBubbleRepository, RepositoryException

__all__ = [
    'IOCRProvider',
    'OCRResult',
    'OCRException',
    'IPhotoshopBridge',
    'PhotoshopException',
    'IDetector',
    'DetectionException',
    'IBubbleRepository',
    'RepositoryException',
]
