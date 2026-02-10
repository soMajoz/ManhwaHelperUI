# OCR infrastructure (REFACTORED)
from .paddle_ocr_adapter import PaddleOCRAdapter
from .ocr_factory import OCRFactory
from .lazy_ocr_provider import LazyOCRProvider

__all__ = [
    'PaddleOCRAdapter',
    'OCRFactory',
    'LazyOCRProvider',
]
