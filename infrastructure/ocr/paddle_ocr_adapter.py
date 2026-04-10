# -*- coding: utf-8 -*-
"""
Paddle OCR Adapter
Адаптирует существующий OCRHandler к интерфейсу IOCRProvider
Принцип: Adapter Pattern
"""

import os
import numpy as np
from utils.ocr import OCRHandler, DEBUG_PADDLEOCR
from core.interfaces import IOCRProvider, OCRResult, OCRException


class PaddleOCRAdapter:
    """
    Адаптер для OCRHandler, реализующий интерфейс IOCRProvider.
    Обертывает существующую реализацию Paddle OCR.
    """
    
    def __init__(self, lang: str = 'korean', use_gpu: bool = True, use_custom_detector: bool = True):
        """
        Args:
            lang: Язык распознавания
            use_gpu: Использовать GPU
            use_custom_detector: Использовать YOLO детектор (по умолчанию True)
        """
        try:
            self._ocr_handler = OCRHandler(lang=lang, use_gpu=use_gpu, use_custom_detector=use_custom_detector)
            self._current_lang = lang
            self._is_initialized = True
        except Exception as e:
            self._is_initialized = False
            raise OCRException(f"Failed to initialize Paddle OCR: {e}")
    
    def recognize(self, image: np.ndarray) -> OCRResult:
        """
        Распознать текст на изображении
        
        Args:
            image: Изображение в формате numpy array (BGR)
            
        Returns:
            OCRResult с распознанным текстом
        """
        if DEBUG_PADDLEOCR and image is not None:
            try:
                sh = image.shape
                print(f"[PaddleOCRAdapter][DEBUG] recognize: shape={sh}, dtype={getattr(image, 'dtype', None)}", flush=True)
            except Exception:
                pass
        if not self._is_initialized:
            raise OCRException("OCR Handler not initialized")
        
        try:
            text = self._ocr_handler.detect_text(image)
            if DEBUG_PADDLEOCR:
                print(f"[PaddleOCRAdapter][DEBUG] detect_text returned: type={type(text).__name__}, "
                      f"repr={repr(text)[:150] if text is not None else 'None'}", flush=True)
            
            if text is None:
                if DEBUG_PADDLEOCR:
                    print(f"[PaddleOCRAdapter][DEBUG] result: invalid_detection=True (text was None)", flush=True)
                return OCRResult(
                    text='',
                    confidence=0.0,
                    language=self._current_lang,
                    invalid_detection=True
                )
            
            if text and len(text.strip()) > 0:
                confidence = 0.9
            else:
                confidence = 0.0
                text = ''
            
            out = OCRResult(
                text=text,
                confidence=confidence,
                language=self._current_lang
            )
            if DEBUG_PADDLEOCR:
                print(f"[PaddleOCRAdapter][DEBUG] result: invalid_detection=False len(text)={len(text or '')} confidence={confidence}", flush=True)
            return out
        except Exception as e:
            error_msg = str(e) if e else "Unknown error"
            print(f"[PaddleOCRAdapter] Recognition error: {error_msg}", flush=True)
            import traceback
            traceback.print_exc()
            raise OCRException(f"Recognition failed: {error_msg}")
    
    def set_language(self, lang: str) -> None:
        """
        Установить язык распознавания
        
        Args:
            lang: Код языка ('korean', 'ch', 'en', 'ru', 'japan')
        """
        try:
            self._ocr_handler.change_language(lang)
            self._current_lang = lang
        except Exception as e:
            raise OCRException(f"Failed to change language: {e}")
    
    def cleanup(self) -> None:
        """Освободить ресурсы"""
        try:
            self._ocr_handler.cleanup()
        except Exception as e:
            print(f"[PaddleOCRAdapter] Cleanup warning: {e}")
    
    @property
    def current_language(self) -> str:
        """Текущий язык распознавания"""
        return self._current_lang
    
    @property
    def is_initialized(self) -> bool:
        """Инициализирован ли провайдер"""
        return self._is_initialized
