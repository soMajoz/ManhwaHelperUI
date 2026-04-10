# -*- coding: utf-8 -*-
"""
Language Change Worker - Фоновая смена языка OCR
"""

import time
from PyQt6.QtCore import QThread, pyqtSignal, QCoreApplication


class LanguageChangeWorker(QThread):
    """
    Worker для смены языка OCR (реинициализация модели PaddleOCR)
    """
    # Signals
    finished = pyqtSignal(str)  # language_code
    error = pyqtSignal(str)  # error_message
    progress = pyqtSignal(str)  # status_message
    
    def __init__(self, ocr_service, language_code: str):
        super().__init__()
        self.ocr_service = ocr_service
        self.language_code = language_code
        self._is_cancelled = False
    
    def run(self):
        """Смена языка OCR"""
        import threading
        print(f"[LanguageWorker] Running in thread: {threading.current_thread().name}")
        print(f"[LanguageWorker] Thread ID: {threading.get_ident()}")
        
        try:
            if self._is_cancelled:
                return
            
            self.progress.emit(f"Changing OCR language to {self.language_code}...")
            
            # Добавляем небольшую задержку для переключения контекста
            time.sleep(0.1)
            QCoreApplication.processEvents()
            
            print(f"[LanguageWorker] Starting language change...")
            self.progress.emit("Changing OCR language: reloading OCR model...")
            
            # Сменить язык (реинициализация модели)
            # Это блокирующая операция, но она должна быть в отдельном потоке
            self.ocr_service.set_language(self.language_code)
            
            print(f"[LanguageWorker] Language change completed")
            self.progress.emit(f"Changing OCR language: {self.language_code} ready")
            
            if self._is_cancelled:
                return
            
            self.finished.emit(self.language_code)
            
        except Exception as e:
            if not self._is_cancelled:
                print(f"[LanguageWorker] Error: {e}")
                self.error.emit(str(e))
    
    def cancel(self):
        """Отменить операцию"""
        self._is_cancelled = True
