# -*- coding: utf-8 -*-
"""
Detection Worker - Фоновая детекция YOLO
"""

from PyQt6.QtCore import QThread, pyqtSignal


class DetectionWorker(QThread):
    """
    Worker для детекции в фоновом потоке
    """
    # Signals
    finished = pyqtSignal(str, list)  # image_path, bubbles
    error = pyqtSignal(str)  # error_message
    progress = pyqtSignal(str)  # status_message
    
    def __init__(self, detection_service, image_path: str):
        super().__init__()
        self.detection_service = detection_service
        self.image_path = image_path
        self._is_cancelled = False
    
    def run(self):
        """Запуск детекции"""
        try:
            if self._is_cancelled:
                return
            
            self.progress.emit("Loading image...")
            
            if self._is_cancelled:
                return
            
            self.progress.emit("Running YOLO detection...")
            bubbles = self.detection_service.detect_and_store(self.image_path)
            
            if self._is_cancelled:
                return
            
            self.finished.emit(self.image_path, bubbles)
            
        except Exception as e:
            if not self._is_cancelled:
                self.error.emit(str(e))
    
    def cancel(self):
        """Отменить операцию"""
        self._is_cancelled = True
