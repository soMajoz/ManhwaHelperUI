# -*- coding: utf-8 -*-
"""
OCR Worker - Фоновое распознавание текста на всех bubbles
"""

import cv2
from PyQt6.QtCore import QThread, pyqtSignal


class OCRWorker(QThread):
    """
    Worker для OCR распознавания всех bubbles
    """
    # Signals
    finished = pyqtSignal()  # Завершено
    error = pyqtSignal(str)  # Ошибка
    progress = pyqtSignal(int, int, str)  # current, total, bubble_id
    bubble_ocr_done = pyqtSignal(object, str)  # bubble, recognized_text
    
    def __init__(self, ocr_service, bubbles: list, image_path: str, repository):
        super().__init__()
        self.ocr_service = ocr_service
        self.bubbles = bubbles
        self.image_path = image_path
        self.repository = repository
        self._is_cancelled = False
    
    def run(self):
        """Запуск OCR на всех bubbles"""
        try:
            if self._is_cancelled:
                return
            
            # Загрузить изображение
            full_img = cv2.imread(self.image_path)
            if full_img is None:
                self.error.emit(f"Failed to load image: {self.image_path}")
                return
            
            total = len(self.bubbles)
            
            # Обработать каждый bubble
            for i, bubble in enumerate(self.bubbles):
                if self._is_cancelled:
                    return
                
                self.progress.emit(i + 1, total, str(bubble.id))
                
                try:
                    # Вырезать область bubble
                    x, y, w, h = int(bubble.x), int(bubble.y), int(bubble.w), int(bubble.h)
                    
                    # Проверка границ
                    x = max(0, min(x, full_img.shape[1] - 1))
                    y = max(0, min(y, full_img.shape[0] - 1))
                    w = max(1, min(w, full_img.shape[1] - x))
                    h = max(1, min(h, full_img.shape[0] - y))
                    
                    roi = full_img[y:y+h, x:x+w]
                    
                    if roi.size == 0:
                        continue
                    
                    # Запустить OCR (только PaddleOCR)
                    result = self.ocr_service.recognize(roi)

                    # Нет текста или недействительная детекция — сохраняем для дообучения и удаляем бабл
                    no_text = not (result.text or "").strip()
                    invalid = getattr(result, 'invalid_detection', False)
                    if invalid or no_text or not result.is_valid():
                        try:
                            from utils.dataset_utils import get_dataset_saver
                            import os
                            saver = get_dataset_saver()
                            orig_name = os.path.splitext(os.path.basename(self.image_path))[0]
                            reason = "invalid_ocr" if invalid else "no_text"
                            saver.save_detection(full_img, bubble, orig_name, reason=reason)
                            print(f"[OCRWorker] Saved detection {bubble.id} to dataset (reason={reason})")
                        except Exception as e:
                            print(f"[OCRWorker] Failed to save detection: {e}")
                        self.repository.remove(bubble.id)
                        self.bubble_ocr_done.emit(bubble, '')
                        continue

                    if result.is_valid():
                        text = result.text
                        bubble.text_content = text
                        self.repository.update(bubble)
                        self.bubble_ocr_done.emit(bubble, text)
                
                except Exception as e:
                    print(f"[OCRWorker] Error processing bubble {bubble.id}: {e}")
                    continue
            
            if not self._is_cancelled:
                self.finished.emit()
        
        except Exception as e:
            if not self._is_cancelled:
                self.error.emit(str(e))
    
    def cancel(self):
        """Отменить операцию"""
        self._is_cancelled = True
