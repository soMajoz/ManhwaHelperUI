# -*- coding: utf-8 -*-
"""
OCR Worker - Фоновое распознавание текста на всех bubbles
"""

import cv2
from PyQt6.QtCore import QThread, pyqtSignal, QMutex, QMutexLocker

from utils.cv_utils import to_int_coord



class OCRWorker(QThread):
    """
    Worker для OCR распознавания всех bubbles

    ВАЖНО (thread-safety):
    - bubble_ocr_done эмитит (bubble_id: int, text: str) — НЕ объект BubbleData.
      Это исключает use-after-free при удалении бабла во время OCR (0xC0000005).
    - repository.remove() НЕ вызывается из этого потока.
      Если бабл нужно удалить (no_text / invalid), эмитится bubble_ocr_done(id, '')
      и главный поток сам принимает решение об удалении.
    """
    # Signals
    finished = pyqtSignal()          # Завершено
    error = pyqtSignal(str)          # Ошибка
    progress = pyqtSignal(int, int, str)       # current, total, bubble_id
    # FIX: передаём только (bubble_id: int, text: str) вместо (bubble_object, text)
    bubble_ocr_done = pyqtSignal(int, str)

    def __init__(self, ocr_service, bubbles: list, image_path: str, service_mutex: QMutex = None):
        # NOTE: repository параметр убран — мутация репозитория из фонового потока
        # не является потокобезопасной. Главный поток обрабатывает удаление сам.
        super().__init__()
        self.ocr_service = ocr_service
        self.service_mutex = service_mutex

        # Снимаем снэпшот данных (id + координаты) из BubbleData в простые структуры,
        # чтобы не держать ссылку на Qt-объекты через границу потоков.
        self._bubble_snapshots = [
            {
                'id': b.id,
                'x': to_int_coord(b.x),
                'y': to_int_coord(b.y),
                'w': to_int_coord(b.w),
                'h': to_int_coord(b.h),


                'class_id': int(getattr(b, 'class_id', 0)),
                'class_name': str(getattr(b, 'class_name', '')),
                'confidence': float(getattr(b, 'confidence', 0.0)),
            }
            for b in bubbles
        ]
        self.image_path = image_path
        self._is_cancelled = False
        # Ссылка на оригинальные объекты больше НЕ хранится — только снэпшот примитивов.

    def run(self):
        """Запуск OCR на всех bubbles"""
        try:
            if self._is_cancelled:
                return

            total = len(self._bubble_snapshots)
            self.progress.emit(0, total, "OCR: loading source image...")

            # Загрузить изображение
            full_img = cv2.imread(self.image_path)
            if full_img is None:
                self.error.emit(f"Failed to load image: {self.image_path}")
                return

            self.progress.emit(0, total, "OCR: image loaded, starting recognition...")

            for i, snap in enumerate(self._bubble_snapshots):
                if self._is_cancelled:
                    return

                bubble_id = snap['id']
                self.progress.emit(i + 1, total, f"OCR: bubble {bubble_id} - recognizing text...")

                try:
                    x, y, w, h = snap['x'], snap['y'], snap['w'], snap['h']

                    # Проверка границ
                    x = max(0, min(x, full_img.shape[1] - 1))
                    y = max(0, min(y, full_img.shape[0] - 1))
                    w = max(1, min(w, full_img.shape[1] - x))
                    h = max(1, min(h, full_img.shape[0] - y))

                    roi = full_img[y:y + h, x:x + w]

                    if roi.size == 0:
                        self.progress.emit(
                            i + 1,
                            total,
                            f"OCR: bubble {bubble_id} - empty crop, removing detection...",
                        )
                        self.bubble_ocr_done.emit(bubble_id, '')
                        continue

                    # Запустить OCR
                    result = None
                    if self.service_mutex:
                        while not self._is_cancelled:
                            if self.service_mutex.tryLock(100):
                                try:
                                    result = self.ocr_service.recognize(roi)
                                finally:
                                    self.service_mutex.unlock()
                                break
                    else:
                        result = self.ocr_service.recognize(roi)


                    no_text = not (result.text or "").strip()

                    invalid = getattr(result, 'invalid_detection', False)

                    if invalid or no_text or not result.is_valid():
                        self.progress.emit(
                            i + 1,
                            total,
                            f"OCR: bubble {bubble_id} - saving rejected detection...",
                        )
                        # Сохранение в dataset (чистый I/O, потокобезопасно)
                        try:
                            from utils.dataset_utils import get_dataset_saver
                            import os
                            # Создаём временный BubbleData-like объект только из снэпшота примитивов
                            class _SnapProxy:
                                pass
                            proxy = _SnapProxy()
                            proxy.id = bubble_id
                            proxy.x = x
                            proxy.y = y
                            proxy.w = w
                            proxy.h = h
                            proxy.class_id = snap['class_id']
                            proxy.class_name = snap['class_name']
                            proxy.confidence = snap['confidence']
                            saver = get_dataset_saver()
                            orig_name = os.path.splitext(os.path.basename(self.image_path))[0]
                            reason = "invalid_ocr" if invalid else "no_text"
                            saver.save_detection(full_img, proxy, orig_name, reason=reason)
                            print(f"[OCRWorker] Saved detection {bubble_id} to dataset (reason={reason})")
                        except Exception as e:
                            print(f"[OCRWorker] Failed to save detection: {e}")

                        self.progress.emit(
                            i + 1,
                            total,
                            f"OCR: bubble {bubble_id} - removing empty/invalid detection...",
                        )

                        # FIX: эмитим id + пустой текст; главный поток решает, удалять ли бабл
                        self.bubble_ocr_done.emit(bubble_id, '')
                        continue

                    if result.is_valid():
                        text = result.text
                        preview = (text or "").strip().replace("\n", " ")
                        if len(preview) > 28:
                            preview = preview[:28] + "..."
                        self.progress.emit(
                            i + 1,
                            total,
                            f"OCR: bubble {bubble_id} - text recognized: {preview or '(empty)'}",
                        )
                        # FIX: эмитим только примитивы (int + str), без ссылки на BubbleData
                        self.bubble_ocr_done.emit(bubble_id, text)

                except Exception as e:
                    print(f"[OCRWorker] Error processing bubble {bubble_id}: {e}")
                    continue

            if not self._is_cancelled:
                self.finished.emit()

        except Exception as e:
            if not self._is_cancelled:
                self.error.emit(str(e))

    def cancel(self):
        """Отменить операцию"""
        self._is_cancelled = True
