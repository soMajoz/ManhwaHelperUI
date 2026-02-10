# UI_legacy/workers.py (ARCHIVE - старый ScanWorker, SmartPasteWorker)

from PyQt6.QtCore import QObject, pyqtSignal, QThread
import pythoncom
import os
import time

# Импортируем мост к Photoshop и новый валидатор
from utils.ps_bridge import PhotoshopClient
from utils.validation_engine import validation_engine


# =========================================================================
# WORKER 1: SCAN (Оставляем как было, он работает)
# =========================================================================
class ScanWorker(QThread):
    finished = pyqtSignal(str, list)
    error = pyqtSignal(str)

    def __init__(self, detector, temp_path):
        super().__init__()
        self.detector = detector
        self.temp_path = temp_path

    def run(self):
        print("[ScanWorker] STARTING THREAD...", flush=True)
        try:
            pythoncom.CoInitialize()
            print("[ScanWorker] COM Initialized", flush=True)

            ps = PhotoshopClient()
            print("[ScanWorker] Saving view from Photoshop...", flush=True)

            # Сохранение с проверкой сжатия (уже исправлено в PS Client)
            saved_path = ps.save_temp_view(self.temp_path)
            if not saved_path or not os.path.exists(saved_path):
                raise Exception("Не удалось сохранить изображение из Photoshop")

            print(f"[ScanWorker] Saved to: {saved_path}", flush=True)
            print("[ScanWorker] Starting Detection...", flush=True)

            bubbles = self.detector.detect(saved_path)

            print(f"[ScanWorker] Detection finished. Found {len(bubbles)} items.", flush=True)
            print(f"[ScanWorker] First item type check: {type(bubbles[0]) if bubbles else 'Empty list'}", flush=True)

            print("[ScanWorker] Emitting FINISHED signal...", flush=True)
            self.finished.emit(saved_path, bubbles)
            print("[ScanWorker] Signal emitted.", flush=True)

        except Exception as e:
            print(f"[ScanWorker] ERROR: {e}", flush=True)
            self.error.emit(str(e))
        finally:
            pythoncom.CoUninitialize()
            print("[ScanWorker] COM Uninitialized. Thread ending.", flush=True)


# =========================================================================
# WORKER 2: SMART PASTE (VECTOR LOCAL VERSION)
# =========================================================================
class SmartPasteWorker(QThread):
    """
    Воркер умной вставки (OCR <-> Сценарий).
    Использует локальный ValidationEngine (векторы) вместо Gemini API.
    Работает в QThread, чтобы не фризить UI при расчете embeddings.
    """
    match_found_batch = pyqtSignal(list)
    finished_custom = pyqtSignal(int)
    error = pyqtSignal(str)

    def __init__(self, bubbles, redakt_lines):
        super().__init__()
        # Принимаем объекты BubbleItem (из Canvas) или BubbleData
        self.bubbles = bubbles
        self.redakt_lines = redakt_lines

    def run(self):
        print("[SmartPasteWorker] Started Matching...", flush=True)
        try:
            # 1. Сортировка бабблов (сверху вниз, слева направо)
            sorted_bubbles = sorted(
                self.bubbles,
                key=lambda b: (
                    int((b.bubble_data.y if hasattr(b, 'bubble_data') else b.y) / 50),
                    (b.bubble_data.x if hasattr(b, 'bubble_data') else b.x)
                )
            )

            bubbles_payload = []
            for i, b in enumerate(sorted_bubbles):
                data = b.bubble_data if hasattr(b, 'bubble_data') else b
                txt = data.text_content
                if txt:
                    bubbles_payload.append({'id': data.id, 'ocr': txt})

            # 2. Подготовка сценария (Берем весь неиспользованный кусок)
            redakt_slice = []

            start_idx = 0
            for i in range(len(self.redakt_lines) - 1, -1, -1):
                if self.redakt_lines[i].get('used', False):
                    start_idx = i + 1
                    break

            window_size = len(bubbles_payload) + 20

            for i in range(start_idx, min(len(self.redakt_lines), start_idx + window_size)):
                line = self.redakt_lines[i]
                text = line['text'].strip()

                # Пропуск пустых строк
                if not text: continue

                # --- НОВЫЕ ФИЛЬТРЫ ---
                # 1. Пропускаем строки, начинающиеся с * (примечания, звуки и т.д.)
                if text.startswith('*'):
                    continue

                # 2. Пропускаем строки, состоящие только из цифр (номера страниц)
                if text.isdigit():
                    continue
                # ---------------------

                redakt_slice.append({'index': i, 'text': text})

            if not bubbles_payload or not redakt_slice:
                print("[SmartPasteWorker] No data to match.", flush=True)
                self.finished_custom.emit(0)
                return

            # 3. ЗАПУСК ВЕКТОРНОГО ВЫРАВНИВАНИЯ
            matches = validation_engine.validator.align_sequences(bubbles_payload, redakt_slice)

            # 4. Формирование ответа для GUI
            gui_results = []
            for m in matches:
                if m['score'] < 0.25: continue

                r_idx = m['redakt_index']
                # Исправлено обращение по индексу (как мы обсуждали ранее)
                full_text = self.redakt_lines[r_idx]['text']

                gui_results.append({
                    'bubble_id': m['bubble_id'],
                    'redakt_index': r_idx,
                    'text': full_text
                })

            print(f"[SmartPasteWorker] Success. Matched {len(gui_results)} pairs.", flush=True)
            self.match_found_batch.emit(gui_results)
            self.finished_custom.emit(len(gui_results))

        except Exception as e:
            print(f"[SmartPasteWorker] CRITICAL ERROR: {e}", flush=True)
            import traceback
            traceback.print_exc()
            self.error.emit(str(e))
