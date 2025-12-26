from PyQt6.QtCore import QThread, pyqtSignal
# pythoncom нужен для инициализации COM в новом потоке
import pythoncom
from utils.ps_bridge import PhotoshopClient


class ScanWorker(QThread):
    finished = pyqtSignal(str, list)
    error = pyqtSignal(str)

    def __init__(self, detector, temp_path):  # Убрали ps_client из аргументов
        super().__init__()
        # Детектор можно передавать, он thread-safe (обычно)
        self.detector = detector
        self.temp_path = temp_path

    def run(self):
        try:
            # 1. Инициализация COM для этого потока (ОБЯЗАТЕЛЬНО!)
            pythoncom.CoInitialize()

            # 2. Создаем клиент здесь, чтобы он принадлежал этому потоку
            ps = PhotoshopClient()

            print("Worker: Сохранение...")
            saved_path = ps.save_temp_view(self.temp_path)

            # 3. Детекция (SAHI)
            print("Worker: Детекция...")
            bubbles = self.detector.detect(saved_path)

            self.finished.emit(saved_path, bubbles)

        except Exception as e:
            self.error.emit(str(e))
        finally:
            # Желательно, но не обязательно для Python (он сам почистит)
            pythoncom.CoUninitialize()
