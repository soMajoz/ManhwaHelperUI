# -*- coding: utf-8 -*-
"""
ARCHIVE: Старая точка входа (до рефакторинга v2).
Актуальный стартер: main_refactored_v2.py в корне проекта.
"""
import sys
import os
from PyQt6.QtWidgets import QApplication
import multiprocessing

# Добавляем корневую директорию в sys.path, чтобы импорты работали корректно
# Если запускаем не из корня
# Путь к проекту (utils, UI.canvas, UI.dialogs) и к архиву (UI_legacy)
_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _root)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from UI_legacy.main_window import MainWindow


def main():
    multiprocessing.freeze_support()
    # Лекарство от protobuf
    os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
