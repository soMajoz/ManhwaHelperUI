# -*- coding: utf-8 -*-
import sys
import os
from PyQt6.QtWidgets import QApplication
import multiprocessing

# Добавляем корневую директорию в sys.path, чтобы импорты работали корректно
# Если запускаем не из корня
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from UI.main_window import MainWindow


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