from enum import Enum

class ToolMode(Enum):
    VIEW = 0
    EDIT = 1
    CREATE = 2
    SNIPER = 3  # Новый режим "Снайпер" для дообучения


class AppMode(Enum):
    PS_CONNECTED = 0   # Стандартный режим: работа через мост Photoshop
    PSD_FOLDER   = 1   # Автономный режим: загрузка папки PSD-файлов
