from enum import Enum

class ToolMode(Enum):
    VIEW = 0
    EDIT = 1
    CREATE = 2
    SNIPER = 3  # Новый режим "Снайпер" для дообучения
