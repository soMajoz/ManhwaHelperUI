from PyQt6.QtGui import QColor

# Константы визуализации
HANDLE_SIZE = 12
SCREEN_HIT_MARGIN = 15

# Цвета классов
CLASS_COLORS = {
    0: QColor("#808080"), 1: QColor("#FF00FF"), 2: QColor("#800080"), 3: QColor("#00FFFF"),
    4: QColor("#FF4500"), 5: QColor("#FF0000"), 6: QColor("#FFA500"), 7: QColor("#008000"),
    8: QColor("#0000FF"), 9: QColor("#FFFF00")
}

# Названия классов
CLASS_NAMES = {
    0: 'background', 1: 'logo', 2: 'logo_end', 3: 'radio',
    4: 'screams', 5: 'speech', 6: 'speech_background',
    7: 'square', 8: 'system', 9: 'thought'
}
