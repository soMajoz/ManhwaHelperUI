from dataclasses import dataclass

@dataclass
class BubbleData:
    id: int          # Уникальный ID для отслеживания в UI
    class_id: int    # ID класса (0 - speech, 1 - thought и т.д.)
    class_name: str  # Имя класса ('speech', 'scream')
    x: int           # Координата X (левый верхний угол)
    y: int           # Координата Y (левый верхний угол)
    w: int           # Ширина
    h: int           # Высота
    confidence: float # Уверенность модели
    text_content: str = "" # Задел на будущее (для OCR)

    @property
    def rect(self):
        """Возвращает кортеж для удобства отрисовки в Qt"""
        return (self.x, self.y, self.w, self.h)
