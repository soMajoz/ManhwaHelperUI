import time
from dataclasses import dataclass
from utils.ps_bridge import PhotoshopClient


@dataclass
class MockBubbleData:
    id: int
    x: int
    y: int
    w: int
    h: int
    text_content: str
    text_color: str = "#000000"

    stroke_enabled: bool = False
    stroke_color: str = "#FF0000"
    stroke_width: int = 5

    glow_enabled: bool = False
    glow_color: str = "#00FF00"
    glow_blur_radius: int = 15
    glow_spread: int = 0

    gradient_enabled: bool = False
    gradient_color1: str = "#000000"
    gradient_color2: str = "#FFFFFF"
    gradient_angle: float = 90.0  # Новое поле


class MockStyle:
    font_name = "ArialMT"
    font_size = 40
    color_hex = "#000000"
    justification = "center"
    stroke = None


def run_test():
    print("=== ЗАПУСК ТЕСТА УГЛОВ ГРАДИЕНТА ===")
    client = PhotoshopClient()
    if not client._verify_connection():
        print("PS not connected")
        return

    # Документ
    client._run_jsx("app.documents.add(1000, 600, 72, 'Angle_Test', NewDocumentMode.RGB);")
    time.sleep(1)
    group = client.create_export_group("TEST_ANGLES")

    # 1. Горизонтальный (0 градусов) - Красный в Синий
    b1 = MockBubbleData(1, 100, 100, 300, 150, "Angle 0 deg\n(Red->Blue)")
    b1.gradient_enabled = True
    b1.gradient_color1 = "#FF0000"
    b1.gradient_color2 = "#0000FF"
    b1.gradient_angle = 0.0
    client.create_text_layer(b1, MockStyle(), group)

    # 2. Вертикальный (-90 градусов) - Зеленый в Желтый
    b2 = MockBubbleData(2, 500, 100, 300, 150, "Angle -90 deg\n(Green->Yellow)")
    b2.gradient_enabled = True
    b2.gradient_color1 = "#00FF00"
    b2.gradient_color2 = "#FFFF00"
    b2.gradient_angle = -90.0
    client.create_text_layer(b2, MockStyle(), group)

    print("Готово. Проверьте углы градиентов.")


if __name__ == "__main__":
    run_test()
