# -*- coding: utf-8 -*-
"""
Проверка интерлиньяжа и всех параметров градиента
Параметры градиента:
1. angle - Угол
2. blend_mode - Режим наложения
3. opacity - Непрозрачность
4. reverse - Инверсия (переворот цветов)
5. align - Выровнять по слою
6. scale - Масштаб
7. type - Способ (linear, radial, angle, reflected, diamond)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
from dataclasses import dataclass, field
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
    stroke_color: str = "#FFFFFF"
    stroke_width: int = 3
    
    glow_enabled: bool = False
    glow_color: str = "#FFFF00"
    glow_size: int = 15
    glow_spread: int = 0
    
    gradient_enabled: bool = False
    gradient_color1: str = "#FF0000"
    gradient_color2: str = "#0000FF"
    gradient_angle: float = 90.0
    gradient_blend_mode: str = "normal"
    gradient_opacity: float = 100.0
    gradient_reverse: bool = False
    gradient_align: bool = True
    gradient_scale: float = 100.0
    gradient_type: str = "linear"


@dataclass
class MockStyle:
    font_name: str = "ArialMT"
    font_size: int = 28
    color_hex: str = "#FFFFFF"
    justification: str = "center"
    anti_alias_method: str = "sharp"
    
    # Типографика
    leading: float = None
    
    stroke: dict = None


def create_tests():
    """Создает тесты для градиентов и интерлиньяжа"""
    tests = []
    
    # ============================================================
    # БЛОК 1: ИНТЕРЛИНЬЯЖ (Y: 50-300)
    # ============================================================
    
    # 1.1 Auto Leading (по умолчанию, не задан)
    style = MockStyle(font_size=24, leading=None)
    bubble = MockBubbleData(
        id=2000, x=50, y=50, w=400, h=200,
        text_content="AUTO LEADING\n(not set)\nLine 1\nLine 2\nLine 3\nLine 4"
    )
    tests.append((bubble, style, "1.1 Leading AUTO (default)"))
    
    # 1.2 Leading 15pt (очень плотно)
    style = MockStyle(font_size=24, leading=15)
    bubble = MockBubbleData(
        id=2001, x=470, y=50, w=400, h=200,
        text_content="LEADING 15pt\n(tight)\nLine 1\nLine 2\nLine 3\nLine 4"
    )
    tests.append((bubble, style, "1.2 Leading 15pt"))
    
    # 1.3 Leading 30pt (нормально)
    style = MockStyle(font_size=24, leading=30)
    bubble = MockBubbleData(
        id=2002, x=890, y=50, w=400, h=200,
        text_content="LEADING 30pt\n(normal)\nLine 1\nLine 2\nLine 3\nLine 4"
    )
    tests.append((bubble, style, "1.3 Leading 30pt"))
    
    # 1.4 Leading 50pt (разреженно)
    style = MockStyle(font_size=24, leading=50)
    bubble = MockBubbleData(
        id=2003, x=1310, y=50, w=400, h=200,
        text_content="LEADING 50pt\n(loose)\nLine 1\nLine 2\nLine 3\nLine 4"
    )
    tests.append((bubble, style, "1.4 Leading 50pt"))
    
    # ============================================================
    # БЛОК 2: ГРАДИЕНТ - ТИПЫ (Y: 270-420)
    # ============================================================
    
    grad_types = [
        ("linear", "Linear"),
        ("radial", "Radial"),
        ("angle", "Angle"),
        ("reflected", "Reflected"),
        ("diamond", "Diamond"),
    ]
    
    for i, (gtype, gname) in enumerate(grad_types):
        style = MockStyle(font_size=32, color_hex="#FFFFFF")
        bubble = MockBubbleData(
            id=2010+i,
            x=50 + (i%4)*470, y=270 + (i//4)*170, w=440, h=140,
            text_content=f"TYPE\n{gname}",
            gradient_enabled=True,
            gradient_color1="#FF0000",
            gradient_color2="#0000FF",
            gradient_angle=90,
            gradient_type=gtype
        )
        tests.append((bubble, style, f"2.{i+1} Type {gname}"))
    
    # ============================================================
    # БЛОК 3: ГРАДИЕНТ - РЕЖИМЫ НАЛОЖЕНИЯ (Y: 460-760)
    # ============================================================
    
    blend_modes = [
        ("normal", "Normal"),
        ("multiply", "Multiply"),
        ("screen", "Screen"),
        ("overlay", "Overlay"),
        ("softlight", "Soft Light"),
        ("hardlight", "Hard Light"),
        ("colordodge", "Color Dodge"),
        ("colorburn", "Color Burn"),
        ("darken", "Darken"),
        ("lighten", "Lighten"),
        ("difference", "Difference"),
        ("exclusion", "Exclusion"),
    ]
    
    for i, (bmode, bname) in enumerate(blend_modes):
        style = MockStyle(font_size=28, color_hex="#FFFFFF")
        bubble = MockBubbleData(
            id=2020+i,
            x=50 + (i%4)*470, y=460 + (i//4)*110, w=440, h=90,
            text_content=f"BLEND\n{bname}",
            gradient_enabled=True,
            gradient_color1="#FF00FF",
            gradient_color2="#00FFFF",
            gradient_angle=45,
            gradient_blend_mode=bmode
        )
        tests.append((bubble, style, f"3.{i+1} Blend {bname}"))
    
    # ============================================================
    # БЛОК 4: ГРАДИЕНТ - НЕПРОЗРАЧНОСТЬ (Y: 800-950)
    # ============================================================
    
    opacities = [25, 50, 75, 100]
    for i, opacity in enumerate(opacities):
        style = MockStyle(font_size=32, color_hex="#FFFFFF")
        bubble = MockBubbleData(
            id=2040+i,
            x=50 + i*470, y=800, w=440, h=120,
            text_content=f"OPACITY\n{opacity}%",
            gradient_enabled=True,
            gradient_color1="#FF0000",
            gradient_color2="#FFFF00",
            gradient_angle=90,
            gradient_opacity=opacity
        )
        tests.append((bubble, style, f"4.{i+1} Opacity {opacity}%"))
    
    # ============================================================
    # БЛОК 5: ГРАДИЕНТ - МАСШТАБ (Y: 940-1090)
    # ============================================================
    
    scales = [50, 100, 150, 200]
    for i, scale in enumerate(scales):
        style = MockStyle(font_size=32, color_hex="#FFFFFF")
        bubble = MockBubbleData(
            id=2050+i,
            x=50 + i*470, y=940, w=440, h=120,
            text_content=f"SCALE\n{scale}%",
            gradient_enabled=True,
            gradient_color1="#00FF00",
            gradient_color2="#0000FF",
            gradient_angle=90,
            gradient_type="radial",
            gradient_scale=scale
        )
        tests.append((bubble, style, f"5.{i+1} Scale {scale}%"))
    
    # ============================================================
    # БЛОК 6: ГРАДИЕНТ - УГЛЫ (Y: 1080-1230)
    # ============================================================
    
    angles = [0, 45, 90, 135, 180, 225, 270, 315]
    for i, angle in enumerate(angles):
        style = MockStyle(font_size=28, color_hex="#FFFFFF")
        bubble = MockBubbleData(
            id=2060+i,
            x=50 + (i%4)*470, y=1080 + (i//4)*110, w=440, h=90,
            text_content=f"ANGLE\n{angle} deg",
            gradient_enabled=True,
            gradient_color1="#FF0000",
            gradient_color2="#00FFFF",
            gradient_angle=angle
        )
        tests.append((bubble, style, f"6.{i+1} Angle {angle}°"))
    
    # ============================================================
    # БЛОК 7: ГРАДИЕНТ - ИНВЕРСИЯ И ВЫРАВНИВАНИЕ (Y: 1250-1350)
    # ============================================================
    
    # 7.1 Normal
    style = MockStyle(font_size=32, color_hex="#FFFFFF")
    bubble = MockBubbleData(
        id=2080, x=50, y=1250, w=440, h=120,
        text_content="NORMAL\nRed->Blue",
        gradient_enabled=True,
        gradient_color1="#FF0000",
        gradient_color2="#0000FF",
        gradient_angle=0,
        gradient_reverse=False
    )
    tests.append((bubble, style, "7.1 Normal (no reverse)"))
    
    # 7.2 Reversed
    style = MockStyle(font_size=32, color_hex="#FFFFFF")
    bubble = MockBubbleData(
        id=2081, x=520, y=1250, w=440, h=120,
        text_content="REVERSED\nBlue->Red",
        gradient_enabled=True,
        gradient_color1="#FF0000",
        gradient_color2="#0000FF",
        gradient_angle=0,
        gradient_reverse=True
    )
    tests.append((bubble, style, "7.2 Reversed"))
    
    # 7.3 Align True (default)
    style = MockStyle(font_size=32, color_hex="#FFFFFF")
    bubble = MockBubbleData(
        id=2082, x=990, y=1250, w=440, h=120,
        text_content="ALIGN\nTrue",
        gradient_enabled=True,
        gradient_color1="#00FF00",
        gradient_color2="#FF00FF",
        gradient_angle=45,
        gradient_align=True
    )
    tests.append((bubble, style, "7.3 Align True"))
    
    # 7.4 Align False
    style = MockStyle(font_size=32, color_hex="#FFFFFF")
    bubble = MockBubbleData(
        id=2083, x=1460, y=1250, w=440, h=120,
        text_content="ALIGN\nFalse",
        gradient_enabled=True,
        gradient_color1="#00FF00",
        gradient_color2="#FF00FF",
        gradient_angle=45,
        gradient_align=False
    )
    tests.append((bubble, style, "7.4 Align False"))
    
    return tests


def run_gradient_leading_test():
    """Запускает проверку градиентов и интерлиньяжа"""
    print("=" * 80)
    print("ПРОВЕРКА ГРАДИЕНТОВ И ИНТЕРЛИНЬЯЖА")
    print("=" * 80)
    
    # Подключение
    print("\n[1/4] Подключение к Photoshop...")
    client = PhotoshopClient()
    if not client._verify_connection():
        print("  [X] Не удалось подключиться!")
        return False
    print("  [OK] Подключено")
    
    # Проверка документа
    print("\n[2/4] Проверка документа...")
    doc_count = client.get_document_count()
    if doc_count == 0:
        print("  [X] Нет открытых документов!")
        return False
    print(f"  [OK] Документов: {doc_count}")
    
    # Создание группы
    print("\n[3/4] Создание тестовой группы...")
    group_name = "GRADIENT_LEADING_TEST"
    client.create_export_group(group_name)
    print(f"  [OK] Группа '{group_name}' создана")
    
    # Генерация тестов
    print("\n[4/4] Создание тестовых образцов...")
    tests = create_tests()
    
    total = len(tests)
    print(f"  Всего тестов: {total}")
    print()
    
    for idx, (bubble, style, description) in enumerate(tests, 1):
        print(f"  [{idx:2d}/{total}] {description}...", end=" ")
        try:
            client.create_text_layer(bubble, style, group_name)
            print("[OK]")
            time.sleep(0.1)
        except Exception as e:
            print(f"[ERROR] {e}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "=" * 80)
    print("[SUCCESS] ПРОВЕРКА ЗАВЕРШЕНА!")
    print("=" * 80)
    print("\nВ Photoshop создана группа 'GRADIENT_LEADING_TEST' с образцами:")
    print("\n  БЛОК 1: Интерлиньяж (Auto, 15pt, 30pt, 50pt)")
    print("  БЛОК 2: Типы градиентов (Linear, Radial, Angle, Reflected, Diamond)")
    print("  БЛОК 3: Режимы наложения (Normal, Multiply, Screen, Overlay, и др.)")
    print("  БЛОК 4: Непрозрачность (25%, 50%, 75%, 100%)")
    print("  БЛОК 5: Масштаб (50%, 100%, 150%, 200%)")
    print("  БЛОК 6: Углы (0°, 45°, 90°, 135°, 180°, 225°, 270°, 315°)")
    print("  БЛОК 7: Инверсия и выравнивание")
    print("\nПроверьте все образцы в Photoshop!")
    print("=" * 80)
    
    return True


if __name__ == "__main__":
    print("\n>>> Запуск проверки градиентов и интерлиньяжа\n")
    success = run_gradient_leading_test()
    
    if not success:
        print("\n! Проверьте:")
        print("  - Photoshop запущен?")
        print("  - Документ 1920x1080 открыт?")
    
    input("\nНажмите Enter для выхода...")
