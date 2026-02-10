# -*- coding: utf-8 -*-
"""
Продвинутая проверка всех типографских параметров текста в Photoshop
Проверяемые параметры:
1. Faux Bold / Faux Italic (псевдополужирный/псевдокурсивный)
2. Leading (интерлиньяж) - auto и custom
3. Tracking (трекинг/разрядка)
4. Horizontal/Vertical Scale (масштабирование)
5. Baseline Shift (смещение базовой линии)
6. Hyphenation (переносы)
7. Hanging Punctuation (висячая пунктуация)
8. Различные шрифты
9. Блочная структура (эффекты добавляются только если заданы)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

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
    stroke_color: str = "#FFFFFF"
    stroke_width: int = 3
    
    glow_enabled: bool = False
    glow_color: str = "#FFFF00"
    glow_size: int = 15
    glow_spread: int = 0
    
    gradient_enabled: bool = False
    gradient_color1: str = "#000000"
    gradient_color2: str = "#FFFFFF"
    gradient_angle: float = 90.0


@dataclass
class MockStyle:
    font_name: str = "ArialMT"
    font_size: int = 24
    color_hex: str = "#000000"
    justification: str = "center"
    
    # Типографика
    anti_alias_method: str = "sharp"
    hyphenation: bool = None
    hanging_punctuation: bool = None
    faux_bold: bool = None
    faux_italic: bool = None
    kerning: str = None
    tracking: int = None
    leading: float = None
    horizontal_scale: float = None
    vertical_scale: float = None
    baseline_shift: float = None
    
    stroke: dict = None


def create_typography_tests():
    """Создает тесты для всех типографских параметров"""
    tests = []
    
    # ============================================================
    # БЛОК 1: FAUX BOLD / FAUX ITALIC (Y: 50-350)
    # ============================================================
    
    # 1.1 Normal
    style = MockStyle(font_size=32)
    bubble = MockBubbleData(
        id=1000, x=50, y=50, w=440, h=100,
        text_content="Normal Text\nABCabc 123"
    )
    tests.append((bubble, style, "1.1 Normal (no faux)"))
    
    # 1.2 Faux Bold
    style = MockStyle(font_size=32, faux_bold=True)
    bubble = MockBubbleData(
        id=1001, x=520, y=50, w=440, h=100,
        text_content="Faux Bold\nABCabc 123"
    )
    tests.append((bubble, style, "1.2 Faux Bold"))
    
    # 1.3 Faux Italic
    style = MockStyle(font_size=32, faux_italic=True)
    bubble = MockBubbleData(
        id=1002, x=990, y=50, w=440, h=100,
        text_content="Faux Italic\nABCabc 123"
    )
    tests.append((bubble, style, "1.3 Faux Italic"))
    
    # 1.4 Faux Bold + Italic
    style = MockStyle(font_size=32, faux_bold=True, faux_italic=True)
    bubble = MockBubbleData(
        id=1003, x=1460, y=50, w=440, h=100,
        text_content="Bold + Italic\nABCabc 123"
    )
    tests.append((bubble, style, "1.4 Faux Bold+Italic"))
    
    # ============================================================
    # БЛОК 2: LEADING (Интерлиньяж) (Y: 170-370)
    # ============================================================
    
    # 2.1 Auto Leading
    style = MockStyle(font_size=28, leading=None)
    bubble = MockBubbleData(
        id=1010, x=50, y=170, w=440, h=180,
        text_content="Auto Leading\nLine 1\nLine 2\nLine 3"
    )
    tests.append((bubble, style, "2.1 Leading Auto"))
    
    # 2.2 Leading = 20
    style = MockStyle(font_size=28, leading=20)
    bubble = MockBubbleData(
        id=1011, x=520, y=170, w=440, h=180,
        text_content="Leading 20pt\nLine 1\nLine 2\nLine 3"
    )
    tests.append((bubble, style, "2.2 Leading 20pt"))
    
    # 2.3 Leading = 40
    style = MockStyle(font_size=28, leading=40)
    bubble = MockBubbleData(
        id=1012, x=990, y=170, w=440, h=180,
        text_content="Leading 40pt\nLine 1\nLine 2\nLine 3"
    )
    tests.append((bubble, style, "2.3 Leading 40pt"))
    
    # 2.4 Leading = 60
    style = MockStyle(font_size=28, leading=60)
    bubble = MockBubbleData(
        id=1013, x=1460, y=170, w=440, h=180,
        text_content="Leading 60pt\nLine 1\nLine 2\nLine 3"
    )
    tests.append((bubble, style, "2.4 Leading 60pt"))
    
    # ============================================================
    # БЛОК 3: TRACKING (Трекинг/Разрядка) (Y: 370-520)
    # ============================================================
    
    # 3.1 Tracking = 0 (normal)
    style = MockStyle(font_size=28, tracking=0)
    bubble = MockBubbleData(
        id=1020, x=50, y=370, w=440, h=120,
        text_content="Tracking 0\nNORMAL TEXT"
    )
    tests.append((bubble, style, "3.1 Tracking 0"))
    
    # 3.2 Tracking = -50 (сжатие)
    style = MockStyle(font_size=28, tracking=-50)
    bubble = MockBubbleData(
        id=1021, x=520, y=370, w=440, h=120,
        text_content="Tracking -50\nCOMPRESSED"
    )
    tests.append((bubble, style, "3.2 Tracking -50"))
    
    # 3.3 Tracking = 100 (разрядка)
    style = MockStyle(font_size=28, tracking=100)
    bubble = MockBubbleData(
        id=1022, x=990, y=370, w=440, h=120,
        text_content="Tracking 100\nEXPANDED"
    )
    tests.append((bubble, style, "3.3 Tracking +100"))
    
    # 3.4 Tracking = 300 (сильная разрядка)
    style = MockStyle(font_size=28, tracking=300)
    bubble = MockBubbleData(
        id=1023, x=1460, y=370, w=440, h=120,
        text_content="Tracking 300\nVERY WIDE"
    )
    tests.append((bubble, style, "3.4 Tracking +300"))
    
    # ============================================================
    # БЛОК 4: HORIZONTAL SCALE (Масштаб по горизонтали) (Y: 510-660)
    # ============================================================
    
    # 4.1 H-Scale = 50% (узкий)
    style = MockStyle(font_size=32, horizontal_scale=50)
    bubble = MockBubbleData(
        id=1030, x=50, y=510, w=440, h=120,
        text_content="H-Scale 50%\nNARROW"
    )
    tests.append((bubble, style, "4.1 H-Scale 50%"))
    
    # 4.2 H-Scale = 100% (normal)
    style = MockStyle(font_size=32, horizontal_scale=100)
    bubble = MockBubbleData(
        id=1031, x=520, y=510, w=440, h=120,
        text_content="H-Scale 100%\nNORMAL"
    )
    tests.append((bubble, style, "4.2 H-Scale 100%"))
    
    # 4.3 H-Scale = 150% (широкий)
    style = MockStyle(font_size=32, horizontal_scale=150)
    bubble = MockBubbleData(
        id=1032, x=990, y=510, w=440, h=120,
        text_content="H-Scale 150%\nWIDE"
    )
    tests.append((bubble, style, "4.3 H-Scale 150%"))
    
    # 4.4 H-Scale = 200% (очень широкий)
    style = MockStyle(font_size=32, horizontal_scale=200)
    bubble = MockBubbleData(
        id=1033, x=1460, y=510, w=440, h=120,
        text_content="H-Scale 200%\nEXTRA"
    )
    tests.append((bubble, style, "4.4 H-Scale 200%"))
    
    # ============================================================
    # БЛОК 5: VERTICAL SCALE (Масштаб по вертикали) (Y: 650-800)
    # ============================================================
    
    # 5.1 V-Scale = 50% (низкий)
    style = MockStyle(font_size=32, vertical_scale=50)
    bubble = MockBubbleData(
        id=1040, x=50, y=650, w=440, h=120,
        text_content="V-Scale 50%\nSHORT"
    )
    tests.append((bubble, style, "5.1 V-Scale 50%"))
    
    # 5.2 V-Scale = 100% (normal)
    style = MockStyle(font_size=32, vertical_scale=100)
    bubble = MockBubbleData(
        id=1041, x=520, y=650, w=440, h=120,
        text_content="V-Scale 100%\nNORMAL"
    )
    tests.append((bubble, style, "5.2 V-Scale 100%"))
    
    # 5.3 V-Scale = 150% (высокий)
    style = MockStyle(font_size=32, vertical_scale=150)
    bubble = MockBubbleData(
        id=1042, x=990, y=650, w=440, h=120,
        text_content="V-Scale 150%\nTALL"
    )
    tests.append((bubble, style, "5.3 V-Scale 150%"))
    
    # 5.4 V-Scale = 200% (очень высокий)
    style = MockStyle(font_size=32, vertical_scale=200)
    bubble = MockBubbleData(
        id=1043, x=1460, y=650, w=440, h=120,
        text_content="V-Scale 200%\nEXTRA"
    )
    tests.append((bubble, style, "5.4 V-Scale 200%"))
    
    # ============================================================
    # БЛОК 6: BASELINE SHIFT (Смещение базовой линии) (Y: 790-940)
    # ============================================================
    
    # 6.1 Baseline = -10 (вниз)
    style = MockStyle(font_size=32, baseline_shift=-10)
    bubble = MockBubbleData(
        id=1050, x=50, y=790, w=440, h=120,
        text_content="Baseline -10\nDOWN"
    )
    tests.append((bubble, style, "6.1 Baseline -10"))
    
    # 6.2 Baseline = 0 (normal)
    style = MockStyle(font_size=32, baseline_shift=0)
    bubble = MockBubbleData(
        id=1051, x=520, y=790, w=440, h=120,
        text_content="Baseline 0\nNORMAL"
    )
    tests.append((bubble, style, "6.2 Baseline 0"))
    
    # 6.3 Baseline = 10 (вверх)
    style = MockStyle(font_size=32, baseline_shift=10)
    bubble = MockBubbleData(
        id=1052, x=990, y=790, w=440, h=120,
        text_content="Baseline +10\nUP"
    )
    tests.append((bubble, style, "6.3 Baseline +10"))
    
    # 6.4 Baseline = 20 (сильно вверх)
    style = MockStyle(font_size=32, baseline_shift=20)
    bubble = MockBubbleData(
        id=1053, x=1460, y=790, w=440, h=120,
        text_content="Baseline +20\nHIGH"
    )
    tests.append((bubble, style, "6.4 Baseline +20"))
    
    # ============================================================
    # БЛОК 7: HYPHENATION & HANGING PUNCTUATION (Y: 930-1080)
    # ============================================================
    
    # 7.1 No Hyphenation
    style = MockStyle(font_size=20, hyphenation=False)
    bubble = MockBubbleData(
        id=1060, x=50, y=930, w=440, h=120,
        text_content="No Hyphenation: Supercalifragilisticexpialidocious extraordinary"
    )
    tests.append((bubble, style, "7.1 No Hyphenation"))
    
    # 7.2 With Hyphenation
    style = MockStyle(font_size=20, hyphenation=True)
    bubble = MockBubbleData(
        id=1061, x=520, y=930, w=440, h=120,
        text_content="With Hyphenation: Supercalifragilisticexpialidocious extraordinary"
    )
    tests.append((bubble, style, "7.2 With Hyphenation"))
    
    # 7.3 Hanging Punct OFF
    style = MockStyle(font_size=24, hanging_punctuation=False)
    bubble = MockBubbleData(
        id=1062, x=990, y=930, w=440, h=120,
        text_content='"Quotes"\n\'Apostrophe\'\n-Dash-'
    )
    tests.append((bubble, style, "7.3 Hanging Punct OFF"))
    
    # 7.4 Hanging Punct ON
    style = MockStyle(font_size=24, hanging_punctuation=True)
    bubble = MockBubbleData(
        id=1063, x=1460, y=930, w=440, h=120,
        text_content='"Quotes"\n\'Apostrophe\'\n-Dash-'
    )
    tests.append((bubble, style, "7.4 Hanging Punct ON"))
    
    # ============================================================
    # БЛОК 8: РАЗНЫЕ ШРИФТЫ (Y: 1070)
    # ============================================================
    
    fonts_to_test = [
        ("ArialMT", "Arial"),
        ("TimesNewRomanPSMT", "Times"),
        ("CourierNewPSMT", "Courier"),
        ("Verdana", "Verdana"),
    ]
    
    for i, (font_name, display_name) in enumerate(fonts_to_test):
        style = MockStyle(font_name=font_name, font_size=28)
        bubble = MockBubbleData(
            id=1070+i,
            x=50 + i*470, y=1070, w=440, h=100,
            text_content=f"{display_name}\nABCabc 123"
        )
        tests.append((bubble, style, f"8.{i+1} Font {display_name}"))
    
    # ============================================================
    # БЛОК 9: БЛОЧНАЯ СТРУКТУРА - БЕЗ ЭФФЕКТОВ (Y: 1190)
    # ============================================================
    
    # 9.1 Только текст (без эффектов)
    style = MockStyle(font_size=32)
    bubble = MockBubbleData(
        id=1080, x=50, y=1190, w=440, h=100,
        text_content="NO EFFECTS\nClean Text"
    )
    bubble.stroke_enabled = False
    bubble.glow_enabled = False
    bubble.gradient_enabled = False
    tests.append((bubble, style, "9.1 NO Effects (Block Test)"))
    
    # 9.2 Только Stroke
    style = MockStyle(font_size=32)
    bubble = MockBubbleData(
        id=1081, x=520, y=1190, w=440, h=100,
        text_content="STROKE ONLY\nNo Glow/Grad",
        stroke_enabled=True,
        stroke_color="#FF0000",
        stroke_width=4
    )
    bubble.glow_enabled = False
    bubble.gradient_enabled = False
    tests.append((bubble, style, "9.2 Stroke ONLY"))
    
    # 9.3 Только Glow
    style = MockStyle(font_size=32)
    bubble = MockBubbleData(
        id=1082, x=990, y=1190, w=440, h=100,
        text_content="GLOW ONLY\nNo Stroke/Grad",
        glow_enabled=True,
        glow_color="#FFFF00",
        glow_size=20
    )
    bubble.stroke_enabled = False
    bubble.gradient_enabled = False
    tests.append((bubble, style, "9.3 Glow ONLY"))
    
    # 9.4 Только Gradient
    style = MockStyle(font_size=32)
    bubble = MockBubbleData(
        id=1083, x=1460, y=1190, w=440, h=100,
        text_content="GRADIENT ONLY\nNo Stroke/Glow",
        gradient_enabled=True,
        gradient_color1="#FF00FF",
        gradient_color2="#00FFFF",
        gradient_angle=90
    )
    bubble.stroke_enabled = False
    bubble.glow_enabled = False
    tests.append((bubble, style, "9.4 Gradient ONLY"))
    
    return tests


def run_advanced_typography_test():
    """Запускает продвинутую проверку типографики"""
    print("=" * 80)
    print("ПРОДВИНУТАЯ ПРОВЕРКА ТИПОГРАФСКИХ ПАРАМЕТРОВ")
    print("=" * 80)
    
    # Подключение
    print("\n[1/4] Подключение к Photoshop...")
    client = PhotoshopClient()
    if not client._verify_connection():
        print("  [X] Не удалось подключиться к Photoshop!")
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
    group_name = "TYPOGRAPHY_ADVANCED"
    client.create_export_group(group_name)
    print(f"  [OK] Группа '{group_name}' создана")
    
    # Генерация тестов
    print("\n[4/4] Создание тестовых образцов...")
    tests = create_typography_tests()
    
    total = len(tests)
    print(f"  Всего тестов: {total}")
    print()
    
    for idx, (bubble, style, description) in enumerate(tests, 1):
        print(f"  [{idx:2d}/{total}] {description}...", end=" ")
        try:
            client.create_text_layer(bubble, style, group_name)
            print("[OK]")
            time.sleep(0.15)
        except Exception as e:
            print(f"[ERROR] {e}")
    
    print("\n" + "=" * 80)
    print("[SUCCESS] ПРОВЕРКА ЗАВЕРШЕНА!")
    print("=" * 80)
    print("\nВ Photoshop создана группа 'TYPOGRAPHY_ADVANCED' с образцами:")
    print("\n  БЛОК 1: Faux Bold / Faux Italic")
    print("  БЛОК 2: Leading (интерлиньяж)")
    print("  БЛОК 3: Tracking (трекинг/разрядка)")
    print("  БЛОК 4: Horizontal Scale (масштаб по горизонтали)")
    print("  БЛОК 5: Vertical Scale (масштаб по вертикали)")
    print("  БЛОК 6: Baseline Shift (смещение базовой линии)")
    print("  БЛОК 7: Hyphenation & Hanging Punctuation")
    print("  БЛОК 8: Различные шрифты (Arial, Times, Courier, Verdana)")
    print("  БЛОК 9: Блочная структура (проверка что эффекты не добавляются)")
    print("\nПроверьте все образцы в Photoshop!")
    print("=" * 80)
    
    return True


if __name__ == "__main__":
    print("\n>>> Запуск продвинутой проверки типографики\n")
    success = run_advanced_typography_test()
    
    if not success:
        print("\n! Проверьте:")
        print("  - Photoshop запущен?")
        print("  - Документ 1920x1080 открыт?")
    
    input("\nНажмите Enter для выхода...")
