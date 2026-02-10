# -*- coding: utf-8 -*-
"""
Комплексная проверка всех настроек шрифтов и модификаторов текста в Photoshop
Тестируемые параметры:
1. Базовые: шрифт, размер, цвет, выравнивание
2. Типографика: anti-alias, hyphenation, leading
3. Эффекты: stroke, glow, gradient
"""

import sys
import os
# Добавляем корневой путь проекта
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
    anti_alias_method: str = "sharp"
    hyphenation: bool = False
    stroke: dict = None


def create_test_samples(client, group_name="FONT_TEST"):
    """Создает набор тестовых образцов с различными настройками"""
    
    tests = []
    
    # ============================================================
    # БЛОК 1: БАЗОВЫЕ НАСТРОЙКИ (Y: 50-250)
    # ============================================================
    
    # 1.1 Размеры шрифтов (12, 24, 48, 72)
    sizes = [12, 24, 48, 72]
    for i, size in enumerate(sizes):
        style = MockStyle(font_size=size, font_name="ArialMT")
        bubble = MockBubbleData(
            id=100+i, 
            x=50 + i*470, y=50, w=440, h=150,
            text_content=f"Size {size}pt\nАБВ абв 123"
        )
        tests.append((bubble, style, f"1.{i+1} Font Size {size}pt"))
    
    # 1.2 Выравнивание (left, center, right, justify)
    justifications = ["left", "center", "right", "justify"]
    just_names = ["Left", "Center", "Right", "Justify"]
    for i, (just, name) in enumerate(zip(justifications, just_names)):
        style = MockStyle(font_size=20, justification=just)
        bubble = MockBubbleData(
            id=200+i,
            x=50 + i*470, y=230, w=440, h=150,
            text_content=f"{name}\nLorem ipsum dolor sit amet consectetur adipiscing"
        )
        tests.append((bubble, style, f"1.{i+5} Justification {name}"))
    
    # ============================================================
    # БЛОК 2: АНТИ-АЛИАСИНГ (Y: 400-550)
    # ============================================================
    
    aa_methods = ["none", "sharp", "crisp", "strong", "smooth"]
    for i, aa in enumerate(aa_methods):
        style = MockStyle(font_size=36, anti_alias_method=aa)
        bubble = MockBubbleData(
            id=300+i,
            x=50 + (i%4)*470, y=400 + (i//4)*180, w=440, h=150,
            text_content=f"AA: {aa.upper()}\nАБВ абв Wxy"
        )
        tests.append((bubble, style, f"2.{i+1} AntiAlias {aa}"))
    
    # ============================================================
    # БЛОК 3: ЦВЕТА ТЕКСТА (Y: 600-750)
    # ============================================================
    
    colors = [
        ("#FF0000", "Red"),
        ("#00FF00", "Green"),
        ("#0000FF", "Blue"),
        ("#FFFF00", "Yellow"),
    ]
    for i, (color, name) in enumerate(colors):
        style = MockStyle(font_size=28, color_hex=color)
        bubble = MockBubbleData(
            id=400+i,
            x=50 + i*470, y=600, w=440, h=120,
            text_content=f"Color: {name}\n{color}"
        )
        tests.append((bubble, style, f"3.{i+1} Color {name}"))
    
    # ============================================================
    # БЛОК 4: STROKE (ОБВОДКА) (Y: 750-900)
    # ============================================================
    
    stroke_configs = [
        (3, "#FFFFFF", "White 3px"),
        (5, "#FF0000", "Red 5px"),
        (8, "#0000FF", "Blue 8px"),
        (10, "#FFFF00", "Yellow 10px"),
    ]
    for i, (width, color, desc) in enumerate(stroke_configs):
        style = MockStyle(font_size=32)
        bubble = MockBubbleData(
            id=500+i,
            x=50 + i*470, y=750, w=440, h=120,
            text_content=f"Stroke\n{desc}",
            text_color="#000000",
            stroke_enabled=True,
            stroke_color=color,
            stroke_width=width
        )
        tests.append((bubble, style, f"4.{i+1} Stroke {desc}"))
    
    # ============================================================
    # БЛОК 5: GLOW (СВЕЧЕНИЕ) (Y: 900-1050)
    # ============================================================
    
    glow_configs = [
        (10, 0, "#FFFF00", "Size 10, Spread 0"),
        (20, 10, "#FF00FF", "Size 20, Spread 10"),
        (30, 20, "#00FFFF", "Size 30, Spread 20"),
        (40, 30, "#FF8800", "Size 40, Spread 30"),
    ]
    for i, (size, spread, color, desc) in enumerate(glow_configs):
        style = MockStyle(font_size=28)
        bubble = MockBubbleData(
            id=600+i,
            x=50 + i*470, y=900, w=440, h=120,
            text_content=f"Glow\n{desc}",
            text_color="#000000",
            glow_enabled=True,
            glow_color=color,
            glow_size=size,
            glow_spread=spread
        )
        tests.append((bubble, style, f"5.{i+1} Glow {desc}"))
    
    # ============================================================
    # БЛОК 6: ГРАДИЕНТЫ (Y: 1050-1200) - Нижняя часть канваса
    # ============================================================
    
    gradient_configs = [
        (0, "#FF0000", "#0000FF", "0 deg Red-Blue"),
        (45, "#00FF00", "#FFFF00", "45 deg Green-Yellow"),
        (90, "#FF00FF", "#00FFFF", "90 deg Magenta-Cyan"),
        (180, "#FFA500", "#800080", "180 deg Orange-Purple"),
    ]
    for i, (angle, c1, c2, desc) in enumerate(gradient_configs):
        style = MockStyle(font_size=32)
        bubble = MockBubbleData(
            id=700+i,
            x=50 + i*470, y=1050, w=440, h=120,
            text_content=f"Gradient\n{desc}",
            gradient_enabled=True,
            gradient_color1=c1,
            gradient_color2=c2,
            gradient_angle=angle
        )
        tests.append((bubble, style, f"6.{i+1} Gradient {desc}"))
    
    # ============================================================
    # БЛОК 7: КОМБИНИРОВАННЫЕ ЭФФЕКТЫ (новая страница нужна, но попробуем справа)
    # ============================================================
    
    # 7.1 Stroke + Glow
    style = MockStyle(font_size=32)
    bubble = MockBubbleData(
        id=800,
        x=50, y=1200, w=440, h=150,
        text_content="Stroke+Glow\nCombo Test",
        text_color="#FFFFFF",
        stroke_enabled=True,
        stroke_color="#000000",
        stroke_width=4,
        glow_enabled=True,
        glow_color="#FFFF00",
        glow_size=20,
        glow_spread=10
    )
    tests.append((bubble, style, "7.1 Stroke+Glow"))
    
    # 7.2 Gradient + Stroke
    style = MockStyle(font_size=32)
    bubble = MockBubbleData(
        id=801,
        x=520, y=1200, w=440, h=150,
        text_content="Gradient+Stroke\nCombo Test",
        gradient_enabled=True,
        gradient_color1="#FF0000",
        gradient_color2="#FFFF00",
        gradient_angle=45,
        stroke_enabled=True,
        stroke_color="#000000",
        stroke_width=3
    )
    tests.append((bubble, style, "7.2 Gradient+Stroke"))
    
    # 7.3 Все вместе
    style = MockStyle(font_size=36)
    bubble = MockBubbleData(
        id=802,
        x=990, y=1200, w=440, h=150,
        text_content="ALL EFFECTS\nStroke+Glow+Grad",
        gradient_enabled=True,
        gradient_color1="#FF00FF",
        gradient_color2="#00FFFF",
        gradient_angle=90,
        stroke_enabled=True,
        stroke_color="#FFFFFF",
        stroke_width=5,
        glow_enabled=True,
        glow_color="#FFFF00",
        glow_size=25,
        glow_spread=15
    )
    tests.append((bubble, style, "7.3 All Effects"))
    
    # 7.4 Hyphenation Test (с переносами)
    style = MockStyle(font_size=20, hyphenation=True)
    bubble = MockBubbleData(
        id=803,
        x=1460, y=1200, w=440, h=150,
        text_content="Hyphenation Test: Supercalifragilisticexpialidocious extraordinary"
    )
    tests.append((bubble, style, "7.4 Hyphenation"))
    
    return tests


def run_comprehensive_test():
    """Запускает комплексную проверку всех параметров"""
    print("=" * 80)
    print("КОМПЛЕКСНАЯ ПРОВЕРКА НАСТРОЕК ШРИФТОВ И МОДИФИКАТОРОВ ТЕКСТА")
    print("=" * 80)
    
    # Подключение к Photoshop
    print("\n[1/4] Подключение к Photoshop...")
    client = PhotoshopClient()
    if not client._verify_connection():
        print("  [X] Не удалось подключиться к Photoshop!")
        print("  Убедитесь что Photoshop запущен!")
        return False
    print("  [OK] Подключено успешно")
    
    # Проверка открытого документа
    print("\n[2/4] Проверка документа...")
    doc_count = client.get_document_count()
    if doc_count == 0:
        print("  [X] Нет открытых документов!")
        print("  Откройте холст 1920x1080 в Photoshop")
        return False
    print(f"  [OK] Найдено документов: {doc_count}")
    
    # Создание группы для тестов
    print("\n[3/4] Создание тестовой группы...")
    group_name = "FONT_TEST_COMPREHENSIVE"
    client.create_export_group(group_name)
    print(f"  [OK] Группа '{group_name}' создана")
    
    # Генерация и применение тестовых образцов
    print("\n[4/4] Создание тестовых образцов...")
    tests = create_test_samples(client, group_name)
    
    total = len(tests)
    print(f"  Всего тестов: {total}")
    print()
    
    for idx, (bubble, style, description) in enumerate(tests, 1):
        print(f"  [{idx:2d}/{total}] {description}...", end=" ")
        try:
            client.create_text_layer(bubble, style, group_name)
            print("[OK]")
            time.sleep(0.1)  # Небольшая задержка для стабильности
        except Exception as e:
            print(f"[ERROR] {e}")
    
    print("\n" + "=" * 80)
    print("[SUCCESS] ПРОВЕРКА ЗАВЕРШЕНА!")
    print("=" * 80)
    print("\nВ Photoshop создана группа 'FONT_TEST_COMPREHENSIVE' с образцами:")
    print("\n  БЛОК 1: Размеры шрифтов (12, 24, 48, 72pt)")
    print("  БЛОК 2: Выравнивание (Left, Center, Right, Justify)")
    print("  БЛОК 3: Анти-алиасинг (None, Sharp, Crisp, Strong, Smooth)")
    print("  БЛОК 4: Цвета текста (Red, Green, Blue, Yellow)")
    print("  БЛОК 5: Обводка Stroke (различные размеры и цвета)")
    print("  БЛОК 6: Свечение Glow (различные размеры и spread)")
    print("  БЛОК 7: Градиенты (различные углы и цвета)")
    print("  БЛОК 8: Комбинированные эффекты")
    print("\nПроверьте визуально все образцы в Photoshop!")
    print("=" * 80)
    
    return True


if __name__ == "__main__":
    print("\n>>> Запуск комплексной проверки настроек шрифтов\n")
    success = run_comprehensive_test()
    
    if not success:
        print("\n! Проверьте:")
        print("  - Photoshop запущен?")
        print("  - Документ 1920x1080 открыт?")
    
    input("\nНажмите Enter для выхода...")
