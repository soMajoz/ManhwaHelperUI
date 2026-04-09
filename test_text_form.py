# -*- coding: utf-8 -*-
"""
Тестовый скрипт для проверки формовки текста.
Использует ocr_5839_1_input.png для тестовой детекции.
"""

import sys
import os

# Добавляем корень проекта в PYTHONPATH
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from typing import List
from shapely.geometry import Polygon
from utils.types_struct import BubbleData


def create_test_bubbles() -> List[BubbleData]:
    """Создаёт тестовые баблы с разными текстами."""
    bubbles = [
        BubbleData(
            id=1,
            class_name="speech",
            rect=[100, 100, 300, 200],  # x, y, w, h
            text="Привет! Это тестовый текст для проверки формовки.",
        ),
        BubbleData(
            id=2,
            class_name="speech",
            rect=[150, 350, 250, 180],
            text="Короткий текст",
        ),
        BubbleData(
            id=3,
            class_name="screams",
            rect=[50, 550, 400, 250],
            text="ОЧЕНЬ ДЛИННЫЙ ТЕКСТ КОТОРЫЙ ДОЛЖЕН ПОМЕСТИТЬСЯ В БАБЛ!!!",
        ),
    ]
    return bubbles


def test_font_registry():
    """Тест FontRegistry."""
    print("\n" + "="*60)
    print("[TEST] FontRegistry")
    print("="*60)
    
    try:
        from utils.font_registry import FontRegistry, init_font_registry
        
        # Инициализация
        count = init_font_registry()
        print(f"[OK] Loaded {count} fonts")
        
        # Проверка поиска
        registry = FontRegistry.instance()
        
        test_fonts = [
            "Arial",
            "ZudJuice",          # PostScript name
            "2v_CCWildWordsRoman",
            "v_BottleRocketBB",
            "Times New Roman",
        ]
        
        for name in test_fonts:
            path = registry.find(name, rescan_on_miss=False)
            if path:
                print(f"  [OK] '{name}' -> {os.path.basename(path)}")
            else:
                print(f"  [FAIL] '{name}' -> NOT FOUND")
        
        # Статистика
        stats = registry.get_stats()
        print(f"\nStats: {stats}")
        
    except Exception as e:
        print(f"[FAIL] Error: {e}")
        import traceback
        traceback.print_exc()


def test_shaper():
    """Тест AdvancedTextShaper."""
    print("\n" + "="*60)
    print("[TEST] AdvancedTextShaper")
    print("="*60)
    
    try:
        from utils.font_registry import get_font_path
        from core.typesetting.style import TypesetTextStyle
        from core.typesetting.shaper import AdvancedTextShaper
        
        # Ищем Arial
        font_path = get_font_path("Arial")
        if not font_path:
            print("[FAIL] Arial not found, skipping shaper test")
            return
        
        print(f"Using font: {font_path}")
        
        style = TypesetTextStyle(
            font_path=font_path,
            font_size_pt=24.0,
            justification="center",
        )
        
        shaper = AdvancedTextShaper(font_path, style, dpi=72.0)
        print("[OK] AdvancedTextShaper created")
        
        # Тест shaping
        text = "Hello World! Привет мир!"
        atoms, preprocessed, _, _ = shaper.shape_to_atoms(text)
        print(f"[OK] Shaped '{text}' -> {len(atoms)} atoms")
        
        for i, atom in enumerate(atoms[:5]):
            print(f"  Atom {i}: width={atom.advance_px:.1f}")
        
    except (RuntimeError, ImportError) as e:
        if "freetype-py" in str(e):
            print("[SKIP] freetype-py not installed. Install via: pip install freetype-py")
        else:
            print(f"[FAIL] Error: {e}")
            import traceback
            traceback.print_exc()
    except Exception as e:
        print(f"[FAIL] Error: {e}")
        import traceback
        traceback.print_exc()


def test_layout():
    """Тест ShapeTypesetter layout."""
    print("\n" + "="*60)
    print("[TEST] ShapeTypesetter Layout")
    print("="*60)
    
    try:
        from utils.font_registry import get_font_path
        from core.typesetting.style import TypesetTextStyle
        from core.typesetting.shaper import AdvancedTextShaper
        from core.typesetting.layout import ShapeTypesetter
        
        font_path = get_font_path("Arial")
        if not font_path:
            print("[FAIL] Arial not found")
            return
        
        # Создаём прямоугольный полигон 300x200
        poly = Polygon([(0, 0), (300, 0), (300, 200), (0, 200)])
        print(f"Polygon bounds: {poly.bounds}")
        
        style = TypesetTextStyle(
            font_path=font_path,
            font_size_pt=18.0,
            justification="center",
        )
        
        shaper = AdvancedTextShaper(font_path, style, dpi=72.0)
        
        text = "Это тестовый текст для проверки layout!"
        atoms, preprocessed, _, _ = shaper.shape_to_atoms(text)
        print(f"Shaped: {len(atoms)} atoms")
        
        typesetter = ShapeTypesetter(poly, style, dpi=72.0)
        em_px = 18.0 * (72.0 / 72.0)
        leading_px = style.effective_leading_px(em_px)
        
        placed_lines = typesetter.layout(
            atoms,
            preprocessed,
            start_baseline_y=leading_px * 0.5,
            justify="center",
        )
        
        print(f"[OK] Layout complete: {len(placed_lines)} lines")
        for i, line in enumerate(placed_lines):
            print(f"  Line {i}: {len(line.atoms)} atoms, y={line.baseline_y:.1f}")

    except (RuntimeError, ImportError) as e:
        if "freetype-py" in str(e):
            print("[SKIP] freetype-py not installed. Install via: pip install freetype-py")
        else:
            print(f"[FAIL] Error: {e}")
            import traceback
            traceback.print_exc()
    except Exception as e:
        print(f"[FAIL] Error: {e}")
        import traceback
        traceback.print_exc()


def test_fit_text_to_bubble():
    """Тест функции _fit_text_to_bubble."""
    print("\n" + "="*60)
    print("[TEST] _fit_text_to_bubble (auto font size)")
    print("="*60)
    
    try:
        # Mock sys.modules to avoid PyQt6 import error if possible?
        # No, too complex. Just catch import error.
        from application.services.text_form_service import _fit_text_to_bubble, _text_style_to_typeset
        from utils.font_registry import get_font_path
        
        font_path = get_font_path("Arial")
        if not font_path:
            print("[FAIL] Arial not found")
            return
        
        # Создаём овальный полигон (как speech bubble)
        import math
        cx, cy = 150, 100
        rx, ry = 150, 100
        points = [(cx + rx * math.cos(t), cy + ry * math.sin(t)) 
                  for t in [i * 2 * math.pi / 64 for i in range(64)]]
        poly = Polygon(points)
        print(f"Oval polygon area: {poly.area:.0f}")
        
        # Mock style object
        class MockStyle:
            font_size = 30.0
            font_name = "Arial"
            leading = None
            tracking = 0
            horizontal_scale = 100
            vertical_scale = 100
            justification = "center"
            faux_bold = False
            faux_italic = False
            all_caps = False
            small_caps = False
            ligatures = True
            contextual_alternates = False
        
        style = MockStyle()
        
        texts = [
            "Короткий",
            "Это средний текст для теста",
            "Это очень длинный текст который должен уместиться в овальный бабл и требует уменьшения размера шрифта!!!",
        ]
        
        for text in texts:
            computed_size, lines_count, success, placed, formatted_text = _fit_text_to_bubble(
                text=text,
                poly=poly,
                style=style,
                font_path=font_path,
                dpi=72.0,
                min_font_size=6.0,
                max_font_size=30.0,
            )
            print(f"\n  Text: '{text[:30]}...' ({len(text)} chars)")
            print(f"  Result: size={computed_size:.1f}pt, lines={lines_count}, success={success}")
            if formatted_text:
                 print(f"  Formatted text len: {len(formatted_text)}")
                 # print(f"  Formatted text: {repr(formatted_text)}")
        
    except ImportError as e:
        if "PyQt6" in str(e):
            print("[SKIP] PyQt6 not installed. Ensure you run this in the project virtual environment.")
        else:
            print(f"[FAIL] ImportError: {e}")
    except Exception as e:
        print(f"[FAIL] Error: {e}")
        import traceback
        traceback.print_exc()


def main():
    print("="*60)
    print("  TEXT FORM TEST SCRIPT")
    print(f"  Project: {PROJECT_ROOT}")
    print("="*60)
    
    # 1. FontRegistry
    test_font_registry()
    
    # 2. Shaper
    test_shaper()
    
    # 3. Layout
    test_layout()
    
    # 4. Fit text to bubble
    test_fit_text_to_bubble()
    
    print("\n" + "="*60)
    print("  TESTS COMPLETE")
    print("="*60)


if __name__ == "__main__":
    main()
