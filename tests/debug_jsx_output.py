# -*- coding: utf-8 -*-
"""
Отладка JSX вывода - проверка что генерируется для градиента и интерлиньяжа
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataclasses import dataclass
from utils.ps_bridge import PhotoshopClient


@dataclass
class MockBubbleData:
    id: int = 1
    x: int = 100
    y: int = 100
    w: int = 400
    h: int = 200
    text_content: str = "Test\nLine 1\nLine 2"
    text_color: str = "#FFFFFF"
    
    stroke_enabled: bool = False
    stroke_color: str = "#FFFFFF"
    stroke_width: int = 3
    
    glow_enabled: bool = False
    glow_color: str = "#FFFF00"
    glow_size: int = 15
    glow_spread: int = 0
    
    gradient_enabled: bool = True
    gradient_color1: str = "#FF0000"
    gradient_color2: str = "#0000FF"
    gradient_angle: float = 90.0
    gradient_blend_mode: str = "multiply"  # Проверяем multiply
    gradient_opacity: float = 75.0  # Проверяем 75%
    gradient_reverse: bool = False
    gradient_align: bool = True
    gradient_scale: float = 150.0  # Проверяем 150%
    gradient_type: str = "radial"  # Проверяем radial


@dataclass
class MockStyle:
    font_name: str = "ArialMT"
    font_size: int = 28
    color_hex: str = "#FFFFFF"
    justification: str = "center"
    anti_alias_method: str = "sharp"
    leading: float = 40.0  # Проверяем явный leading


def test_jsx_generation():
    """Тестируем генерацию JSX"""
    print("=" * 80)
    print("ОТЛАДКА ГЕНЕРАЦИИ JSX")
    print("=" * 80)
    
    client = PhotoshopClient()
    bubble = MockBubbleData()
    style = MockStyle()
    
    # Подготовка данных как в реальном коде
    def s_get(attr, default=None):
        return getattr(style, attr, default)
    
    x, y = bubble.x, bubble.y
    w, h = bubble.w, bubble.h
    tc_r, tc_g, tc_b = client._hex_to_rgb(bubble.text_color)
    
    # Gradient
    has_grad = bubble.gradient_enabled
    gr1_r, gr1_g, gr1_b = client._hex_to_rgb(bubble.gradient_color1)
    gr2_r, gr2_g, gr2_b = client._hex_to_rgb(bubble.gradient_color2)
    gr_angle = bubble.gradient_angle
    gr_blend_mode = bubble.gradient_blend_mode
    gr_opacity = bubble.gradient_opacity
    gr_reverse = bubble.gradient_reverse
    gr_align = bubble.gradient_align
    gr_scale = bubble.gradient_scale
    gr_type = bubble.gradient_type
    
    # Typography
    typo_params = {
        'anti_alias': s_get("anti_alias_method", "sharp"),
        'leading': s_get("leading", None),
    }
    
    print("\n[1] Параметры градиента:")
    print(f"  gradient_blend_mode: {gr_blend_mode}")
    print(f"  gradient_opacity: {gr_opacity}")
    print(f"  gradient_scale: {gr_scale}")
    print(f"  gradient_type: {gr_type}")
    
    print("\n[2] Параметры типографики:")
    print(f"  leading: {typo_params.get('leading')}")
    
    # Генерируем JSX
    print("\n[3] Генерация JSX...")
    jsx = client._build_jsx_stringid(
        text=bubble.text_content,
        font=s_get("font_name", "ArialMT"),
        size=s_get("font_size", 28),
        just=s_get("justification", "center"),
        tc=(tc_r, tc_g, tc_b),
        rect=(x, y, w, h),
        group="TEST_GROUP",
        stroke=None,
        glow=None,
        grad=(has_grad, gr_angle, gr_blend_mode, gr_opacity, gr_reverse, gr_align, gr_scale, gr_type,
              gr1_r, gr1_g, gr1_b, gr2_r, gr2_g, gr2_b) if has_grad else None,
        typo=typo_params
    )
    
    print("\n[4] Сгенерированный JSX код:")
    print("=" * 80)
    print(jsx)
    print("=" * 80)
    
    # Ищем ключевые строки
    print("\n[5] Проверка ключевых параметров в JSX:")
    
    if "multiply" in jsx:
        print("  [OK] blend mode 'multiply' найден")
    else:
        print("  [ERROR] blend mode 'multiply' НЕ найден!")
        
    if "75" in jsx or "75.0" in jsx:
        print("  [OK] opacity 75 найден")
    else:
        print("  [ERROR] opacity 75 НЕ найден!")
        
    if "150" in jsx or "150.0" in jsx:
        print("  [OK] scale 150 найден")
    else:
        print("  [ERROR] scale 150 НЕ найден!")
        
    if "radial" in jsx:
        print("  [OK] type 'radial' найден")
    else:
        print("  [ERROR] type 'radial' НЕ найден!")
        
    if "leading_pt" in jsx:
        print("  [OK] leading_pt найден")
    else:
        print("  [ERROR] leading_pt НЕ найден!")
        
    if "ti.autoLeading = false" in jsx:
        print("  [OK] autoLeading отключен")
    else:
        print("  [ERROR] autoLeading НЕ отключен!")
    
    print("\n" + "=" * 80)


if __name__ == "__main__":
    test_jsx_generation()
    input("\nНажмите Enter для выхода...")
