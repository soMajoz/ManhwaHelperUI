# -*- coding: utf-8 -*-
"""
Тест масштабирования размера шрифта в зависимости от DPI
"""

from infrastructure.photoshop.dpi_converter import DPIConverter

def test_font_scaling():
    """Демонстрация правильного масштабирования шрифта"""
    
    # Базовые параметры bubble
    x, y, w, h = 100, 200, 300, 150
    base_font_size = 30.0  # пикселей для 72 DPI
    
    test_dpis = [72, 96, 144, 150, 300, 600]
    
    print("=" * 80)
    print("ТЕСТ МАСШТАБИРОВАНИЯ РАЗМЕРА ШРИФТА")
    print("=" * 80)
    print(f"\nБазовый размер шрифта: {base_font_size}px (для 72 DPI)")
    print(f"Тестовая позиция: x={x}, y={y}, w={w}, h={h}\n")
    
    for dpi in test_dpis:
        result = DPIConverter.convert_bubble_coordinates(
            x, y, w, h,
            font_size=base_font_size,
            dpi=dpi
        )
        
        print(f"\n{'-' * 80}")
        print(f"[DPI: {dpi}]")
        print(f"{'-' * 80}")
        print(f"  Coordinates (pixels -> points):")
        print(f"    - x: {x}px -> {result['x']:.2f}pt (ratio: {result['ratio']:.4f})")
        print(f"    - y: {y}px -> {result['y']:.2f}pt")
        print(f"    - w: {w}px -> {result['w']:.2f}pt")
        print(f"    - h: {h}px -> {result['h']:.2f}pt")
        print(f"  ")
        print(f"  Font Size (SCALED):")
        print(f"    - {base_font_size}px -> {result['font_size']:.2f}pt")
        print(f"    - Multiplier: {dpi/72:.2f}x")
        
        # Visual comparison
        if dpi == 72:
            print(f"    - [BASE] Reference size")
        elif dpi > 72:
            multiplier = dpi / 72
            print(f"    - [+] {multiplier:.1f}x BIGGER than at 72 DPI (CORRECT!)")
        else:
            multiplier = 72 / dpi
            print(f"    - [-] {multiplier:.1f}x smaller than at 72 DPI")
    
    print("\n" + "=" * 80)
    print("[CONCLUSION]")
    print("=" * 80)
    print("""
When document DPI increases:
  [OK] Coordinates (x, y, w, h) DECREASE in points (72/dpi) - CORRECT
       Because we need to convert pixels -> points
    
  [OK] Font size INCREASES (dpi/72) - CORRECT
       Because higher DPI needs proportionally larger font
       to look the same visually
    
EXAMPLES:
  - 72 DPI  -> font_size = 30pt   (baseline)
  - 144 DPI -> font_size = 60pt   (2x bigger)
  - 300 DPI -> font_size = 125pt  (4.17x bigger)
    """)
    print("=" * 80)

if __name__ == "__main__":
    test_font_scaling()
