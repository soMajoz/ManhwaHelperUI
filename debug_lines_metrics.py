
import sys
import os

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from unittest.mock import MagicMock
sys.modules["PyQt6"] = MagicMock()
sys.modules["PyQt6.QtCore"] = MagicMock()
sys.modules["PyQt6.QtGui"] = MagicMock()
sys.modules["PyQt6.QtWidgets"] = MagicMock()

from core.typesetting.shaper import AdvancedTextShaper
from core.typesetting.style import TypesetTextStyle

def test_line_metrics():
    print("--- Testing Per-Line Metrics ---")
    
    font_path = "C:\\Windows\\Fonts\\arial.ttf" 
    style = TypesetTextStyle(font_path=font_path, font_size_pt=48.0)
    shaper = AdvancedTextShaper(font_path, style)
    
    line1 = "ДОВЕРЬСЯ"
    line2 = "МНЕ, ЛИЛИ."
    full = "ДОВЕРЬСЯ\nМНЕ, ЛИЛИ."
    
    print(f"Line 1: '{line1}'")
    _, _, asc1, desc1 = shaper.shape_to_atoms(line1, calc_tight_bounds=True)
    print(f"  Asc: {asc1:.2f}, Desc: {desc1:.2f}")
    
    print(f"Line 2: '{line2}'")
    _, _, asc2, desc2 = shaper.shape_to_atoms(line2, calc_tight_bounds=True)
    print(f"  Asc: {asc2:.2f}, Desc: {desc2:.2f}")
    
    print(f"Full: '{full}'")
    _, _, asc_full, desc_full = shaper.shape_to_atoms(full, calc_tight_bounds=True)
    print(f"  Asc: {asc_full:.2f}, Desc: {desc_full:.2f}")
    
    # Simulation
    # If we use global metrics:
    # L1: Top = Base - asc_full
    # L2: Bottom = Base - desc_full
    
    # If we use line metrics:
    # L1: Top = Base - asc1
    # L2: Bottom = Base - desc2
    
    print("\n--- Comparison ---")
    print(f"Global Top uses Asc: {asc_full:.2f}")
    print(f"Line 1 Top uses Asc: {asc1:.2f}")
    print(f"  Diff Top: {abs(asc_full - asc1):.2f}")
    
    print(f"Global Bottom uses Desc: {desc_full:.2f}")
    print(f"Line 2 Bottom uses Desc: {desc2:.2f}")
    print(f"  Diff Bottom: {abs(desc_full - desc2):.2f}")

    if abs(desc_full - desc2) > 1.0:
        print("!! Global descender does NOT match Line 2 descender. This causes extra space if Global > Line 2.")
    
    if desc_full < desc2: # Remember desc is negative. -15 < -10. -15 is deeper.
        print("Global is deeper than Line 2. Space added!")
        
if __name__ == "__main__":
    test_line_metrics()
