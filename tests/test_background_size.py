# tests/reproduce_background_size.py
import sys
import os
import math
from shapely.geometry import Polygon

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Mock UI modules to avoid PyQt6 dependency
from unittest.mock import MagicMock
sys.modules["PyQt6"] = MagicMock()
sys.modules["PyQt6.QtWidgets"] = MagicMock()
sys.modules["PyQt6.QtCore"] = MagicMock()
sys.modules["PyQt6.QtGui"] = MagicMock()
sys.modules["UI"] = MagicMock()
sys.modules["UI.dialogs"] = MagicMock()

from application.services.text_form_service import _fit_text_to_bubble, _text_style_to_typeset
from utils.font_registry import get_font_path

def test_background_size():
    font_path = get_font_path("Arial")
    if not font_path:
        print("Arial not found")
        return

    # Create a 100x100 square background
    poly = Polygon([(0, 0), (100, 0), (100, 100), (0, 100)])
    
    class MockStyle:
        font_size = 12.0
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
    
    # A single word that should easily fill the box if allowed
    # 'HELLO' was width-constrained to ~27pt in 100px. 
    # 'HI' should allow much larger size.
    text = "HI"
    
    print(f"Testing background fit for '{text}' in 100x100 box...")
    
    # Standard speech bubble behavior
    size_speech, _, _, _, _ = _fit_text_to_bubble(
        text=text, poly=poly, style=style, font_path=font_path, dpi=72.0, shape_class="speech"
    )
    print(f"  Shape='speech' -> Estimated Size: {size_speech:.2f}pt")

    # Background behavior
    size_bg, _, _, _, _ = _fit_text_to_bubble(
        text=text, poly=poly, style=style, font_path=font_path, dpi=72.0, shape_class="background"
    )
    print(f"  Shape='background' -> Estimated Size: {size_bg:.2f}pt")

    if size_bg < 50.0:
        print("[FAIL] Background size is too small! Expected > 50.0pt")
    else:
        print("[PASS] Background size is good.")

if __name__ == "__main__":
    test_background_size()
