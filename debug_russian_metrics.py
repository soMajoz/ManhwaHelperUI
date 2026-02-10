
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

def test_russian_metrics():
    print("--- Testing Russian Text Metrics ---")
    
    font_path = "C:\\Windows\\Fonts\\arial.ttf" # Or Comic Sans if they use it?
    # Let's try Arial first as a baseline.
    
    style = TypesetTextStyle(
        font_path=font_path,
        font_size_pt=48.0,
        leading_px=0.0, # Irrelevant for shaping
    )
    
    try:
        shaper = AdvancedTextShaper(font_path, style)
    except Exception as e:
        print(f"Failed to init shaper: {e}")
        return

    text = "ДОВЕРЬСЯ\nМНЕ, ЛИЛИ."
    # We shape the whole block? No, shaper handles single string. 
    # But auto_centering calls it on the whole text!
    # "atoms, preprocessed, asc_px, desc_px = shaper.shape_to_atoms(text, calc_tight_bounds=True)"
    
    print(f"Text: {text!r}")
    
    # 1. Standard Metrics (Loose)
    _, _, asc_loose, desc_loose = shaper.shape_to_atoms(text, calc_tight_bounds=False)
    print(f"Loose Metrics: Asc={asc_loose:.2f}, Desc={desc_loose:.2f}, Height={asc_loose - desc_loose:.2f}")
    
    # 2. Tight Metrics
    _, _, asc_tight, desc_tight = shaper.shape_to_atoms(text, calc_tight_bounds=True)
    print(f"Tight Metrics: Asc={asc_tight:.2f}, Desc={desc_tight:.2f}, Height={asc_tight - desc_tight:.2f}")
    
    # Analyze
    # Descender should be close to 0 for uppercase/no-descender text.
    # Descender is NEGATIVE (down).
    
    if abs(desc_tight) > 5.0: # Arbitrary threshold for "has descenders" at 48pt
        print("WARNING: Significant descent detected even though text seems uppercase-ish.")
    else:
        print("Tight descent is small (good).")
        
    diff = (asc_loose - desc_loose) - (asc_tight - desc_tight)
    print(f"Height Savings: {diff:.2f} px")

if __name__ == "__main__":
    test_russian_metrics()
