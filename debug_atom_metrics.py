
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

def test_atom_metrics():
    print("--- Testing Per-Atom Metrics ---")
    
    font_path = "C:\\Windows\\Fonts\\arial.ttf" 
    style = TypesetTextStyle(font_path=font_path, font_size_pt=48.0)
    shaper = AdvancedTextShaper(font_path, style)
    
    texts = ["M", ",", "Д", "Щ"]
    
    for txt in texts:
        atoms, _, asc, desc = shaper.shape_to_atoms(txt, calc_tight_bounds=True)
        print(f"Text: '{txt}'")
        print(f"  Global Tight Asc: {asc:.2f}, Desc: {desc:.2f}")
        for a in atoms:
            if a.vertical_extents:
                a_asc, a_desc = a.vertical_extents
                print(f"  Atom Extents: Asc={a_asc:.2f}, Desc={a_desc:.2f}")
            else:
                print("  Atom Extents: None")

    print("\n--- Full Text ---")
    text = "ДОВЕРЬСЯ\nМНЕ, ЛИЛИ."
    atoms, _, asc, desc = shaper.shape_to_atoms(text, calc_tight_bounds=True)
    # We can't easily map atoms back to lines here without layout, 
    # but we can scan the whole list.
    min_desc = 1000.0
    for a in atoms:
        if a.vertical_extents:
            _, d = a.vertical_extents
            if d < min_desc: min_desc = d
            
            # Print atoms with significant descent
            if d < -1.0:
                snippet = text[a.start_idx:a.end_idx]
                print(f"  Deep Atom '{snippet}': Desc={d:.2f}")

if __name__ == "__main__":
    test_atom_metrics()
