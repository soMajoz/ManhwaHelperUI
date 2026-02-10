
import sys
import os

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from unittest.mock import MagicMock
sys.modules["PyQt6"] = MagicMock()
sys.modules["PyQt6.QtCore"] = MagicMock()
sys.modules["PyQt6.QtGui"] = MagicMock()
sys.modules["PyQt6.QtWidgets"] = MagicMock()

from core.typesetting.layout import ShapeTypesetter
from core.typesetting.shaper import AdvancedTextShaper, Atom, GlyphInAtom
from core.typesetting.style import TypesetTextStyle
from shapely.geometry import Polygon

def test_hyphenation():
    print("--- Testing Hyphenation ---")
    
    # 1. Setup Style
    style = TypesetTextStyle(
        font_path="C:\\Windows\\Fonts\\arial.ttf", # Hope specific path exists, or use generic
        font_size_pt=12.0,
        leading_px=14.0,
        hyphenation_enabled=True,
        hyphenation_lang="en" # Use English for "Hyphenation"
    )
    
    # 2. Setup Shaper (Mock or Real?)
    # Real shaper needs harfbuzz. If installed, good.
    # Let's manually construct Atoms to avoid dependency on font file existence if possible, 
    # BUT `_process_word_hyphenation` needs text and atom indices matching.
    # It's better to use real shaper if we can.
    
    try:
        import pyphen
        print(f"Pyphen installed: {pyphen.__version__ if hasattr(pyphen, '__version__') else 'Yes'}")
        dic = pyphen.Pyphen(lang="en")
        print(f"Pyphen test 'Supercalifragilistic': {dic.inserted('Supercalifragilistic')}")
    except ImportError:
        print("Pyphen NOT installed.")

    try:
        shaper = AdvancedTextShaper("C:\\Windows\\Fonts\\arial.ttf", style)
    except Exception as e:
        print(f"Skipping real shaper test: {e}")
        return

    # 3. Create a long word
    text = "Supercalifragilisticexpialidocious"
    # We want to break it.
    
    atoms, preprocessed, _, _ = shaper.shape_to_atoms(text)
    
    # 4. Setup Layout in a NARROW box
    # Word is long. Let's make box width approx 1/3 of word length.
    total_width = sum(a.advance_px for a in atoms)
    box_width = total_width / 3.0
    
    poly = Polygon([(0, 0), (box_width, 0), (box_width, 100), (0, 100)])
    
    # Calculate hyphen width
    h_atoms, _, _, _ = shaper.shape_to_atoms("-")
    hyphen_w = sum(a.advance_px for a in h_atoms) if h_atoms else 0.0
    print(f"Hyphen Width: {hyphen_w} px")

    typesetter = ShapeTypesetter(poly, style, hyphen_width_px=hyphen_w)
    
    # 5. Run Layout
    # Layout should break the word.
    placed_lines = typesetter.layout(atoms, preprocessed, start_baseline_y=20.0)
    
    # 6. Check results
    print(f"Text width: {total_width:.2f} px")
    print(f"Box width:  {box_width:.2f} px")
    print(f"Lines: {len(placed_lines)}")
    
    for i, line in enumerate(placed_lines):
        line_text = ""
        # Reconstruct text from atoms
        for a in line.atoms:
            line_text += preprocessed[a.start_idx:a.end_idx]
            
        if line.ends_with_hyphen:
            line_text += "-"
            
        print(f"Line {i}: '{line_text}' (Hyphenated: {line.ends_with_hyphen})")
        
    if len(placed_lines) > 1:
        if placed_lines[0].ends_with_hyphen:
            print("SUCCESS: Word was hyphenated.")
        else:
             print("FAILURE: Word broke but no hyphen flag (could be just forced break?).")
    else:
        print("FAILURE: Word did not break.")

if __name__ == "__main__":
    test_hyphenation()
