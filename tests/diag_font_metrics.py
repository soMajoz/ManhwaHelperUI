
import os
import sys

# Add project root to sys.path
sys.path.append(os.getcwd())

from core.typesetting.shaper import AdvancedTextShaper
from core.typesetting.style import TypesetTextStyle

def diagnostic():
    font_path = r"C:\Users\1\AppData\Local\Microsoft\Windows\Fonts\2V_CCWILDWORDSROMAN_V3.ttf"
    if not os.path.exists(font_path):
        # Fallback to Arial if not found (standard windows font)
        # But for manhwa project, it's better to find a real one
        font_path = r"C:\Windows\Fonts\arial.ttf"
    
    print(f"Testing font: {font_path}")
    
    try:
        # DPI = 72
        style = TypesetTextStyle(font_size_pt=30.0)
        sh = AdvancedTextShaper(font_path, style, dpi=72.0)
        _, _, asc, desc = sh.shape_to_atoms("TEST", calc_tight_bounds=True)
        print(f"--- DPI: 72.0 ---")
        print(f"Font metrics (Points/Px): Asc={asc:.2f}, Desc={desc:.2f}")
        print(f"CapHeight: {sh.cap_height_px:.2f} (Expected ~21-22 for 30pt)")
        
        # DPI = 300
        sh300 = AdvancedTextShaper(font_path, style, dpi=300.0)
        _, _, asc300, desc300 = sh300.shape_to_atoms("TEST", calc_tight_bounds=True)
        print(f"\n--- DPI: 300.0 ---")
        print(f"Font metrics (Pixels at 300dpi): Asc={asc300:.2f}, Desc={desc300:.2f}")
        print(f"CapHeight: {sh300.cap_height_px:.2f}")
        
        # Ratio check
        ratio = 300.0 / 72.0
        print(f"\nRatio 300/72 = {ratio:.2f}")
        print(f"Asc300 / Asc72 = {asc300/asc if asc != 0 else 0:.2f}")
        print(f"Cap300 / Cap72 = {sh300.cap_height_px/sh.cap_height_px if sh.cap_height_px != 0 else 0:.2f}")
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    diagnostic()
