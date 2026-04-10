
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from application.services.text_form_service import _apply_metric_centering_to_bubble
from core.typesetting.shaper import AdvancedTextShaper, Atom
from core.typesetting.layout import PlacedLine
from core.typesetting.style import TypesetTextStyle
from infrastructure.photoshop.jsx_generator import JSXScriptGenerator
from infrastructure.photoshop.dpi_converter import DPIConverter
from utils.types_struct import BubbleData
import win32com.client

class MockStyle:
    def __init__(self):
        self.font_name = "ArialMT"
        self.font_size = 30.0
        self.leading = "auto"
        self.tracking = 0
        self.color_hex = "#000000"
        self.justification = "center"
        self.stroke_enabled = False
        self.glow_enabled = False
        self.anti_alias_method = "sharp"
        self.stroke = None
        self.glow = None
        self.gradient = None
        self.faux_bold = False
        self.faux_italic = False
        self.horizontal_scale = 100
        self.vertical_scale = 100

def run_verification():
    print("--- 300 DPI CENTERING VERIFICATION ---")
    
    # 1. Setup Bubble (300 DPI coordinates)
    # Let's say a bubble at 300 DPI is 500x500 pixels.
    bubble = BubbleData(
        id=999, 
        class_id=0,
        class_name="speech",
        x=100.0, y=100.0, w=500.0, h=500.0,
        text_content="CENTERED\nTEXT",
        font_family="ArialMT"
    )
    bubble.stroke_enabled = False
    bubble.glow_enabled = False
    bubble.gradient_enabled = False
    bubble.text_color = "#000000"
    
    dpi = 300.0
    font_size_pt = 30.0
    
    # 2. Mock Shaper and Atoms with real metrics
    # At 300 DPI, 30pt Arial has approx:
    # CapHeight = 30 * (300/72) * 0.7 = 87.5 px
    # Ascender = 30 * (300/72) * 0.9 = 112.5 px
    # Descender = 30 * (300/72) * -0.2 = -25.0 px
    
    px_per_pt = dpi / 72.0
    asc = font_size_pt * px_per_pt * 0.9
    desc = font_size_pt * px_per_pt * -0.2
    
    atom = Atom(advance_px=50.0, metrics=(asc, desc))
    
    line1 = PlacedLine(baseline_y=150.0, start_x=100.0, atoms=[atom], line_width_px=50.0)
    line2 = PlacedLine(baseline_y=300.0, start_x=100.0, atoms=[atom], line_width_px=50.0)
    
    # 3. Apply Centering
    _apply_metric_centering_to_bubble(bubble, [line1, line2], font_size_pt, dpi, None)
    
    # 4. Generate JSX
    conv = DPIConverter()
    gen = JSXScriptGenerator(conv)
    style = MockStyle()
    style.font_size = font_size_pt
    
    jsx = gen.generate_text_layer_script(bubble, style, document_dpi=dpi)
    
    # 5. Output for Review
    print(f"Calculated auto_centered_coords: {bubble.auto_centered_coords}")
    
    # 6. Execute in PS
    try:
        ps = win32com.client.GetActiveObject("Photoshop.Application")
        jsx_path = os.path.join(os.getcwd(), "tests", "verify_300dpi.jsx")
        with open(jsx_path, "w", encoding="utf-8") as f:
            f.write(jsx)
        
        ps.DoJavaScriptFile(jsx_path)
        print(f"DONE. Check Photoshop for a 30pt centered text layer.")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    run_verification()
