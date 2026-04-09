
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from application.services.text_form_service import _apply_metric_centering_to_bubble
from core.typesetting.shaper import AdvancedTextShaper
from core.typesetting.layout import ShapeTypesetter, PlacedLine
from core.typesetting.style import TypesetTextStyle
from infrastructure.photoshop.jsx_generator import JSXScriptGenerator
from infrastructure.photoshop.dpi_converter import DPIConverter
from utils.types_struct import BubbleData
import win32com.client

class MockStyle:
    def __init__(self):
        self.font_name = "ArialMT"
        self.font_size = 36.0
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

def run_proof():
    print("--- REAL WORLD PROOF V2 (BUBBLE 4) ---")
    
    # 1. Setup Bubble 4 from Detector
    bubble = BubbleData(
        id=4, 
        class_id=0,
        class_name="speech",
        x=33.0, y=1024.0, w=757.0, h=273.0,
        text_content="Это оружие...\rБыть не может!",
        font_family="ArialMT"
    )
    # Ensure attributes for matching JSX generator expectations
    bubble.stroke_enabled = False
    bubble.glow_enabled = False
    bubble.gradient_enabled = False
    bubble.text_color = "#000000"
    
    # 2. Get Real DPI
    dpi = 72.0
    
    # 3. Shape and Layout
    # We simulate what TextFormService does:
    font_path = r"C:\Windows\Fonts\arial.ttf"
    ts_style = TypesetTextStyle(font_size_pt=36.0)
    shaper = AdvancedTextShaper(font_path, ts_style, dpi=dpi)
    # Shape at 36pt
    atoms, _, _, _ = shaper.shape_to_atoms(bubble.text_content)
    
    # Manual Layout for simulation (2 lines)
    # Line 1: "Это оружие..."
    # Line 2: "Быть не может!"
    # In a real run, LayoutEngine does this.
    # To keep it simple and focus on CENTERING logic:
    
    line1_atoms = atoms[:len(atoms)//2] 
    line2_atoms = atoms[len(atoms)//2:]
    
    line1 = PlacedLine(baseline_y=0, start_x=0, atoms=line1_atoms, line_width_px=sum(a.advance_px for a in line1_atoms))
    line2 = PlacedLine(baseline_y=50, start_x=0, atoms=line2_atoms, line_width_px=sum(a.advance_px for a in line2_atoms))
    
    # 4. Apply Centering logic
    lines = [line1, line2]
    # Font metrics for Arial 36pt at 72dpi
    # CapHeight is approx 0.7 * FontSize
    metrics = {"cap_height": 25.0, "ascender": 32.0, "descender": -8.0}
    
    _apply_metric_centering_to_bubble(bubble, lines, 36.0, dpi, shaper)
    
    # 5. Generate JSX
    conv = DPIConverter()
    gen = JSXScriptGenerator(conv)
    style = MockStyle()
    style.font_size = 36.0
    
    # The generator uses bubble.auto_centered_coords if present
    jsx = gen.generate_text_layer_script(bubble, style, document_dpi=dpi)
    
    # 6. Run in Photoshop
    print(f"Centering applied: {bubble.auto_centered_coords}")
    print("Executing JSX...")
    
    try:
        ps = win32com.client.GetActiveObject("Photoshop.Application")
        # Save to file
        jsx_path = os.path.join(os.getcwd(), "tests", "proof_v2.jsx")
        with open(jsx_path, "w", encoding="utf-8") as f:
            f.write(jsx)
        
        ps.DoJavaScriptFile(jsx_path)
        print(f"DONE. Look at Bubble 4 position in Photoshop (Top of 01.psd).")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    run_proof()
