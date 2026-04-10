
import sys
import os
import win32com.client

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from application.services.text_form_service import _apply_metric_centering_to_bubble
from core.typesetting.shaper import AdvancedTextShaper
from core.typesetting.layout import ShapeTypesetter, PlacedLine
from core.typesetting.style import TypesetTextStyle
from infrastructure.photoshop.jsx_generator import JSXScriptGenerator
from infrastructure.photoshop.dpi_converter import DPIConverter
from utils.types_struct import BubbleData
from docx import Document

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

def run_full_proof():
    print("--- FULL TYPESET PROOF ---")
    
    # 1. Detected Bubbles for 01.psd (7 bubbles)
    detections = [
        (1113.8821, 226.79053, 422.38965, 229.479),
        (237.91583, 115.82393, 350.598, 237.108),
        (56.777084, 532.7483, 508.4908, 219.04944),
        (965.85626, 687.65344, 461.35083, 210.51868),
        (33.170662, 1024.1614, 757.251, 273.08057),
        (880.60913, 1177.3015, 629.7425, 232.89404),
        (254.67375, 1500.418, 1032.545, 335.797)
    ]
    
    # 2. Get Text from Word
    doc_path = r"C:\Users\1\Downloads\редакт 171.docx"
    doc = Document(doc_path)
    text_lines = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    
    # 3. Setup
    dpi = 72.0 # Confirmed
    font_path = r"C:\Windows\Fonts\arial.ttf"
    ts_style = TypesetTextStyle(font_size_pt=30.0) # slightly smaller to fit
    shaper = AdvancedTextShaper(font_path, ts_style, dpi=dpi)
    conv = DPIConverter()
    gen = JSXScriptGenerator(conv)
    style = MockStyle()
    style.font_size = 30.0
    
    full_jsx = ""
    
    for i, (x, y, w, h) in enumerate(detections):
        content = text_lines[i % len(text_lines)] if text_lines else "Test Bubble"
        print(f"Typesetting bubble {i}...")
        
        bubble = BubbleData(
            id=i, class_id=0, class_name="speech",
            x=x, y=y, w=w, h=h,
            text_content=content,
            font_family="ArialMT"
        )
        
        # Shape
        atoms, _, asc, desc = shaper.shape_to_atoms(content)
        
        # Simple split into lines (simulation of layout for centering proof)
        # In a real app we'd use ShapeTypesetter
        # Here we just want to prove the CENTERING math works on multiple blocks
        mid = len(atoms) // 2
        l1_atoms = atoms[:mid]
        l2_atoms = atoms[mid:]
        
        l1 = PlacedLine(baseline_y=0, start_x=0, atoms=l1_atoms, line_width_px=sum(a.advance_px for a in l1_atoms))
        l2 = PlacedLine(baseline_y=40, start_x=0, atoms=l2_atoms, line_width_px=sum(a.advance_px for a in l2_atoms))
        
        # Center them
        metrics = {"cap_height": 22.0, "ascender": 28.0, "descender": -7.0}
        _apply_metric_centering_to_bubble(bubble, [l1, l2], 30.0, dpi, shaper)
        
        # Add to JSX
        full_jsx += gen.generate_text_layer_script(bubble, style, document_dpi=dpi) + "\n"
        
    # 4. Run total JSX
    try:
        ps = win32com.client.GetActiveObject("Photoshop.Application")
        jsx_path = os.path.join(os.getcwd(), "tests", "full_proof.jsx")
        with open(jsx_path, "w", encoding="utf-8") as f:
            f.write(full_jsx)
        
        ps.DoJavaScriptFile(jsx_path)
        print(f"DONE. 7 bubbles typeset in Photoshop.")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    run_full_proof()
