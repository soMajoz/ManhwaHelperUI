import os
import sys
import dataclasses
from typing import Dict, Any, Optional

# Add project root to path
sys.path.append(os.getcwd())

from utils.types_struct import BubbleData
from application.services.text_form_service import _fit_text_to_bubble, _apply_metric_centering_to_bubble
from infrastructure.photoshop.jsx_generator import JSXScriptGenerator
from infrastructure.photoshop.dpi_converter import DPIConverter

class MockStyle:
    def __init__(self):
        self.font_name = "ArialMT"
        self.font_path = "C:\\Windows\\Fonts\\arial.ttf"
        self.font_size = 36.0
        self.font_size_pt = 36.0
        self.leading = "auto"
        self.color_hex = "#000000"
        self.justification = "center"
        self.small_caps = False
        self.faux_bold = False
        self.faux_italic = False
        self.tracking = 0
        self.horizontal_scale = 100
        self.vertical_scale = 100
        self.stroke = None
        self.glow = None

def run_chain_diagnostic():
    print("--- CENTERING CHAIN DIAGNOSTIC ---")
    
    # 1. Setup Bubble (Global Canvas: 72 DPI, 1000x1000)
    bubble = BubbleData(
        id=123,
        class_id=0,
        class_name="speech",
        x=100.0,
        y=100.0,
        w=800.0,
        h=400.0,
        text_content="DIAGNOSTIC TEST\nTWO LINES"
    )
    style = MockStyle()
    dpi = 300.0 # High DPI document simulation
    
    from core.typesetting.bubble_shapes import build_polygon, polygon_to_shapely
    pts = build_polygon(bubble.x, bubble.y, bubble.w, bubble.h, bubble.class_name)
    poly = polygon_to_shapely(pts)
    
    # 2. Run Typesetting
    print(f"Step 2: Running typesetting at {dpi} DPI...")
    size, lines, success, placed, formatted = _fit_text_to_bubble(
        text=bubble.text_content,
        poly=poly,
        style=style,
        font_path=style.font_path,
        dpi=dpi,
        max_font_size=36.0
    )
    
    if not success:
        print("Error: Typesetting failed.")
        return

    # 3. Apply Centering (Tight Volume)
    print("Step 3: Calculating tight visual volume...")
    from core.typesetting.shaper import AdvancedTextShaper, _preprocess_text
    from core.typesetting.style import TypesetTextStyle as TypesetStyle
    
    # Simulate run_form_for_bubbles logic for leading and metrics
    ts = TypesetStyle(font_path=style.font_path, font_size_pt=size)
    # Enable All Caps to test the new tightening logic
    ts.all_caps = True 
    
    if style.leading == "auto":
        ts.leading_percent = 120.0
    else:
        ts.leading_px = float(style.leading)
    
    shaper = AdvancedTextShaper(style.font_path, ts, dpi=dpi)
    
    # CRITICAL FIX REPLICATION: Use preprocessed text for atoms_with_metrics
    preprocessed_text = _preprocess_text(bubble.text_content, ts)
    print("Preprocessed text:", preprocessed_text.replace('\n', '\\n'))
    
    # Populate atom metrics (mandatory for tight centering)
    atoms_with_metrics, _, a_px, d_px = shaper.shape_to_atoms(preprocessed_text, calc_tight_bounds=True)
    
    mapped_count = 0
    total_atoms = 0
    for line in placed:
        for atom in line.atoms:
            total_atoms += 1
            for am in atoms_with_metrics:
                if am.start_idx == atom.start_idx:
                    atom.metrics = am.metrics
                    mapped_count += 1
                    break
    
    print(f"Metrics mapping: {mapped_count}/{total_atoms} atoms mapped.")
    
    # Capture leading
    em_px = size * (dpi / 72.0)
    l_px = ts.effective_leading_px(em_px)
    bubble.computed_leading = l_px * (72.0 / dpi)
    
    # Corrected signature: bubble, placed_lines, font_size, dpi, shaper
    _apply_metric_centering_to_bubble(bubble, placed, size, dpi, shaper)
    
    print(f"Resulting auto_centered_coords: {bubble.auto_centered_coords}")
    print(f"Resulting computed_leading: {bubble.computed_leading}")
    
    # 4. Simulate Folder Export Scaling (page.scale = 0.5)
    print("\nStep 4: Simulating Folder Export Scaling (scale=0.5)...")
    from application.services.export_psd_folder_service import ExportPSDFolderService
    class MockPage:
        def __init__(self):
            self.scale = 0.5
            self.y_start = 0
            self.psd_path = "mock.psd"
            
    local_bubble = ExportPSDFolderService._to_local_bubble(bubble, MockPage())
    print(f"Local Bubble Coordinates: x={local_bubble.x}, y={local_bubble.y}, w={local_bubble.w}, h={local_bubble.h}")
    print(f"Local auto_centered_coords: {local_bubble.auto_centered_coords}")
    
    # 5. Generate JSX
    print("\nStep 5: Generating JSX for local bubble...")
    gen = JSXScriptGenerator(DPIConverter())
    jsx = gen.generate_text_layer_script(local_bubble, style, document_dpi=dpi)
    
    # 6. Push to Photoshop
    print("\nStep 6: Pushing to Photoshop...")
    from infrastructure.photoshop.connection_manager import PhotoshopConnectionManager
    conn = PhotoshopConnectionManager()
    if conn.connect():
        try:
            # Ensure we have a document at 300 DPI
            doc_js = f"""
            if (app.documents.length == 0) {{
                app.documents.add(UnitValue(2000, "px"), UnitValue(2000, "px"), {dpi}, "Centering Test");
            }}
            """
            conn.execute_jsx(doc_js)
            conn.execute_jsx(jsx)
            print("SUCCESS: Layer created in Photoshop.")
        except Exception as e:
            print(f"Photoshop Error: {e}")
    else:
        print("Error: Could not connect to Photoshop (make sure it is open).")

    # Verification of the generated JSX
    print("\n--- VRF (JSX Check) ---")
    lines = jsx.split('\n')
    
    h_line = next((l for l in lines if "var h =" in l), None)
    bl_line = next((l for l in lines if "var fixedBlPt =" in l), None)
    
    print(f"JSX Box Height: {h_line.strip() if h_line else 'MISSING'}")
    print(f"JSX First Baseline: {bl_line.strip() if bl_line else 'MISSING'}")

if __name__ == "__main__":
    run_chain_diagnostic()
