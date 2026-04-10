
import os
import sys
from types import SimpleNamespace

# Add project root
sys.path.append(os.getcwd())

from core.typesetting.shaper import AdvancedTextShaper
from core.typesetting.style import TypesetTextStyle
from application.services.text_form_service import _apply_metric_centering_to_bubble
from infrastructure.photoshop.jsx_generator import JSXScriptGenerator
from core.typesetting.layout import ShapeTypesetter

def run_proof():
    # 1. Inputs
    font_path = r"C:\Users\1\AppData\Local\Microsoft\Windows\Fonts\2V_CCWILDWORDSROMAN_V3.ttf"
    font_name = "CCWildWordsRoman-V3"
    if not os.path.exists(font_path):
        font_path = r"C:\Windows\Fonts\arial.ttf"
        font_name = "ArialMT"
        
    text = "Я понимаю твои чувства. Но прошу, давай успокоимся..."
    psd_path = r"D:\клин\Восхождение тирана\171\01.psd"
    dpi = 300.0
    
    print(f"--- PROOF RUN ---")
    
    # 2. Typesetting Setup
    style = TypesetTextStyle(font_size_pt=18.0, leading_percent=120.0)
    shaper = AdvancedTextShaper(font_path, style, dpi=dpi)
    
    # 3. Wrapping
    from shapely.geometry import box
    bubble_geom = box(200, 1500, 800, 1900) 
    
    data = SimpleNamespace(
        id=171, x=200.0, y=1500.0, w=600.0, h=400.0,
        text_content=text,
        font_family=font_name,
        text_color="#000000",
        stroke_settings=None,
        glow_settings=None,
        gradient_settings=None,
        stroke_enabled=False,
        glow_enabled=False,
        gradient_enabled=False,
        auto_centered_coords=None,
        computed_font_size=0.0
    )
    
    ts = ShapeTypesetter(bubble_geom, style, dpi=dpi)
    atoms, _, _, _ = shaper.shape_to_atoms(text)
    
    placed_lines = ts.layout(atoms, text, start_baseline_y=1550.0)
    
    if not placed_lines:
        print("Layout retry...")
        style.font_size_pt = 12.0
        shaper = AdvancedTextShaper(font_path, style, dpi=dpi)
        ts = ShapeTypesetter(bubble_geom, style, dpi=dpi)
        atoms, _, _, _ = shaper.shape_to_atoms(text)
        placed_lines = ts.layout(atoms, text, start_baseline_y=1530.0)

    if not placed_lines:
        print("Failed.")
        return

    # 4. Apply NEW Centering Fix
    # This calls _apply_metric_centering_to_bubble which uses line.line_width_px
    _apply_metric_centering_to_bubble(data, placed_lines, style.font_size_pt, dpi, shaper)
    data.computed_font_size = style.font_size_pt

    # 5. Generate JSX
    generator = JSXScriptGenerator()
    jsx_content = generator.generate_text_layer_script(data, style=None)
    
    jsx_path = os.path.abspath("tmp_proof.jsx")
    with open(jsx_path, "w", encoding="utf-8") as f:
        f.write(f"try {{\n{jsx_content}\n}} catch(e) {{ alert(e); }}")
    
    # 6. Execute
    ps_path = r"C:\Program Files\Adobe\Adobe Photoshop 2024\Photoshop.exe"
    os.system(f'start "" "{psd_path}"')
    import time
    time.sleep(5) 
    os.system(f'"{ps_path}" "{jsx_path}"')
    print("DONE. Check Photoshop.")

if __name__ == "__main__":
    run_proof()
