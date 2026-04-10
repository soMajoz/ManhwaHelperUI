
import os
import sys
import re
from types import SimpleNamespace

# Add project root
sys.path.append(os.getcwd())

from core.typesetting.shaper import AdvancedTextShaper
from core.typesetting.style import TypesetTextStyle
from application.services.text_form_service import _apply_metric_centering_to_bubble
from infrastructure.photoshop.jsx_generator import JSXScriptGenerator
from core.typesetting.layout import ShapeTypesetter

def parse_detections(file_path):
    bubbles = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            match = re.match(r"(\d+): x=([\d.]+), y=([\d.]+), w=([\d.]+), h=([\d.]+)", line.strip())
            if match:
                b_id = int(match.group(1))
                x = float(match.group(2))
                y = float(match.group(3))
                w = float(match.group(4))
                h = float(match.group(5))
                bubbles.append({'id': b_id, 'x': x, 'y': y, 'w': w, 'h': h})
    return bubbles

def run_real_world_test():
    # 1. Inputs
    font_path = r"C:\Windows\Fonts\arial.ttf" # Fallback
    font_name = "ArialMT"
    
    # Try to find the wildcard font mentioned in prev proof
    wildcard_font = r"C:\Users\1\AppData\Local\Microsoft\Windows\Fonts\2V_CCWILDWORDSROMAN_V3.ttf"
    if os.path.exists(wildcard_font):
        font_path = wildcard_font
        font_name = "CCWildWordsRoman-V3"
        
    det_path = r"D:\клин\Восхождение тирана\171\01.txt"
    psd_path = r"D:\клин\Восхождение тирана\171\01.psd"
    dpi = 300.0
    
    if not os.path.exists(det_path):
        print(f"Error: {det_path} not found")
        return

    bubbles = parse_detections(det_path)
    print(f"Found {len(bubbles)} bubbles in 01.txt")
    
    # 2. Setup
    from infrastructure.photoshop.photoshop_client_adapter import PhotoshopClientAdapter
    bridge = PhotoshopClientAdapter()
    
    style = TypesetTextStyle(font_size_pt=10.0, leading_percent=120.0)
    shaper = AdvancedTextShaper(font_path, style, dpi=dpi)
    
    test_text = "Я всё понимаю.\nДавай успокоимся..."
    
    if not bridge.connect():
        print("Error: Could not connect to Photoshop")
        return

    # Check font in PS
    style.font_name = font_name
    
    from shapely.geometry import box
    
    # Open PSD first
    print(f"Opening PSD: {psd_path}")
    os.system(f'start "" "{psd_path}"')
    import time
    time.sleep(5)

    for b in bubbles:
        print(f"Processing bubble {b['id']}...")
        
        bubble_geom = box(0, 0, b['w'], b['h'])
        ts = ShapeTypesetter(bubble_geom, style, dpi=dpi)
        
        atoms, _, _, _ = shaper.shape_to_atoms(test_text)
        
        # Start at mid-point
        placed_lines = ts.layout(atoms, test_text, start_baseline_y=b['h']/2)
        
        if not placed_lines:
             print(f"  Layout failed at 10pt, trying 8pt...")
             style.font_size_pt = 8.0
             shaper = AdvancedTextShaper(font_path, style, dpi=dpi)
             ts = ShapeTypesetter(bubble_geom, style, dpi=dpi)
             atoms, _, _, _ = shaper.shape_to_atoms(test_text)
             placed_lines = ts.layout(atoms, test_text, start_baseline_y=b['h']/2)

        if placed_lines:
            data = SimpleNamespace(
                id=b['id'], x=b['x'], y=b['y'], w=b['w'], h=b['h'],
                text_content=test_text,
                font_family=font_name,
                text_color="#000000",
                stroke_settings=None, glow_settings=None, gradient_settings=None,
                stroke_enabled=False, glow_enabled=False, gradient_enabled=False,
                auto_centered_coords=None,
                computed_font_size=style.font_size_pt
            )
            
            # 3. Apply the REFINED Centering
            _apply_metric_centering_to_bubble(data, placed_lines, style.font_size_pt, dpi, shaper)
            
            # 4. Push to Photoshop
            print(f"  Pushing bubble {b['id']} to PS...")
            bridge.create_text_layer(data, style)
            print(f"  Success: Box Y={data.auto_centered_coords['y']}")
        else:
            print(f"  Failed layout for bubble {b['id']}")

    print("Test completed. Check Photoshop window.")

if __name__ == "__main__":
    run_real_world_test()

if __name__ == "__main__":
    run_real_world_test()
