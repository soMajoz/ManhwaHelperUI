import sys
import os
import math
from typing import List, Optional, Any, Tuple
from shapely.geometry import Polygon, LineString

# Mock PySide6/PyQt6 if needed, but we rely on core logic
# Ensure project root is in path
project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

try:
    from PIL import Image, ImageDraw
except ImportError:
    print("Pillow required.")
    sys.exit(1)

# MOCK PYQT6 to avoid import errors
import types
module_name = "PyQt6"
mock_module = types.ModuleType(module_name)
sys.modules[module_name] = mock_module
sys.modules["PyQt6.QtWidgets"] = mock_module
sys.modules["PyQt6.QtCore"] = mock_module
sys.modules["PyQt6.QtGui"] = mock_module
# Mock classes
mock_module.QDialog = object
mock_module.QPushButton = object
mock_module.QLabel = object
mock_module.QWidget = object
mock_module.QVBoxLayout = object
mock_module.QFont = object
# Mock Qt enum
class MockQt:
    WindowStaysOnTopHint = 1
    FramelessWindowHint = 2
    Tool = 3
mock_module.Qt = MockQt

# Mock UI.dialogs to avoid MRO issues
ui_dialogs_mock = types.ModuleType("UI.dialogs")
sys.modules["UI.dialogs"] = ui_dialogs_mock
sys.modules["UI.dialogs.base_dialog"] = ui_dialogs_mock
ui_dialogs_mock.BaseDialog = object
ui_dialogs_mock.BaseStyleMixin = object
ui_dialogs_mock.NestedValidationDialog = object


from application.services.text_form_service import _try_layout_at_size, AUTO_CENTER_PADDING
from core.typesetting.style import TypesetTextStyle
from utils.font_registry import FontRegistry

# Mock Style
class MockStyle:
    def __init__(self, font_size=24, leading=None, justification='center'):
        self.font_size = font_size
        self.leading = leading
        self.justification = justification
        self.tracking = 0
        self.horizontal_scale = 100
        self.vertical_scale = 100
        self.faux_bold = False
        self.faux_italic = False
        self.all_caps = True
        self.small_caps = False
        self.ligatures = True
        self.contextual_alternates = False

def draw_debug_visualization(filename, poly, text_lines, visual_bounds=None, final_box=None):
    # Setup Image
    w, h = 600, 400
    img = Image.new("RGB", (w, h), (50, 50, 50))
    draw = ImageDraw.Draw(img)
    
    # Draw Polygon (scaled/offset if needed, but here we assume poly fits 600x400)
    # Let's assume poly is roughly centered around 300, 200
    if isinstance(poly, Polygon):
        coords = list(poly.exterior.coords)
        draw.polygon(coords, outline=(0, 200, 255), width=2)
    
    # Draw Lines
    for line in text_lines:
        y = line.baseline_y
        draw.line([(0, y), (w, y)], fill=(200, 50, 50), width=1)
        # Draw atoms? overly complex for now.
        
    # Draw Visual Bounds (Tight)
    if visual_bounds:
        top, bottom = visual_bounds
        draw.line([(0, top), (w, top)], fill=(0, 255, 0), width=1) # Visual Top
        draw.line([(0, bottom), (w, bottom)], fill=(0, 255, 0), width=1) # Visual Bottom
        
    # Draw Final Box
    if final_box:
        fx, fy, fw, fh = final_box
        draw.rectangle([fx, fy, fx+fw, fy+fh], outline=(255, 255, 0), width=3)

    img.save(filename)
    print(f"Saved {filename}")

def run_debug_Scenario():
    print("--- ADVANCED DEBUG SCENARIO ---")
    
    # 1. Setup Bubble
    # Oval centered at 300, 200, size 300x200
    cx, cy = 300, 200
    rw, rh = 150, 100 # Radius
    # Approximate oval with polygon
    points = []
    for i in range(36):
        angle = math.radians(i * 10)
        px = cx + rw * math.cos(angle)
        py = cy + rh * math.sin(angle)
        points.append((px, py))
    poly = Polygon(points)
    
    # 2. Setup Text
    text = "CENTER MEE!"
    font_path = "C:\\Windows\\Fonts\\arial.ttf"
    style = MockStyle(font_size=42)
    dpi = 96.0
    
    # 3. Shape & Metrics (Debug Logic)
    from core.typesetting.shaper import AdvancedTextShaper
    from application.services.text_form_service import _text_style_to_typeset
    
    typeset_style = _text_style_to_typeset(style, font_path, style.font_size)
    shaper = AdvancedTextShaper(font_path, typeset_style, dpi=dpi)
    
    # CASE A: Standard (Global Metrics)
    atoms_g, prep_g, asc_g, desc_g = shaper.shape_to_atoms(text, calc_tight_bounds=False)
    print(f"[GLOBAL] Asc: {asc_g:.2f}, Desc: {desc_g:.2f}")
    
    # CASE B: Tight (Content Metrics)
    atoms_t, prep_t, asc_t, desc_t = shaper.shape_to_atoms(text, calc_tight_bounds=True)
    print(f"[TIGHT]  Asc: {asc_t:.2f}, Desc: {desc_t:.2f}")
    
    diff_asc = abs(asc_g - asc_t)
    diff_desc = abs(desc_g - desc_t)
    print(f"DIFF Asc: {diff_asc:.2f}, DIFF Desc: {diff_desc:.2f}")
    
    # 4. Simulate Centering with GLOBAL metrics (Current Implementation)
    # ... logic from text_form_service.py ...
    # We can't easily call internal logic without modifying it, but we can see the values.
    # The current implementation uses asc_g and desc_g to calculate visual_height.
    
    visual_height_global = asc_g + abs(desc_g) # roughly
    visual_height_tight = asc_t + abs(desc_t)
    
    print(f"Visual Height (Global): {visual_height_global:.2f}")
    print(f"Visual Height (Tight):  {visual_height_tight:.2f}")
    print(f"Excess Padding: {visual_height_global - visual_height_tight:.2f} px")
    
    # 5. Draw
    # For now, just confirming the metrics difference is enough to prove the point.

if __name__ == "__main__":
    run_debug_Scenario()
