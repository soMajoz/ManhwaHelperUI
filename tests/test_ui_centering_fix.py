
import sys
import os
from unittest.mock import MagicMock

# Add project root to sys.path
sys.path.append(os.getcwd())

# Create a mock FontRegistry
import utils.font_registry
utils.font_registry.get_font_path = MagicMock(return_value="C:\\Windows\\Fonts\\arial.ttf")

from application.services.text_form_service import calculate_auto_centering, run_form_for_bubbles
from core.di_container import get_container

def test_ui_centering_flow():
    print("--- Testing UI Centering Flow (Multi-bubble) ---")
    
    # Mock Bubble
    bubble = MagicMock()
    # BubbleData needs certain fields
    class BubbleData:
        def __init__(self):
            self.id = "UI_TEST_1"
            self.x = 100
            self.y = 100
            self.w = 500
            self.h = 500
            self.text_content = "The Unkillable Formula"
            self.class_name = "speech"
            self.computed_font_size = 20.0
            self.form_success = True
            self.form_shape = "oval"
            self.form_lines_count = 1
            self.auto_centered_coords = None
            self._placed_lines = None # Will be filled by form
            
    b_data = BubbleData()
    bubble.bubble_data = b_data
    
    # Mock Preset Manager
    pm = MagicMock()
    preset = MagicMock()
    style = MagicMock()
    style.font_name = "ArialMT"
    style.font_size = 24.0
    style.leading = 28.0
    style.tracking = 0
    style.justification = "center"
    style.faux_bold = False
    style.faux_italic = False
    style.all_caps = False
    style.small_caps = False
    style.ligatures = True
    style.contextual_alternates = False
    
    preset.get_style_merged.return_value = style
    pm.get_preset.return_value = preset
    
    bubbles = [bubble]
    
    # 1. First, we must 'form' the bubble to populate _placed_lines
    print("Step 1: Running form_for_bubbles...")
    try:
        run_form_for_bubbles(bubbles, pm, "Default", dpi=72.0)
    except Exception as e:
        print(f"[INFO] form_for_bubbles failed as expected in mock: {e}")

    # FORCE _placed_lines if it didn't form automatically in mock environment
    if not b_data._placed_lines:
        print("[INFO] Forcing mock placed_lines for centering test...")
        from core.typesetting.layout import PlacedLine
        line = PlacedLine(baseline_y=100.0, atoms=[], line_width_px=200.0, start_x=50.0)
        atom = MagicMock()
        atom.is_space = False
        atom.metrics = (15.0, -5.0) # asc, desc
        line.atoms = [atom]
        b_data._placed_lines = [line]
        b_data.computed_font_size = 20.0

    # 2. Now simulate the UI button click: calculate_auto_centering(list, pm, str, float)
    print("Step 2: Simulating UI button click (calculate_auto_centering)...")
    try:
        count = calculate_auto_centering(list(bubbles), pm, "Default", 72.0)
        print(f"[PASS] calculate_auto_centering dispatcher called successfully.")
        print(f"Count: {count}")
        
        coords = b_data.auto_centered_coords
        if coords and 'fixed_baseline_px' in coords:
            print("[SUCCESS] Metric-aware centering applied successfully via UI dispatcher!")
            print(f"Final Y: {coords['y']}, Final H: {coords['h']}, Base: {coords['fixed_baseline_px']}")
        else:
            print(f"[FAIL] Coords incorrect: {coords}")
            
    except Exception as e:
        print(f"[FAIL] UI call crashed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_ui_centering_flow()
