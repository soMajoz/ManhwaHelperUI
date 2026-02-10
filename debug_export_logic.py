
import sys
import os

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from unittest.mock import MagicMock
sys.modules["PyQt6"] = MagicMock()
sys.modules["PyQt6.QtCore"] = MagicMock()
sys.modules["PyQt6.QtGui"] = MagicMock()
sys.modules["PyQt6.QtWidgets"] = MagicMock()
sys.modules["UI"] = MagicMock()
sys.modules["UI.dialogs"] = MagicMock()
sys.modules["application.services.detection_service"] = MagicMock()
sys.modules["utils.conflict_resolver"] = MagicMock()

from application.services.text_form_service import calculate_auto_centering

class MockBubbleData:
    def __init__(self, x, y, w, h, text):
        self.id = "debug_1"
        self.x = x
        self.y = y
        self.w = w
        self.h = h
        self.text_content = text
        self.class_name = "speech"
        self.computed_font_size = 48.0 # Large enough
        self.auto_centered_coords = {}
        self.detected_shape = "rectangle" # Simple

class MockBubble:
    def __init__(self, data):
        self.bubble_data = data

def test_export_logic():
    print("--- Testing Export Logic ---")
    
    # 1. Wide bubble, short text
    # Should result in much smaller width if strict centering is applied
    bubble_data = MockBubbleData(100, 100, 800, 400, "Short")
    bubble = MockBubble(bubble_data)
    
    # Mock PresetManager
    preset_manager = MagicMock()
    preset_mock = MagicMock()
    style_mock = MagicMock()
    style_mock.font_name = "Arial" # System font usually
    style_mock.font_size = 48.0
    preset_mock.get_style_merged.return_value = style_mock
    preset_manager.get_preset.return_value = preset_mock
    
    # We need a real font path for shaper to work.
    # Windows Arial is usually at C:\Windows\Fonts\arial.ttf
    # We can mock _resolve_font_path in text_form_service or just ensuring it returns a valid path
    # Let's mock the internal resolver if possible, or just rely on system font presence.
    
    # Run
    try:
        calculate_auto_centering([bubble], preset_manager, "Default")
    except Exception as e:
        print(f"Error running logic: {e}")
        import traceback
        traceback.print_exc()
        return

    coords = bubble_data.auto_centered_coords
    print(f"Original Bubble: w={bubble_data.w}, h={bubble_data.h}")
    if coords:
        print(f"Auto-Centered:   w={coords.get('w', 'N/A')}, h={coords.get('h', 'N/A')}, x={coords.get('x', 'N/A')}, y={coords.get('y', 'N/A')}")
        
        # Check if W is significantly smaller
        if coords.get('w', 9999) < 600:
             print("SUCCESS: Width shrunk to text.")
        else:
             print("FAILURE: Width did not shrink (still wide).")
             
        # Check if H is reasonable (font size 48, so ~50-60px height)
        h = coords.get('h', 9999)
        if 40 < h < 100:
             print(f"SUCCESS: Height is tight ({h}px).")
        else:
             print(f"FAILURE: Height is loose or wrong ({h}px).")
    else:
        print("FAILURE: No auto-centered coords generated.")

if __name__ == "__main__":
    test_export_logic()
