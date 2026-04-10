import sys
import os
import math
from typing import List, Any

# Add project root to path
sys.path.insert(0, os.getcwd())

from application.services.text_form_service import TextFormService, BubbleData
from infrastructure.photoshop.photoshop_client_adapter import PhotoshopClientAdapter
from utils.text_presets import TextStyle, StrokeSettings, GlowSettings, GradientSettings, TitlePreset

class MockPresetManager:
    def __init__(self, style_map):
        self.style_map = style_map
    def get_preset(self, name):
        # Always return a TitlePreset that has our specific styles
        preset = TitlePreset(name=name)
        preset.styles = self.style_map
        return preset

def run_multi_test():
    adapter = PhotoshopClientAdapter()
    service = TextFormService()

    # Define 15 test cases: (text, font_name, class_name)
    test_cases = [
        ("HELLO WORLD", "2v_CCWildWordsRoman", "speech"), # Caps, no descenders
        ("hello world, how are you?", "2v_CCWildWordsRoman", "speech"), # Mixed, descenders
        ("AAAAAAARRRRRGH!!!", "ZudJuice", "screams"), # Scream
        ("Wait... what was that?", "v_BottleRocketBB", "square"), # Square box
        ("тихий шепот...", "asinastra", "speech_background"), # Cyrillic
        ("Дерзкий заголовок!", "Ritalin", "background"), # Bold Cyrillic
        ("СИСТЕМНОЕ СООБЩЕНИЕ", "BigNoodleTitlingRUSbyDaymarius", "system"), # Tall caps
        ("Радио-эфир 101.5", "ADomIno", "radio"), # Numbers/symbols
        ("Я никогда не сдамся!", "midas_speech", "speech"), # Speech
        ("УМРИ!!!", "midas_screams", "screams"), # Scream
        ("CHAPTER 1: BEGINNING", "BebasNeue-Regular", "square"), # Tall
        ("Friendly reminder: coding is fun.", "ShantellSans-Regular", "speech_background"), # Hand
        ("p, g, q, y, j, f", "2v_CCWildWordsRoman", "speech"), # Descender test
        ("THE QUICK BROWN FOX", "2v_CCWildWordsRoman", "speech"), # Ascender test
        ("1234567890!@#$%^&*()", "ZudJuice", "screams") # Symbols
    ]

    # Create styles for each case
    style_map = {}
    for i, (text, font, cls) in enumerate(test_cases):
        style_map[f"case_{i}"] = TextStyle(
            font_name=font,
            font_size=40.0 if "screams" not in cls else 60.0,
            color_hex="000000",
            justification="center",
            line_spacing=1.2 # standard
        )

    mock_pm = MockPresetManager(style_map)

    # Grid settings for a large document
    # Coordinate system: Photoshop usually works in px
    cols = 3
    cell_w = 1000
    cell_h = 800
    margin = 100

    bubbles = []
    for i, (text, font, cls) in enumerate(test_cases):
        row = i // cols
        col = i % cols
        
        # We define a "bubble" bounding box in the grid
        x1 = margin + col * cell_w
        y1 = margin + row * cell_h
        x2 = x1 + cell_w - margin
        y2 = y1 + cell_h - margin
        
        bubble = BubbleData(
            id=1000 + i,
            text=text,
            x1=x1, y1=y1, x2=x2, y2=y2,
            class_name=f"case_{i}" # Map to our specific style
        )
        bubbles.append(bubble)

    print(f"Running form for {len(bubbles)} bubbles...")
    service.run_form_for_bubbles(bubbles, mock_pm, "TestPreset")

    print("Exporting to Photoshop...")
    for i, b in enumerate(bubbles):
        # Explicitly pass style for safety
        style = style_map[f"case_{i}"]
        print(f"[{i+1}/15] Exporting: '{b.text}' ({style.font_name})")
        adapter.export_text_layer(b, style)

    print("\nDONE! All 15 tests should be visible in Photoshop.")

if __name__ == "__main__":
    run_multi_test()
