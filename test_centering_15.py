import sys
import os
from typing import List, Any, Dict, Optional

# Add project root to path
sys.path.insert(0, os.getcwd())

from application.services.text_form_service import run_form_for_bubbles
from utils.types_struct import BubbleData
from infrastructure.photoshop.photoshop_client_adapter import PhotoshopClientAdapter
from utils.text_presets import TextStyle, TitlePreset, full_default_text_style

class MockPresetManager:
    def __init__(self, style_map: Dict[str, TextStyle]):
        self.style_map = style_map
    def get_preset(self, name: str) -> TitlePreset:
        preset = TitlePreset(name=name)
        preset.styles = self.style_map
        return preset

def run_15_tests():
    adapter = PhotoshopClientAdapter()
    
    # 0. Connect explicitly
    print("Connecting to Photoshop...")
    if not adapter.connect():
        print("ERROR: Could not connect to Photoshop. Is it open?")
        return

    # 1. Create a new document in Photoshop
    create_doc_jsx = """
    (function() {
        app.documents.add(UnitValue(3500, "px"), UnitValue(5500, "px"), 72, "Centering_Test_15", NewDocumentMode.RGB, DocumentFill.WHITE);
    })();
    """
    print("Creating new document 'Centering_Test_15' in Photoshop...")
    adapter.execute_jsx(create_doc_jsx)

    # 2. Define 15 test cases
    test_cases = [
        ("HELLO WORLD", "2v_CCWildWordsRoman", "speech"),
        ("hello world, how are you?", "2v_CCWildWordsRoman", "speech"),
        ("AAAAAAARRRRRGH!!!", "ZudJuice", "screams"),
        ("Wait... what was that?", "v_BottleRocketBB", "square"),
        ("тихий шепот...", "asinastra", "speech_background"),
        ("Дерзкий заголовок!", "Ritalin", "background"),
        ("СИСТЕМНОЕ СООБЩЕНИЕ", "BigNoodleTitlingRUSbyDaymarius", "system"),
        ("Радио-эфир 101.5", "ADomIno", "radio"),
        ("Я никогда не сдамся!", "midas_speech", "speech"),
        ("УМРИ!!!", "midas_screams", "screams"),
        ("CHAPTER 1: BEGINNING", "BebasNeue-Regular", "square"),
        ("Friendly reminder: coding is fun.", "ShantellSans-Regular", "speech_background"),
        ("p, g, q, y, j, f", "2v_CCWildWordsRoman", "speech"),
        ("THE QUICK BROWN FOX", "2v_CCWildWordsRoman", "speech"),
        ("1234567890!@#$%^&*()", "ZudJuice", "screams")
    ]

    # Create style map for MockPresetManager
    style_map = {"default": full_default_text_style()}
    for i, (text, font, cls) in enumerate(test_cases):
        style_map[f"case_{i}"] = TextStyle(
            font_name=font,
            font_size=45.0 if "screams" not in cls else 65.0,
            color_hex="000000",
            justification="center",
            leading="auto"
        )
    
    pm = MockPresetManager(style_map)

    # 3. Create BubbleData objects in a grid
    cols = 3
    cell_w = 1100
    cell_h = 1000
    margin_x = 100
    margin_y = 100

    bubbles = []
    for i, (text, font, cls) in enumerate(test_cases):
        row = i // cols
        col = i % cols
        
        bx1 = margin_x + col * cell_w
        by1 = margin_y + row * cell_h
        bw = cell_w - 200
        bh = cell_h - 200
        
        bubble = BubbleData(
            id=3000 + i,
            class_id=i,
            class_name=f"case_{i}",
            x=float(bx1),
            y=float(by1),
            w=float(bw),
            h=float(bh),
            text_content=text,
            font_family=font
        )
        bubbles.append(bubble)

    # 4. Run form for bubbles
    print(f"Generating layouts for {len(bubbles)} bubbles...")
    run_form_for_bubbles(bubbles, pm, "TestPreset", dpi=72.0)

    # 5. Export to Photoshop
    print("Exporting layers...")
    for i, b in enumerate(bubbles):
        st = style_map[f"case_{i}"]
        print(f"[{i+1}/15] Exporting '{b.text_content}' ({st.font_name})")
        adapter.create_text_layer(b, st)

    print("\nSUCCESS! Document 'Centering_Test_15' created in Photoshop.")

if __name__ == "__main__":
    run_15_tests()
