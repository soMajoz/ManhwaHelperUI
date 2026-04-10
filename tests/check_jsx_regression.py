import sys
import os
import dataclasses
from typing import Any, List, Optional, Dict

# Mocking parts of the system
sys.path.insert(0, os.getcwd())

@dataclasses.dataclass
class BubbleData:
    id: int = 999
    x: float = 100
    y: float = 200
    w: float = 500
    h: float = 400
    text_content: str = "Regression Test"
    auto_centered_coords: Dict[str, Any] = dataclasses.field(default_factory=dict)
    font_family: str = "Arial"
    font_size: float = 20
    alignment: str = 'center'
    color_hex: str = "FF0000"
    text_color: str = "#FF0000" # Added this
    glow_enabled: bool = False
    gradient_enabled: bool = False
    stroke_enabled: bool = False
    small_caps: bool = False
    tracking: int = 0
    leading_ratio: float = 1.2
    stroke_size: float = 0
    stroke_color: str = "#000000"
    anti_alias_method: str = "sharp"

from infrastructure.photoshop.jsx_generator import JSXScriptGenerator
from utils.text_presets import TextStyle, StrokeSettings, GlowSettings, GradientSettings

def test_jsx_regression():
    gen = JSXScriptGenerator()
    bubble = BubbleData()
    bubble.auto_centered_coords = {
        'x': 100, 'y': 205, 'w': 500, 'h': 40, 'fixed_baseline_px': 15.0
    }
    
    style = TextStyle(
        font_name="ArialMT",
        font_size=20.0,
        color_hex="FF0000"
    )
    
    jsx = gen.generate_text_layer_script(bubble, style)
    
    expected_fragments = [
        "app.preferences.rulerUnits = Units.PIXELS",
        "var x = 100",
        "var y = 205",
        "var h = 40",
        "Fixed First Baseline",
        "fixedBlPt = 15.0000",
        "app.preferences.rulerUnits = originalRuler"
    ]
    
    print("\n--- JSX REGRESSION CHECK ---")
    for fragment in expected_fragments:
        if fragment in jsx:
            print(f"[PASS] Found '{fragment}'")
        else:
            print(f"[FAIL] Missing '{fragment}'")
            return False
            
    print("--- SUCCESS: JSX Generator is intact and metric-ready ---")
    return True

if __name__ == "__main__":
    if not test_jsx_regression():
        sys.exit(1)
