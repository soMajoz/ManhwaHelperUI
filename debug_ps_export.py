import sys
import os
import win32com.client

# Add project root
sys.path.append(os.getcwd())

from utils.types_struct import BubbleData
from infrastructure.photoshop.jsx_generator import JSXScriptGenerator

def debug_export():
    print("Connecting to Photoshop...")
    try:
        ps_app = win32com.client.GetActiveObject("Photoshop.Application")
    except Exception as e:
        print(f"Could not connect to Photoshop: {e}")
        print("Please open Photoshop and try again.")
        return

    print("Photoshop connected.")
    
    # 1. Generate Script
    generator = JSXScriptGenerator()
    bubble = BubbleData(
        id=999, class_id=0, class_name="debug",
        x=100, y=100, w=300, h=200,
        text_content="Debug Layer",
        
        # Enable usage of detected effects
        stroke_enabled=True,
        stroke_color="#FF0000",
        stroke_width=5.0,
        stroke_opacity=100.0,
        
        glow_enabled=True,
        glow_color="#00FF00",
        glow_size=20.0,
        glow_spread=0.0,
        glow_opacity=100.0
    )
    
    print("Generating JSX...")
    script = generator.generate_text_layer_script(bubble, style=None)
    
    # Save script for inspection
    with open("debug_script.jsx", "w", encoding="utf-8") as f:
        f.write(script)
    print("Saved 'debug_script.jsx'")
    
    # 2. Execute
    print("Executing in Photoshop...")
    try:
        ps_app.DoJavaScript(script)
        print("Execution finished successfully.")
    except Exception as e:
        print(f"\nEXECUTION ERROR:\n{e}")

if __name__ == "__main__":
    debug_export()
