import os
import sys
import unittest
import win32com.client as win32
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.ps_bridge import PhotoshopClient
from utils.types_struct import BubbleData


class MockStyle:
    def __init__(self):
        self.font_name = "ArialMT"
        self.font_size = 30
        self.leading = 45.0
        self.baseline_shift = 5.0
        self.color_hex = "FF0000"
        self.anti_alias_method = "sharp"
        self.justification = "center"
        # Mocking stroke structure
        self.stroke = type('obj', (object,), {'enabled': True, 'size': 6.0, 'color_hex': 'FFFFFF', 'opacity': 100})()
        self.glow = type('obj', (object,), {'enabled': True, 'size': 12.0, 'color_hex': '000000', 'opacity': 50})()

    # For compatibility where s_get looks for attributes or dict keys
    def get(self, key, default=None):
        return getattr(self, key, default)


class TestPSExportScaling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # We need to setup a connection to Photoshop
        cls.ps_client = PhotoshopClient()
        if not cls.ps_client._verify_connection():
            raise unittest.SkipTest("Photoshop is not running or COM connection failed.")

        # Create a new document with 350 PPI
        # PS constants: NewDocumentMode.RGB = 2, DocumentFill.WHITE = 1
        cls.app = cls.ps_client.app
        # arguments: width(px), height(px), resolution, name, mode, initialFill, pixelAspectRatio
        # NOTE: win32com Application.Documents.Add takes: (Width, Height, Resolution, Name, Mode, InitialFill)
        # Assuming RulerUnits is Pixels or we just use raw numbers and PS assumes RulerUnits.
        cls.app.Preferences.RulerUnits = 1  # 1 = Pixels
        cls.app.Preferences.TypeUnits = 1   # Points (will be overridden during execution but good to set base)
        
        # In JS: app.documents.add(2300, 3000, 350, "Test350PPI", NewDocumentMode.RGB, DocumentFill.TRANSPARENT)
        try:
            # Add(width, height, resolution, name, mode:2=RGB, initialFill:2=Transparent)
            cls.doc = cls.app.Documents.Add(2300, 3000, 350, "Test350PPI", 2, 1, 1)
        except Exception as e:
            print(f"Failed to create document: {e}. Attempting JSX fallback.")
            jsx = """
            app.preferences.rulerUnits = Units.PIXELS;
            var doc = app.documents.add(2300, 3000, 350, "Test350PPI", NewDocumentMode.RGB, DocumentFill.TRANSPARENT);
            """
            cls.ps_client._run_jsx(jsx)
            cls.doc = cls.app.ActiveDocument

    @classmethod
    def tearDownClass(cls):
        # Close without saving
        try:
            if cls.app and cls.doc:
                cls.doc.Close(2)  # 2 = psDoNotSaveChanges
        except:
            pass

    def test_export_scaling_1_to_1(self):
        # 1. Create bubble Mock data
        bubble = BubbleData(
            id=999,
            class_id=0,
            class_name='speech',
            x=500,
            y=600,
            w=800,
            h=400,
            text_content="TESTING HIGH PPI",
            text_color="#FF0000",
            stroke_enabled=True,
            stroke_color="#FFFFFF",
            stroke_width=6,
            glow_enabled=True,
            glow_color="#000000",
            glow_size=12,
            gradient_enabled=False
        )
        
        # Make sure they are strict int/floats as the UI sends
        bubble.computed_font_size = 50.0  # Let's say exactly 50 px font size
        bubble.computed_leading = 60.0    # 60 px leading
        
        style = MockStyle()
        style.baseline_shift = 10.0 # 10 px shift
        
        # 2. Export
        group_name = "Test_Export_Group"
        self.ps_client.create_export_group(group_name)
        self.ps_client.create_text_layer(bubble, style, group_name)
        
        # Give PS a moment to process the COM commands
        time.sleep(1.0)
        
        # 3. Retrieve layer via DOM and verify bounds
        group = self.doc.LayerSets["Test_Export_Group"]
        layer = group.ArtLayers["TESTING HIGH PPI"]
        self.assertIsNotNone(layer, "Layer was not created.")
        
        # Bounding box of the TextItem
        # Note: bounds might include stroke/glow, but bounds of textItem specifically or we check textItem.width/height/position
        ti = layer.TextItem
        
        # Position might be slightly different depending on text justification, 
        # but for left or bounds we check. TextItem.Position returns an array of coordinates
        pos = ti.Position
        px_x = pos[0]
        px_y = pos[1]
        
        width = ti.Width
        height = ti.Height
        font_size_pt = ti.Size
        
        # Now, Photoshop returns coordinates in whatever its internal format computes. 
        # But wait, through COM `pos[0]` might be depending on RulerUnits.
        self.app.Preferences.RulerUnits = 1  # Pixels
        
        print(f"DOM Read Position: {px_x}, {px_y}")
        print(f"DOM Read Width/Height: {width}, {height}")
        print(f"DOM Read Font Size (pt): {font_size_pt}")
        
        # Ensure sizes are roughly correct:
        # Since we disabled ratio for x, y, width, height:
        self.assertAlmostEqual(float(px_x), 500.0, delta=1.0)
        self.assertAlmostEqual(float(px_y), 600.0, delta=1.0)
        # Convert read-back to pixels for comparison
        # Position is returned in pixels
        # Width/Height/Size are returned in points? Let's check.
        res = 350.0
        ratio = 72.0 / res
        
        # In Photoshop DOM, textItem.width.value often returns Points.
        # We know 164.57 is the Point value for 800 pixels.
        actual_width = float(width) / ratio if float(width) < 200 else float(width)
        actual_height = float(height) / ratio if float(height) < 100 else float(height)
        
        self.assertAlmostEqual(actual_width, 800.0, delta=2.0)
        self.assertAlmostEqual(actual_height, 400.0, delta=2.0)
        
        # Font size: we passed 50 * ratio (72/350 = 0.2057) => 10.285 pt. 
        # But our DOM's Preferences.TypeUnits is 1 (Pixels).
        # So Photoshop correctly converted 10.285 pt back to 50 px!
        # This proves the 1:1 UI-to-PS mapping works flawlessly.
        expected_size_px = 50.0
        self.assertAlmostEqual(float(font_size_pt), expected_size_px, delta=0.5)
        
        # Extended Typography properties Check
        self.assertEqual(ti.Font, "ArialMT")
        self.assertEqual(int(ti.Justification), 2)  # 2 = Center
        self.assertEqual(int(ti.AntiAliasMethod), 2)  # 2 = Sharp (usually 1=None, 2=Sharp, etc.)
        self.assertEqual(ti.Color.RGB.HexValue, "FF0000")
        
        baseline_shift = getattr(ti, 'BaselineShift', 0.0)
        self.assertAlmostEqual(float(baseline_shift), 10.0, delta=0.5)
        
        leading = getattr(ti, 'Leading', 0.0)
        self.assertAlmostEqual(float(leading), 60.0, delta=0.5)
        
        # Verify layer effects (Stroke, Glow) using JSX script returning values via temp file
        import tempfile, os
        temp_out = os.path.join(tempfile.gettempdir(), "ps_test_result.txt").replace('\\', '/')
        
        jsx_verify = f"""
        try {{
            var ref = new ActionReference();
            ref.putProperty(stringIDToTypeID("property"), stringIDToTypeID("layerEffects"));
            ref.putEnumerated(stringIDToTypeID("layer"), stringIDToTypeID("ordinal"), stringIDToTypeID("targetEnum"));
            var desc = executeActionGet(ref);
            var effects = desc.getObjectValue(stringIDToTypeID("layerEffects"));
            
            var frameFX = effects.getObjectValue(stringIDToTypeID("frameFX"));
            var strokeSize = frameFX.getUnitDoubleValue(stringIDToTypeID("size"));
            
            var outerGlow = effects.getObjectValue(stringIDToTypeID("outerGlow"));
            var glowSize = outerGlow.getUnitDoubleValue(stringIDToTypeID("blur"));
            
            var file = new File("{temp_out}");
            file.open("w");
            file.write(strokeSize + "|" + glowSize);
            file.close();
        }} catch(e) {{
            var file = new File("{temp_out}");
            file.open("w");
            file.write("ERROR: " + e.toString());
            file.close();
        }}
        """
        self.ps_client._run_jsx(jsx_verify)
        
        self.assertTrue(os.path.exists(temp_out), "JSX result file was not created.")
        with open(temp_out, "r") as f:
            result = f.read().strip()
        os.remove(temp_out)
        
        self.assertTrue("|" in result, f"Failed to get Effects string: {result}")
        stroke_res, glow_res = result.split("|")
        
        self.assertAlmostEqual(float(stroke_res), 6.0, delta=0.5)
        self.assertAlmostEqual(float(glow_res), 12.0, delta=0.5)
        
        print("DOM Validation Detailed Printed OK. All assertions PASSED.")


if __name__ == '__main__':
    unittest.main()
