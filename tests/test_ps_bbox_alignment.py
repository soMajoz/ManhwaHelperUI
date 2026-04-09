import win32com.client
import os
import sys

def main():
    try:
        app = win32com.client.Dispatch('Photoshop.Application')
    except Exception as e:
        print(f"Photoshop not found: {e}")
        return

    # Create a new document: 800x800, 72 PPI
    # Use the active document as requested by the user
    try:
        doc = app.activeDocument
        print(f"Using active document: {doc.Name}")
    except Exception as e:
        print("Please open a document in Photoshop first.")
        return

    jsx_script = """
    (function(){
        app.preferences.rulerUnits = Units.PIXELS;
        app.preferences.typeUnits = TypeUnits.POINTS;

        var doc = app.activeDocument;
        var ratio = 72 / doc.resolution;

        var layer = doc.artLayers.add();
        layer.kind = LayerKind.TEXT;
        layer.name = "TestText";

        var ti = layer.textItem;
        ti.kind = TextType.PARAGRAPHTEXT;
        
        // Exact 100, 100, 200, 100 box
        ti.position = [new UnitValue(100 * ratio, 'pt'), new UnitValue(100 * ratio, 'pt')];
        ti.width = new UnitValue(200 * ratio, 'pt');
        ti.height = new UnitValue(100 * ratio, 'pt');
        
        ti.size = new UnitValue(30 * ratio, 'pt');
        ti.font = "ArialMT";
        ti.contents = "Hello World";
        ti.justification = Justification.LEFT;
        
        var bounds = layer.bounds;
        return bounds[0].value + "," + bounds[1].value + "," + bounds[2].value + "," + bounds[3].value;
    })();
    """
    
    result = app.DoJavaScript(jsx_script)
    print(f"Box set to    : [100.0, 100.0, 300.0, 200.0]")
    
    if result:
        vals = [float(x) for x in result.split(",")]
        # vals are [Left, Top, Right, Bottom]
        print(f"Layer ink bounds: {vals}")
        
    # Let's also check a centered text
    jsx_script2 = """
    (function(){
        app.preferences.rulerUnits = Units.PIXELS;
        app.preferences.typeUnits = TypeUnits.POINTS;

        var doc = app.activeDocument;
        var ratio = 72 / doc.resolution;

        var layer = doc.artLayers.add();
        layer.kind = LayerKind.TEXT;
        layer.name = "TestTextCenter";

        var ti = layer.textItem;
        ti.kind = TextType.PARAGRAPHTEXT;
        
        // Exact 400, 400, 200, 100 box
        ti.position = [new UnitValue(400 * ratio, 'pt'), new UnitValue(400 * ratio, 'pt')];
        ti.width = new UnitValue(200 * ratio, 'pt');
        ti.height = new UnitValue(100 * ratio, 'pt');
        
        ti.size = new UnitValue(30 * ratio, 'pt');
        ti.font = "ArialMT";
        ti.contents = "Centered Text";
        ti.justification = Justification.CENTER;
        
        var bounds = layer.bounds;
        return bounds[0].value + "," + bounds[1].value + "," + bounds[2].value + "," + bounds[3].value + "|" +
               ti.position[0].value + "," + ti.position[1].value + "|" +
               ti.width.value + "," + ti.height.value;
    })();
    """
    result2 = app.DoJavaScript(jsx_script2)
    print(f"\nCenter Box set to: x=400, y=400, w=200, h=100")
    if result2:
        b_str, p_str, wh_str = result2.split("|")
        print(f"Layer ink bounds  : {[float(x) for x in b_str.split(',')]}")
        print(f"Layer ti.position : {[float(x) for x in p_str.split(',')]}")
        print(f"Layer ti.wh       : {[float(x) for x in wh_str.split(',')]}")

if __name__ == '__main__':
    main()
