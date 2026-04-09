
import sys
import os
import tempfile
# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.ps_bridge import PhotoshopClient

def extract_layer_info():
    print("--- EXTRACTING LAYER INFO FROM PHOTOSHOP ---")
    ps_client = PhotoshopClient()
    if not ps_client._verify_connection():
        print("ERROR: Photoshop not found.")
        return

    # JSX to get detailed info about the active layer
    jsx = """
    (function() {
        try {
            var doc = app.activeDocument;
            var layer = doc.activeLayer;
            
            if (layer.kind != LayerKind.TEXT) {
                var f = new File(Folder.temp + "/ps_layer_info.txt");
                f.open("w");
                f.write("ERROR: Active layer is not a text layer.");
                f.close();
                return;
            }

            var ti = layer.textItem;
            
            // Basic geometry
            var boxW = ti.width.as('px');
            var boxH = ti.height.as('px');
            var contents = ti.contents;
            var font = ti.font;
            
            // Typography (first character attributes as representative)
            // Note: Photoshop might use different properties depending on version/context
            var size = 0;
            var leading = 0;
            var tracking = 0;
            var baselineShift = 0;
            var autoLeading = false;
            
            // Try to get character attributes
            // This can be complex if there are multiple styles, we just take the first range
            // Or try to allow simpler access if available directly on textItem (limited)
            try {
                size = ti.size.as('pt');
            } catch(e) { size = -1; }
            
            try {
                if (ti.useAutoLeading) {
                    autoLeading = true;
                    leading = "AUTO"; 
                } else {
                    leading = ti.leading.as('pt');
                }
            } catch(e) { leading = -1; }
            
            try {
                tracking = ti.tracking;
            } catch(e) { tracking = 0; }
            
            try {
                baselineShift = ti.baselineShift.as('pt');
            } catch(e) { baselineShift = 0; }
            
            // Raster bounds to see "ink"
            // Duplicate to rasterize safely
            var clone = layer.duplicate();
            var bounds = [0,0,0,0];
            try {
                clone.rasterize(RasterizeType.ENTIRELAYER);
                bounds[0] = clone.bounds[0].as('px');
                bounds[1] = clone.bounds[1].as('px');
                bounds[2] = clone.bounds[2].as('px');
                bounds[3] = clone.bounds[3].as('px');
            } catch(e) {
                // empty layer?
            }
            clone.remove();
            
            var inkTop = bounds[1];
            var inkBottom = bounds[3];
            var inkHeight = inkBottom - inkTop;
            
            // Layer bounds (Text Box position)
            // The textItem position is tricky. textItem.position gives baseline of first line? 
            // Or top-left? It depends on point text vs paragraph text.
            // For Paragraph text (which we use), bounds should be usable.
            var layerBounds = [layer.bounds[0].as('px'), layer.bounds[1].as('px'), layer.bounds[2].as('px'), layer.bounds[3].as('px')];
            // However, layer.bounds often includes effects. 
            // Let's trust the rasterize bounds for ink.
            
            // Construct report
            var report = "REPORT" + 
                "|Content=" + contents + 
                "|Font=" + font + 
                "|Size=" + size + 
                "|Leading=" + leading + 
                "|AutoLeading=" + autoLeading + 
                "|Tracking=" + tracking + 
                "|BaselineShift=" + baselineShift + 
                "|BoxW=" + boxW + 
                "|BoxH=" + boxH + 
                "|InkTop=" + inkTop + 
                "|InkBottom=" + inkBottom + 
                "|InkHeight=" + inkHeight;

            var f = new File(Folder.temp + "/ps_layer_info.txt");
            f.open("w");
            f.write(report);
            f.close();
        
        } catch(e) {
            var f = new File(Folder.temp + "/ps_layer_info.txt");
            f.open("w");
            f.write("ERROR: " + e.message);
            f.close();
        }
    })();
    """

    ps_client._run_jsx(jsx)

    # Read result
    temp_file = os.path.join(tempfile.gettempdir(), "ps_layer_info.txt")
    if os.path.exists(temp_file):
        with open(temp_file, "r") as f:
            data = f.read()
        print(f"PS Data: {data}")
        
        # Parse for cleaner output
        if data.startswith("REPORT|"):
            parts = data.split("|")
            for p in parts:
                print(p)
    else:
        print("No report file found.")

if __name__ == "__main__":
    extract_layer_info()
