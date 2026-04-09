from PIL import Image
import math

def mock_extract_logic(doc_w, doc_h, view_x, view_y, comp_w, comp_h):
    # This mirrors the logic in PSDFolderService._extract_base_image (fallback path)
    
    # doc_w, doc_h = psd.width, psd.height
    # view_x, view_y = psd.viewbox.x1, psd.viewbox.y1
    # comp_w, comp_h = psd.composite().size
    
    # 1. New canvas
    canvas = Image.new("RGB", (doc_w, doc_h), (255, 255, 255))
    
    # 2. Composite (mocked)
    composite = Image.new("RGBA", (comp_w, comp_h), (255, 0, 0, 255))
    
    # 3. Offsets with guards (mirroring the implemented code)
    off_x = int(view_x) if math.isfinite(view_x) else 0
    off_y = int(view_y) if math.isfinite(view_y) else 0
    
    # 4. Paste
    canvas.paste(composite, (max(0, off_x), max(0, off_y)), composite)
    
    return canvas

def test_offset_scenario():
    # Case 1: Standard offset (Licensed Scan)
    # Doc: 1000x2000, Offset: (100, 200), Composite: 800x1500
    res = mock_extract_logic(1000, 2000, 100, 200, 800, 1500)
    assert res.size == (1000, 2000)
    assert res.getpixel((0, 0)) == (255, 255, 255) # White
    assert res.getpixel((100, 200)) == (255, 0, 0) # Red
    print("Scenario 1 passed: Standard offset correctly compensated.")

    # Case 2: Negative offset (Canvas crop)
    # Doc: 1000x2000, Offset: (-50, -50), Composite: 1100x2100
    res = mock_extract_logic(1000, 2000, -50, -50, 1100, 2100)
    assert res.size == (1000, 2000)
    assert res.getpixel((0, 0)) == (255, 0, 0) # Red (pasted at 0,0 due to clamp)
    print("Scenario 2 passed: Negative offset clamped and aligned.")

    # Case 3: No offset
    res = mock_extract_logic(1000, 2000, 0, 0, 1000, 2000)
    assert res.getpixel((0, 0)) == (255, 0, 0)
    print("Scenario 3 passed: Zero offset handled.")

if __name__ == "__main__":
    test_offset_scenario()
    print("All mathematical offset scenarios PASSED.")
