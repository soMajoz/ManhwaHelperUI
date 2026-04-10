import os

# Mock the transformation logic from ExportPSDFolderService
def _to_local_bubble(bubble, page):
    # This is a simplified version of the logic in export_psd_folder_service.py
    # x, y, w, h
    local_x = bubble['x'] / page['scale']
    local_y = (bubble['y'] - page['y_start']) / page['scale']
    local_w = max(10.0, bubble['w'] / page['scale'])
    local_h = max(10.0, bubble['h'] / page['scale'])
    return {'id': bubble['id'], 'x': local_x, 'y': local_y, 'w': local_w, 'h': local_h}

def test_logic():
    psd_path = "page_01.psd"
    page = {'scale': 2.0, 'y_start': 100.0}
    page_bubbles = [
        {'id': 1, 'x': 200.0, 'y': 150.0, 'w': 100.0, 'h': 60.0},
        {'id': 2, 'x': 400.0, 'y': 300.0, 'w': 50.0, 'h': 40.0}
    ]
    
    txt_path = os.path.splitext(psd_path)[0] + ".txt"
    print(f"Target txt path: {txt_path}")
    
    lines = []
    for b in page_bubbles:
        lb = _to_local_bubble(b, page)
        line = f"{lb['id']}: x={lb['x']:.1f}, y={lb['y']:.1f}, w={lb['w']:.1f}, h={lb['h']:.1f}"
        lines.append(line)
        print(line)

    # Verification:
    # 1: x=200/2=100, y=(150-100)/2=25, w=100/2=50, h=60/2=30
    # 2: x=400/2=200, y=(300-100)/2=100, w=50/2=25, h=40/2=20
    
    assert lines[0] == "1: x=100.0, y=25.0, w=50.0, h=30.0"
    assert lines[1] == "2: x=200.0, y=100.0, w=25.0, h=20.0"
    print("Logic verified successfully.")

if __name__ == "__main__":
    test_logic()
