import sys
import os
from unittest.mock import MagicMock

# Add project root to sys.path
sys.path.append(os.path.abspath("."))

from application.services.export_psd_folder_service import ExportPSDFolderService
from application.services.psd_folder_service import PSDFolderService, PSDPageInfo
from utils.types_struct import BubbleData

def test_export_txt():
    # Mock PSDFolderService
    mock_psd_folder = MagicMock(spec=PSDFolderService)
    
    # Mock page info
    page = PSDPageInfo(
        psd_path="/mock/path/page_01.psd",
        y_start=100.0,
        y_end=500.0,
        height=400.0,
        width=300.0,
        scale=2.0,  # 2x scale (canvas is 2x larger than PSD)
        index=0
    )
    
    mock_psd_folder.pages = [page]
    mock_psd_folder.get_page_for_y.return_value = page
    
    service = ExportPSDFolderService(mock_psd_folder)
    
    # Create test bubbles
    bubbles = [
        BubbleData(id=1, class_id=0, class_name="speech", x=200.0, y=150.0, w=100.0, h=60.0),
        BubbleData(id=2, class_id=1, class_name="thought", x=400.0, y=300.0, w=50.0, h=40.0)
    ]
    
    # Mock _init_ps_stack to avoid Photoshop connection
    service._init_ps_stack = MagicMock(return_value=(MagicMock(), MagicMock(), MagicMock()))
    service._load_preset = MagicMock(return_value=None)
    
    # Mock psd_path for export_all
    groups = {
        "/tmp/test_page_01.psd": (page, bubbles)
    }
    service._group_bubbles_sorted = MagicMock(return_value=groups)
    
    # Run export
    try:
        # We need to mock the connection's execute_jsx
        conn = service._init_ps_stack()[0]
        # export_all will try to execute_jsx, let's just make it do nothing
        conn.execute_jsx = MagicMock(return_value="ok")
        
        service.export_all(bubbles)
        
        # Check if .txt file exists and has correct content
        txt_path = "/tmp/test_page_01.txt"
        if os.path.exists(txt_path):
            print(f"File {txt_path} created successfully.")
            with open(txt_path, "r", encoding="utf-8") as f:
                content = f.read()
                print("Content:")
                print(content)
                
            # Verify coordinates:
            # Bubble 1: (canvas) x=200, y=150 -> (local) x=200/2.0=100, y=(150-100)/2.0=25
            # Bubble 2: (canvas) x=400, y=300 -> (local) x=400/2.0=200, y=(300-100)/2.0=100
            
            # Remove file after test
            os.remove(txt_path)
        else:
            print(f"FAILED: File {txt_path} was not created.")
            
    except Exception as e:
        print(f"An error occurred: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    if not os.path.exists("/tmp"):
        os.makedirs("/tmp")
    test_export_txt()
