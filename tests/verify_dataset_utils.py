import numpy as np
import cv2
import os
import sys

# Add project root to sys.path
sys.path.append(os.getcwd())

from utils.types_struct import BubbleData
from utils.dataset_utils import DatasetSaver

def test_dataset_utils_float():
    print("Testing DatasetSaver with float coordinates...")
    
    # Create a dummy image
    img = np.zeros((1000, 1000, 3), dtype=np.uint8)
    
    # Create a bubble with float coordinates that would trigger padding
    # CROP_SIZE is 1280, so half is 640.
    # If center is at (10.5, 10.5), crop_x1 will be 10.5 - 640 = -629.5
    # pad_left will be max(0, -(-629.5)) = 629.5 (FLOAT)
    bubble = BubbleData(
        id=1,
        class_id=0,
        class_name="bubble",
        x=10.5,
        y=10.5,
        w=50.2,
        h=30.8,
        confidence=0.9
    )
    
    saver = DatasetSaver()
    
    try:
        crop, coords = saver.create_centered_crop(img, bubble)
        print(f"Success! Crop shape: {crop.shape}")
        print(f"BBox in crop: {coords}")
        
        # Check if coordinates in crop are floats (this is fine)
        # Check if crop shape is correct (CROP_SIZE x CROP_SIZE)
        assert crop.shape == (1280, 1280, 3), f"Expected (1280, 1280, 3), got {crop.shape}"
        
        print("Logic verification PASSED.")
    except Exception as e:
        print(f"FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    test_dataset_utils_float()
