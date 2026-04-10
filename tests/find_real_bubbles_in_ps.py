
import sys
import os
import cv2
import numpy as np

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from infrastructure.photoshop.photoshop_client_adapter import PhotoshopClientAdapter
from utils.detector import BubbleDetector
from utils.types_struct import BubbleData

def find_bubbles():
    print("--- REAL WORLD BUBBLE DETECTION ---")
    
    # 1. Connect to Photoshop
    ps = PhotoshopClientAdapter()
    if not ps.connect():
        print("Error: Could not connect to Photoshop")
        return

    doc_name = ps.get_active_document_name()
    print(f"Active Document: {doc_name}")
    
    # 2. Get Snapshot
    tmp_png = os.path.join("tmp", "ps_snapshot.png")
    if not os.path.exists("tmp"):
        os.makedirs("tmp")
    
    print(f"Saving snapshot to {tmp_png}...")
    ps.save_screenshot(tmp_png)
    
    # 3. Detect
    model_path = os.path.join(os.getcwd(), "manhwa_models", "manhwa_detect_v4_medium.pt")
    print(f"Loading detector with {model_path}...")
    detector = BubbleDetector(model_path)
    
    print("Running detection...")
    bubbles = detector.detect(tmp_png)
    
    print(f"\nFound {len(bubbles)} bubbles:")
    for b in bubbles:
        print(f"Bubble {b.id}: x={b.x}, y={b.y}, w={b.w}, h={b.h}, conf={b.confidence:.2f}")
        
    if not bubbles:
        print("No bubbles found on current screen. Make sure bubbles are visible and not too small.")

if __name__ == "__main__":
    find_bubbles()
