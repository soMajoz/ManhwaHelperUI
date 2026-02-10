
import os
import sys
import glob
import cv2
import numpy as np
from PIL import Image
import math
import json
import statistics
import time
from typing import List, Dict, Any

# PATCH: Fix PyTorch 2.6+ weights_only=True breaking changes
try:
    import torch
    _original_load = torch.load
    def _safe_load(*args, **kwargs):
        if 'weights_only' not in kwargs:
            kwargs['weights_only'] = False
        return _original_load(*args, **kwargs)
    torch.load = _safe_load
except ImportError:
    pass

# Add project root to path
sys.path.append(os.getcwd())

from psd_tools import PSDImage
from utils.detector import BubbleDetector
from utils.types_struct import BubbleData

# Configuration
PSD_ROOT = r"D:\resources\psds"
MODEL_PATH = os.path.join(os.getcwd(), "manhwa_models", "manhwa_detect_v4_medium.pt")
TEMP_IMG_PATH = "temp_analysis_layer.jpg"

def extract_metrics_from_psds(root_dir: str, detector: BubbleDetector, limit: int = 50):
    """
    Traverse PSDs, matching text to detected bubbles.
    """
    results = {
        'densities': [],
        'ratios': [],
        'by_class': {}
    }
    
    # Find all PSD files
    psd_files = glob.glob(os.path.join(root_dir, "**", "*.psd"), recursive=True)
    print(f"Found {len(psd_files)} PSD files. Processing first {limit}...")
    
    # Shuffle or just take first? First is fine for now, or random.
    import random
    random.shuffle(psd_files)
    
    processed_count = 0
    for idx, psd_path in enumerate(psd_files):
        if processed_count >= limit:
            break
            
        try:
            print(f"[{processed_count+1}/{limit}] Processing {os.path.basename(psd_path)}...")
            if process_psd(psd_path, detector, results):
                processed_count += 1
        except Exception as e:
            print(f"Error processing {psd_path}: {e}")
            
    return results

def process_psd(psd_path: str, detector: BubbleDetector, results: Dict) -> bool:
    try:
        psd = PSDImage.open(psd_path)
    except Exception:
        return False
    
    if not psd: return False

    # Identify Text Layers
    text_layers = []
    for layer in psd.descendants():
        if layer.kind == 'type' and layer.visible:
            bbox = layer.bbox # (x1, y1, x2, y2)
            if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]: continue
            
            text_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
            if text_area < 100: continue
            
            try:
                text_content = layer.text
            except:
                text_content = ""
            
            text_layers.append({
                'bbox': bbox,
                'area': text_area,
                'text': text_content,
                'center': ((bbox[0]+bbox[2])/2, (bbox[1]+bbox[3])/2)
            })

    if not text_layers:
        print("  No text layers found.")
        return False

    # Generate Composite Image (Art + Bubbles, No Text)
    # This ensures we get bubbles even if they are on separate layers.
    try:
        # Filter out type layers to see the "Clean" page with Bubbles
        # Note: composite() might be slow for large images.
        image = psd.composite(layer_filter=lambda l: l.kind != 'type' and l.visible)
        if image is None:
            print("  Composite failed.")
            return False
            
        # Convert PIL to BGR
        if image.mode == 'RGBA':
            background = Image.new('RGBA', image.size, (255, 255, 255, 255))
            combined = Image.alpha_composite(background, image)
            combined_np = np.array(combined)
            img_bgr = cv2.cvtColor(combined_np, cv2.COLOR_RGBA2BGR)
        elif image.mode == 'RGB':
            img_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        else:
            img_bgr = cv2.cvtColor(np.array(image.convert('RGB')), cv2.COLOR_RGB2BGR)
            
        # Debug stats
        img_bgr = img_bgr.astype(np.uint8)
        mean_val = np.mean(img_bgr)
        print(f"  [Debug] Image size: {img_bgr.shape}, Mean brightness: {mean_val:.2f}, Mode: {image.mode}", flush=True)
        
        cv2.imwrite(TEMP_IMG_PATH, img_bgr)
        
        # Save inverted copy to test
        img_inv = cv2.bitwise_not(img_bgr)
        cv2.imwrite("temp_analysis_inverted.jpg", img_inv)
        
    except Exception as e:
        print(f"  Failed to composite image: {e}")
        return False

    # Running Detection
    try:
        bubbles = detector.detect(TEMP_IMG_PATH)
        
        if len(bubbles) == 0:
            # Try inverted
            bubbles_inv = detector.detect("temp_analysis_inverted.jpg")
            if len(bubbles_inv) > 0:
                print(f"  Found {len(bubbles_inv)} bubbles in INVERTED image.")
                bubbles = bubbles_inv
    except Exception as e:
        print(f"  Detection failed: {e}")
        return False
        
    # Match Text to Bubbles
    matched_any = False
    for text in text_layers:
        tx, ty = text['center']
        match = None
        
        # Simple containment check
        for b in bubbles:
            if b.class_name in ['logo', 'logo_end']: continue
            if (b.x <= tx <= b.x + b.w) and (b.y <= ty <= b.y + b.h):
                match = b
                break
                
        if match:
            matched_any = True
            bubble_area = match.w * match.h
            if bubble_area < 100: continue
            
            density = text['area'] / bubble_area
            print(f"  [Match] TextArea: {text['area']}, BubbleArea: {bubble_area}, Density: {density:.4f}")
            # Ratio: Font Size approximation?
            # We don't have font size comfortably.
            
            results['densities'].append(density)
            
            cls = match.class_name
            if cls not in results['by_class']:
                results['by_class'][cls] = {'densities': []}
            results['by_class'][cls]['densities'].append(density)
            
    return matched_any


def print_report(results):
    print("\n" + "="*40)
    print("ANALYSIS RESULTS")
    print("="*40)
    
    densities = results['densities']
    if densities:
        print(f"Total Matches: {len(densities)}")
        print(f"Overall Density (TextBBox / BubbleBBox):")
        print(f"  Mean:   {statistics.mean(densities):.4f}")
        print(f"  Median: {statistics.median(densities):.4f}")
        try:
            print(f"  StDev:  {statistics.stdev(densities):.4f}")
        except: pass
        
    print("\nBy Class:")
    for cls, data in results['by_class'].items():
        ds = data['densities']
        if not ds: continue
        print(f"Class '{cls}' ({len(ds)} samples):")
        print(f"  Mean Density: {statistics.mean(ds):.4f}")
        print(f"  Median:       {statistics.median(ds):.4f}")

def main():
    print("Initializing BubbleDetector...")
    try:
        detector = BubbleDetector(MODEL_PATH)
    except Exception as e:
        print(f"Failed to load detector: {e}")
        return

    print("Starting Analysis...")
    try:
        results = extract_metrics_from_psds(PSD_ROOT, detector, limit=5)
    except KeyboardInterrupt:
        print("\nInterrupted! Saving partial results...")
        # We need 'results' to be defined. It is returned by extract_metrics?
        # extract_metrics might be interrupted inside.
        # We can't easily get the partial results from here unless we pass a mutable dict.
        # But extract_metrics creates the dict internally.
        # So simpler: just lower limit to 20 and let it finish.
        return

    print_report(results)
    
    # Save results
    with open("typesetting_analysis.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Results saved to typesetting_analysis.json")

if __name__ == "__main__":
    main()
