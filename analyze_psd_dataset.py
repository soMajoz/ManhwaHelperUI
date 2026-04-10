import os
import random
import json
import cv2
import numpy as np
from psd_tools import PSDImage
from psd_tools.api.layers import TypeLayer, Group
from typing import List, Dict, Any, Tuple
from tqdm import tqdm
import sys
import tempfile
import torch
import ultralytics.nn.tasks

# --- MONKEYPATCH TORCH.LOAD for PyTorch 2.6+ ---
_original_torch_load = torch.load
def safe_torch_load(*args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _original_torch_load(*args, **kwargs)
torch.load = safe_torch_load
# -----------------------------------------------

# Adjust imports to project structure
sys.path.append(os.path.dirname(__file__))

# Import Bubble Detector
try:
    from utils.detector import BubbleDetector
except ImportError:
    print("Warning: utils.detector not found.", flush=True)
    BubbleDetector = None

OUTPUT_JSON = "psd_analysis_results.json"
OUTPUT_HTML = "psd_analysis_review.html"
PSD_ROOT = r"D:\resources\psds"
SAMPLE_SIZE = 200 # PRODUCTION SIZE
CROP_SIZE = 1280

def safe_print(msg):
    try:
        print(msg)
    except UnicodeEncodeError:
        print(msg.encode('ascii', 'replace').decode('ascii'))

def get_psd_files(root: str) -> List[str]:
    psd_files = []
    for dirpath, _, filenames in os.walk(root):
        for f in filenames:
            if f.lower().endswith(('.psd', '.psb')):
                psd_files.append(os.path.join(dirpath, f))
    return psd_files

def get_layers(psd: PSDImage) -> Tuple[Any, List[TypeLayer]]:
    all_layers = list(psd.descendants())
    
    # Find base layer: Largest visible pixel layer
    base_candidate = None
    max_area = 0
    
    for layer in all_layers:
        if not layer.is_visible():
            continue
        if layer.kind == 'type':
            continue
        if layer.kind == 'group':
            continue
        
        # Check area
        bbox = layer.bbox
        if not bbox: continue
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        area = w * h
        if area > max_area:
            max_area = area
            base_candidate = layer

    text_layers = []
    for layer in all_layers:
        if not layer.is_visible():
            continue
        if layer.kind == 'type':
            text = layer.text
            if not text or len(text) < 2:
                continue
            if "logo" in layer.name.lower() or "credit" in layer.name.lower():
                continue
            text_layers.append(layer)
            
    return base_candidate, text_layers

def crop_from_canvas(psd, base_layer, center_x, center_y, size=1280):
    width, height = psd.width, psd.height
    half = size // 2
    
    x1 = max(0, center_x - half)
    y1 = max(0, center_y - half)
    x2 = min(width, x1 + size)
    y2 = min(height, y1 + size)
    
    cw, ch = x2-x1, y2-y1
    crop_img = np.zeros((ch, cw, 3), dtype=np.uint8) + 255 # White background
    
    try:
         if hasattr(base_layer, 'topil'):
             layer_img_pil = base_layer.topil()
         else:
             layer_img_pil = base_layer.composite()
    except:
         return None, 0, 0

    if not layer_img_pil:
        return None, 0, 0

    layer_img = np.array(layer_img_pil)
    
    if layer_img.ndim == 3:
        if layer_img.shape[2] == 4:
            img_bgr = cv2.cvtColor(layer_img[:, :, :3], cv2.COLOR_RGB2BGR)
            layer_img = img_bgr 
        elif layer_img.shape[2] == 3:
            layer_img = cv2.cvtColor(layer_img, cv2.COLOR_RGB2BGR)
    
    lx, ly = base_layer.left, base_layer.top
    lw, lh = layer_img.shape[1], layer_img.shape[0]
    
    ix1 = max(x1, lx)
    iy1 = max(y1, ly)
    ix2 = min(x2, lx + lw)
    iy2 = min(y2, ly + lh)
    
    if ix2 > ix1 and iy2 > iy1:
        sx1 = ix1 - lx
        sy1 = iy1 - ly
        sx2 = sx1 + (ix2 - ix1)
        sy2 = sy1 + (iy2 - iy1)
        
        dx1 = ix1 - x1
        dy1 = iy1 - y1
        dx2 = dx1 + (ix2 - ix1)
        dy2 = dy1 + (iy2 - iy1)
        
        try:
             crop_img[dy1:dy2, dx1:dx2] = layer_img[sy1:sy2, sx1:sx2]
        except Exception as e:
             pass

    return crop_img, x1, y1

def main():
    print(f"Scanning {PSD_ROOT}...")
    all_psds = get_psd_files(PSD_ROOT)
    print(f"Found {len(all_psds)} PSD files.")
    
    if not all_psds:
        print("No PSDs found. Exiting.")
        return

    sample_psds = random.sample(all_psds, min(len(all_psds), SAMPLE_SIZE))
    
    model_path = os.path.join(os.path.dirname(__file__), "manhwa_models", "manhwa_detect_v4_medium.pt")
    
    detector = None
    if BubbleDetector and os.path.exists(model_path):
        try:
             detector = BubbleDetector(model_path)
             print(f"Detector initialized with {model_path}")
        except Exception as e:
             print(f"Failed to init detector: {e}")
    else:
        print(f"Detector NOT initialized. Path={model_path}")

    results = []
    
    print("Processing PSDs...")
    for psd_path in tqdm(sample_psds):
        # safe_print(f"Processing {os.path.basename(psd_path)}")
        try:
            psd = PSDImage.open(psd_path)
            base_layer, text_layers = get_layers(psd)
            
            if not base_layer:
                continue

            for text_layer in text_layers:
                text_content = text_layer.text
                
                font_size = 0.0
                try:
                    if 'StyleRun' in text_layer.engine_dict:
                        run = text_layer.engine_dict['StyleRun']['RunArray'][0]
                        font_size_val = run['StyleSheet']['StyleSheetData']['FontSize']
                        font_size = float(font_size_val)
                except:
                    pass
                
                bbox = text_layer.bbox
                if not bbox: continue
                
                tx1, ty1, tx2, ty2 = bbox
                cx, cy = (tx1+tx2)//2, (ty1+ty2)//2
                
                crop, off_x, off_y = crop_from_canvas(psd, base_layer, cx, cy, 1280)
                
                if crop is None:
                    continue

                detections = []
                if detector:
                    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                        tmp_path = tmp.name
                    
                    cv2.imwrite(tmp_path, crop)
                    
                    try:
                        # Redirect stdout to devnull to silence detector logging
                        # Actually SAHI logs to stdout.
                        bubbles_data = detector.detect(tmp_path)
                        detections = bubbles_data
                    except Exception as e:
                        pass
                    finally:
                        if os.path.exists(tmp_path):
                            try: os.remove(tmp_path)
                            except: pass

                tbx1, tby1 = tx1 - off_x, ty1 - off_y
                tbx2, tby2 = tx2 - off_x, ty2 - off_y
                
                text_area = max(0, tbx2 - tbx1) * max(0, tby2 - tby1)
                
                best_iou = 0.0
                best_bubble = None
                
                if detections:
                    for b in detections:
                        bx1, by1 = b.x, b.y
                        bx2, by2 = b.x + b.w, b.y + b.h
                        
                        ix1 = max(tbx1, bx1)
                        iy1 = max(tby1, by1)
                        ix2 = min(tbx2, bx2)
                        iy2 = min(tby2, by2)
                        
                        iw = max(0, ix2 - ix1)
                        ih = max(0, iy2 - iy1)
                        inter_area = iw * ih
                        
                        containment = inter_area / text_area if text_area > 1 else 0
                        
                        if containment > best_iou:
                            best_iou = containment
                            best_bubble = b
                
                if best_bubble and best_iou > 0.4:
                    safe_print(f"Match found in {os.path.basename(psd_path)}: IoU={best_iou:.2f} Font={font_size}")
                    bx1, by1 = best_bubble.x, best_bubble.y
                    bx2, by2 = bx1 + best_bubble.w, by1 + best_bubble.h
                    bubble_area = best_bubble.w * best_bubble.h
                    cls_name = best_bubble.class_name
                    
                    safe_name = "".join(c for c in text_layer.name if c.isalnum() or c in (' ', '_', '-')).strip()
                    # Use os.path.splitext to handle both .psd and .psb
                    root_name = os.path.splitext(os.path.basename(psd_path))[0]
                    img_filename = f"{root_name}_{safe_name}_{random.randint(1000, 9999)}.jpg"
                    img_rel_path = f"analysis_crops/{img_filename}"
                    img_abs_path = os.path.join("analysis_crops", img_filename)
                    
                    os.makedirs("analysis_crops", exist_ok=True)
                    vis_img = crop.copy()
                    
                    cv2.rectangle(vis_img, (int(bx1), int(by1)), (int(bx2), int(by2)), (0, 0, 255), 2)
                    cv2.putText(vis_img, f"{cls_name} {int(bubble_area)}px", (int(bx1), int(by1)-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1)
                    
                    cv2.rectangle(vis_img, (int(tbx1), int(tby1)), (int(tbx2), int(tby2)), (255, 0, 0), 2)
                    cv2.putText(vis_img, f"Text {float(font_size):.1f}pt", (int(tbx1), int(tby2)+15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,0,0), 1)
                    
                    cv2.imwrite(img_abs_path, vis_img)
                    
                    results.append({
                        "psd": os.path.basename(psd_path),
                        "text_layer": text_layer.name,
                        "text_content": text_content[:100],
                        "font_size": float(font_size),
                        "font_name": "Unknown",
                        "bubble_class": cls_name,
                        "bubble_area": float(bubble_area),
                        "text_len": len(text_content),
                        "iou": float(best_iou),
                        "img_path": img_rel_path
                    })
                    
        except Exception as e:
            # safe_print(f"Failed {psd_path}: {e}")
            continue

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    html_content = """
    <html>
    <head>
        <title>PSD Analysis Review</title>
        <style>
            body { font-family: sans-serif; background: #222; color: #eee; }
            img { max_width: 300px; height: auto; border: 1px solid #555; }
            .row { display: flex; flex-wrap: wrap; gap: 20px; }
            .card { background: #333; padding: 10px; border-radius: 5px; width: 320px; }
            .meta { font_size: 0.9em; color: #aaa; margin-top: 5px; }
        </style>
    </head>
    <body>
    """
    html_content += f"<h1>PSD Analysis Results ({len(results)} matches)</h1>"
    html_content += '<div class="row">'
    
    for res in results[:100]:
        html_content += f"""
        <div class="card">
            <img src="{res['img_path']}" loading="lazy" />
            <div class="meta">
                <b>Font:</b> {res['font_size']} pt<br>
                <b>Area:</b> {int(res['bubble_area'])} px²<br>
                <b>Text Len:</b> {res['text_len']}<br>
                <b>PSD:</b> {res['psd']}<br>
                <b>Text:</b> {res['text_content']}
            </div>
        </div>
        """
        
    html_content += """
        </div>
    </body>
    </html>
    """
    
    with open(OUTPUT_HTML, "w", encoding="utf-8") as f:
        f.write(html_content)
        
    print(f"Processed {len(results)} matches. Review at {OUTPUT_HTML}")

if __name__ == "__main__":
    main()
