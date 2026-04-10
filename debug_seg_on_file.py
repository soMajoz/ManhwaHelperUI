import torch
import ultralytics.nn.tasks
from ultralytics import YOLO
import cv2
import os

# Fix for PyTorch 2.6+ specific to Windows/Safe globals
# Monkeypatch torch.load because the whitelist approach is too tedious for debug scripts
_original_load = torch.load
def _safe_load(*args, **kwargs):
    if 'weights_only' not in kwargs:
         kwargs['weights_only'] = False
    return _original_load(*args, **kwargs)
torch.load = _safe_load


model_path = r"manhwa_models/manhwa_segment_v1_large.pt"
image_path = r"debug_ocr/ocr_29647_output.jpg"
output_path = r"debug_ocr/ocr_29647_segmentation_debug.jpg"

if not os.path.exists(model_path):
    print(f"Model not found at {model_path}")
    exit(1)

if not os.path.exists(image_path):
    print(f"Image not found at {image_path}")
    exit(1)

print(f"Loading model: {model_path}")
model = YOLO(model_path)

print(f"Processing image: {image_path}")
results = model.predict(image_path)

if results:
    res = results[0]
    # Plot results on the image
    im_array = res.plot()
    
    print(f"Saving result to: {output_path}")
    cv2.imwrite(output_path, im_array)
    print("Done.")
else:
    print("No results found.")
