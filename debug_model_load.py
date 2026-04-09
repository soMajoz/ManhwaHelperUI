
import sys
import torch
import functools

# Monkeypatch torch.load to default weights_only=False
_original_load = torch.load

@functools.wraps(_original_load)
def _safe_load(*args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _original_load(*args, **kwargs)

torch.load = _safe_load
print("Patched torch.load")

from ultralytics import YOLO

model_path = r"C:\Users\1\PycharmProjects\ManhwaHelperUI\manhwa_models\manhwa_segment_v1_large.pt"
try:
    model = YOLO(model_path)
    print("Model loaded successfully!")
except Exception as e:
    print(f"Model load failed: {e}")
