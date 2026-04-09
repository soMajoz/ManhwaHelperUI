
import sys
import torch
import functools
import importlib

# 1. Monkeypatch torch.load
_original_load = torch.load

@functools.wraps(_original_load)
def _safe_load(*args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _original_load(*args, **kwargs)

torch.load = _safe_load
print("Patched torch.load")

# 2. Patch loss classes (inline version of legacy_loss_patch for simplicity in debug)
try:
    import ultralytics.utils.loss as loss_module
    import torch.nn as nn

    class BCEDiceLoss(nn.Module):
        def __init__(self): super().__init__()
        def forward(self, pred, target): return torch.tensor(0.0)

    class DFLoss(nn.Module):
        def __init__(self, reg_max=16): 
            super().__init__()
            self.reg_max = reg_max
        def forward(self, pred, target): return torch.tensor(0.0)

    class MultiChannelDiceLoss(nn.Module):
        def __init__(self): super().__init__()
        def forward(self, pred, target): return torch.tensor(0.0)

    if not hasattr(loss_module, 'BCEDiceLoss'):
        loss_module.BCEDiceLoss = BCEDiceLoss
        print("Patched BCEDiceLoss")
    if not hasattr(loss_module, 'DFLoss'):
        loss_module.DFLoss = DFLoss
        print("Patched DFLoss")
    if not hasattr(loss_module, 'MultiChannelDiceLoss'):
        loss_module.MultiChannelDiceLoss = MultiChannelDiceLoss
        print("Patched MultiChannelDiceLoss")

except Exception as e:
    print(f"Patching failed: {e}")

from ultralytics import YOLO

model_path = r"C:\Users\1\PycharmProjects\ManhwaHelperUI\manhwa_models\manhwa_segment_v1_large.pt"
try:
    model = YOLO(model_path)
    print(f"Model loaded successfully! {model}")
except Exception as e:
    print(f"Model load failed: {e}")
