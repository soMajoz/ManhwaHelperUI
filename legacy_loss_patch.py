# -*- coding: utf-8 -*-
"""
Патч для загрузки старых моделей ultralytics с отсутствующими классами loss
"""

import torch
import torch.nn as nn


class BCEDiceLoss(nn.Module):
    """Legacy BCEDiceLoss class for old models"""
    def __init__(self):
        super().__init__()
    
    def forward(self, pred, target):
        return torch.tensor(0.0)


class DFLoss(nn.Module):
    """Legacy DFLoss class for old models"""
    def __init__(self, reg_max=16):
        super().__init__()
        self.reg_max = reg_max
    
    def forward(self, pred, target):
        return torch.tensor(0.0)


class MultiChannelDiceLoss(nn.Module):
    """Legacy MultiChannelDiceLoss class for old models"""
    def __init__(self):
        super().__init__()
    
    def forward(self, pred, target):
        return torch.tensor(0.0)


def patch_ultralytics_losses():
    """Добавляет legacy классы в ultralytics.utils.loss"""
    try:
        import ultralytics.utils.loss as loss_module
        
        # Добавляем missing классы
        if not hasattr(loss_module, 'BCEDiceLoss'):
            loss_module.BCEDiceLoss = BCEDiceLoss
            print("[Patch] Added BCEDiceLoss to ultralytics.utils.loss")
        
        if not hasattr(loss_module, 'DFLoss'):
            loss_module.DFLoss = DFLoss
            print("[Patch] Added DFLoss to ultralytics.utils.loss")
        
        if not hasattr(loss_module, 'MultiChannelDiceLoss'):
            loss_module.MultiChannelDiceLoss = MultiChannelDiceLoss
            print("[Patch] Added MultiChannelDiceLoss to ultralytics.utils.loss")
        
        return True
    except Exception as e:
        print(f"[Patch] Failed to patch ultralytics.utils.loss: {e}")
        return False
