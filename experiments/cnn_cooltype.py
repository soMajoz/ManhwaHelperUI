# -*- coding: utf-8 -*-
"""Spatial glyph-tile corrector with leave-one-font-out validation."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from experiments.cooltype_compat_lab import GLYPH_GRID_TEXT, PHASE_COUNT, _boundary_agreement, render_local_glyph_phase_grid
from utils.font_registry import get_font_path

W, H = 80, 70


def load_tiles(reference_path: Path, font_name: str):
    ref = np.asarray(Image.open(reference_path).convert("RGBA"))[:, :, 3]
    local = render_local_glyph_phase_grid(get_font_path(font_name), 30.0, 72.0)
    inputs, targets = [], []
    xx = np.linspace(-1, 1, W, dtype=np.float32)[None, :].repeat(H, 0)
    yy = np.linspace(-1, 1, H, dtype=np.float32)[:, None].repeat(W, 1)
    for phase in range(PHASE_COUNT):
        for glyph in range(len(GLYPH_GRID_TEXT)):
            x1, x2 = glyph*W, (glyph+1)*W; y1, y2 = phase*H, (phase+1)*H
            src = local[y1:y2, x1:x2].astype(np.float32)/255.0
            channels = np.stack([src, np.full_like(src, math.sin(phase*2*math.pi/64)), np.full_like(src, math.cos(phase*2*math.pi/64)), xx, yy])
            inputs.append(channels); targets.append((ref[y1:y2, x1:x2] > 0).astype(np.float32)[None])
    return torch.from_numpy(np.asarray(inputs)), torch.from_numpy(np.asarray(targets))


class Corrector(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(5, 32, 5, padding=2), nn.SiLU(),
            nn.Conv2d(32, 48, 3, padding=1), nn.SiLU(),
            nn.Conv2d(48, 48, 3, padding=1), nn.SiLU(),
            nn.Conv2d(48, 24, 3, padding=1), nn.SiLU(),
            nn.Conv2d(24, 1, 1),
        )

    def forward(self, x): return self.net(x)


def metrics(probabilities: np.ndarray, targets: np.ndarray, inputs: np.ndarray, threshold: float):
    matches = tests = inter = union = 0
    kernel = np.ones((5, 5), np.uint8)
    for probability, target, source in zip(probabilities, targets, inputs):
        region = cv2.dilate((source[0] > 0).astype(np.uint8), kernel) > 0
        candidate = (probability[0] >= threshold) & region; reference = target[0] > 0
        m, t = _boundary_agreement(reference, candidate); matches += m; tests += t
        inter += int(np.count_nonzero(reference & candidate)); union += int(np.count_nonzero(reference | candidate))
    return {"collision_decision_agreement": matches/tests, "binary_iou": inter/union}


def main():
    root = Path("tmp/cooltype_glyph_grid")
    train_specs = [
        ("photoshop_smooth.png", "2v_CCWildWordsRoman"),
        ("photoshop_arial_smooth.png", "ArialMT"),
        ("photoshop_comic_smooth.png", "ComicSansMS"),
        ("photoshop_impact_smooth.png", "Impact"),
        ("photoshop_verdana_smooth.png", "Verdana"),
    ]
    train = [load_tiles(root/file, name) for file, name in train_specs]
    x_train, y_train = torch.cat([x for x, _ in train]), torch.cat([y for _, y in train])
    x_val, y_val = load_tiles(root/"photoshop_times_smooth.png", "TimesNewRomanPSMT")
    x_test, y_test = load_tiles(root/"photoshop_georgia_smooth.png", "Georgia")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Corrector().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=48, shuffle=True)
    for _ in range(35):
        model.train()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            region = torch.nn.functional.max_pool2d(x[:, :1], 5, stride=1, padding=2) > 0
            loss_map = torch.nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none", pos_weight=torch.tensor(2.0, device=device))
            loss = loss_map[region].mean()
            optimizer.zero_grad(); loss.backward(); optimizer.step()
    model.eval()
    def predict(x):
        chunks=[]
        with torch.no_grad():
            for start in range(0, len(x), 64): chunks.append(torch.sigmoid(model(x[start:start+64].to(device))).cpu().numpy())
        return np.concatenate(chunks)
    val_prob, test_prob = predict(x_val), predict(x_test)
    thresholds = np.linspace(0.1, 0.95, 18)
    sweep = [{"threshold":float(t), **metrics(val_prob,y_val.numpy(),x_val.numpy(),float(t))} for t in thresholds]
    selected=max(sweep,key=lambda r:(r["collision_decision_agreement"],r["binary_iou"]))
    report={"train_fonts":[name for _,name in train_specs],"validation_font":"TimesNewRomanPSMT","held_out_font":"Georgia","selected_on_validation":selected,"heldout":metrics(test_prob,y_test.numpy(),x_test.numpy(),selected["threshold"])}
    out=Path("tmp/cnn_cooltype");out.mkdir(parents=True,exist_ok=True);(out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__ == "__main__": main()
