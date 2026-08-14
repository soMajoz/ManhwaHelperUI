"""Rebuild flattened labels from retained physical Photoshop renders."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from .psd_exact import labels, support


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = json.loads((args.source / "manifest.json").read_text(encoding="utf-8"))
    images = args.output / "images"
    masks = args.output / "masks"
    images.mkdir(parents=True, exist_ok=True)
    masks.mkdir(parents=True, exist_ok=True)
    accepted = []
    for row in rows:
        sample = Path(str(row.get("sample", "")))
        full = cv2.imread(str(sample / "render" / "full.png"), cv2.IMREAD_COLOR)
        background = cv2.imread(str(sample / "render" / "background.png"), cv2.IMREAD_COLOR)
        plain = cv2.imread(str(sample / "render" / "body.png"), cv2.IMREAD_COLOR)
        if full is None or background is None or plain is None:
            continue
        visible = support(full, background)
        body = support(plain, background)
        mask = labels(
            visible,
            body,
            tuple(str(effect).lower() for effect in row.get("effects", ())),
            row.get("augment"),
            full,
        )
        sample_id = f"psd_{len(accepted):06d}"
        source_image = args.source / "images" / f"{row['id']}.png"
        if source_image.exists():
            shutil.copy2(source_image, images / f"{sample_id}.png")
        else:
            cv2.imwrite(str(images / f"{sample_id}.png"), full)
        cv2.imwrite(str(masks / f"{sample_id}.png"), mask)
        accepted.append({**row, "id": sample_id, "physical_contrast_labels": True})

    (args.output / "manifest.json").write_text(json.dumps(accepted, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output / "dataset.json").write_text(json.dumps({
        "classes": ["background", "text", "stroke", "double_stroke", "glow"],
        "source": str(args.source),
        "samples": len(accepted),
        "labelling": "physical Photoshop raster with body/stroke colour contrast",
    }, indent=2), encoding="utf-8")
    print(f"relabelled {len(accepted)} / {len(rows)} samples")


if __name__ == "__main__":
    main()
