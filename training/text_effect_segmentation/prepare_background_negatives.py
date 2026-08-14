"""Build exact hard-negative samples from Photoshop's text-hidden renders."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True, help="Flattened PSD pack whose manifest retains exact sample paths.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    rows = json.loads((args.source / "manifest.json").read_text(encoding="utf-8"))
    # Every language/style variant of a layer has the same text-hidden page
    # background. Keep one exact negative per source layer.
    unique: dict[tuple[str, str], dict] = {}
    for row in rows:
        key = (str(row.get("psd", "")), str(row.get("layer_id", "")))
        candidate = Path(str(row.get("sample", ""))) / "render" / "background.png"
        if key not in unique and candidate.exists():
            unique[key] = row

    selected = list(unique.values())[: args.limit or None]
    images = args.output / "images"
    masks = args.output / "masks"
    images.mkdir(parents=True, exist_ok=True)
    masks.mkdir(parents=True, exist_ok=True)
    manifest = []
    for row in selected:
        background = Path(str(row["sample"])) / "render" / "background.png"
        image = cv2.imread(str(background), cv2.IMREAD_COLOR)
        if image is None:
            continue
        sample_id = f"negative_{len(manifest):06d}"
        shutil.copy2(background, images / f"{sample_id}.png")
        cv2.imwrite(str(masks / f"{sample_id}.png"), np.zeros(image.shape[:2], np.uint8))
        manifest.append({
            **row,
            "id": sample_id,
            "variant": "background_negative",
            "augment": None,
            "effects": [],
            "negative": True,
            "background_source": str(background),
        })

    (args.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output / "dataset.json").write_text(json.dumps({
        "classes": ["background", "text", "stroke", "double_stroke", "glow"],
        "source": str(args.source),
        "samples": len(manifest),
        "kind": "exact_text_hidden_background_negatives",
    }, indent=2), encoding="utf-8")
    print(f"prepared {len(manifest)} exact background negatives")


if __name__ == "__main__":
    main()
