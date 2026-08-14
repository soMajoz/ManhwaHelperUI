"""Flatten exact PSD extraction samples into the training layout."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .text_variants import _valid_translation


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-body-pixels", type=int, default=80)
    args = parser.parse_args()
    manifest = args.source / "manifest.json"
    if manifest.exists():
        records = json.loads(manifest.read_text(encoding="utf-8"))
    else:
        # Extraction writes one complete sample atomically before the final
        # manifest, so a long Photoshop run can already be trained on.
        records = []
        for folder in sorted(args.source.glob("sample_*")):
            meta = folder / "meta.json"
            if meta.exists():
                records.append(json.loads(meta.read_text(encoding="utf-8")))
    images, masks = args.output / "images", args.output / "masks"
    images.mkdir(parents=True, exist_ok=True); masks.mkdir(parents=True, exist_ok=True)
    accepted=[]
    for index, record in enumerate(records):
        folder = Path(record["sample"])
        image = cv2.imread(str(folder / "input.png"), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(folder / "masks" / "label.png"), cv2.IMREAD_GRAYSCALE)
        variant = str(record.get("variant", ""))
        language = variant.rsplit("_", 1)[-1]
        replacement = str(record.get("replacement") or "")
        if replacement and language in {"ru", "en", "ko"} and not _valid_translation(replacement, language):
            continue
        if image is None or mask is None or np.count_nonzero(mask == 1) < args.min_body_pixels:
            continue
        stem=f"psd_{len(accepted):06d}"
        cv2.imwrite(str(images / f"{stem}.png"), image)
        cv2.imwrite(str(masks / f"{stem}.png"), mask)
        accepted.append({"id":stem,**record})
    (args.output / "manifest.json").write_text(json.dumps(accepted,ensure_ascii=False,indent=2),encoding="utf-8")
    (args.output / "dataset.json").write_text(json.dumps({"classes":["background","text","stroke","double_stroke","glow"],"source":str(args.source),"samples":len(accepted)},indent=2),encoding="utf-8")
    print(f"accepted {len(accepted)} / {len(records)} PSD-derived samples")

if __name__ == "__main__": main()
