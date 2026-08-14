"""Create reviewer cards for PSD-derived exact masks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


COLOURS = np.array([[0, 0, 0], [40, 220, 255], [0, 180, 255], [255, 90, 210], [255, 80, 70]], np.uint8)


def main() -> None:
    p = argparse.ArgumentParser(); p.add_argument("--data", type=Path, required=True); p.add_argument("--output", type=Path, required=True); p.add_argument("--count", type=int, default=25); args = p.parse_args()
    records = json.loads((args.data / "manifest.json").read_text(encoding="utf-8")); args.output.mkdir(parents=True, exist_ok=True)
    # Traverse source bubble groups first, cycling the requested variant.  A
    # review set thus covers many dialogues/pages before it repeats a bubble,
    # while still exposing every language/effect family.
    groups: dict[tuple[str, str], dict[str, dict]] = {}
    for record in records:
        key = (str(record.get("psd", "")), str(record.get("layer_id", "")))
        groups.setdefault(key, {})[str(record.get("variant", "original"))] = record
    group_values = [groups[key] for key in sorted(groups)]
    variants = sorted({variant for group in group_values for variant in group})
    selected = []
    for index in range(min(args.count, len(records))):
        group = group_values[index % len(group_values)]
        desired = variants[index % len(variants)]
        selected.append(group.get(desired) or group[sorted(group)[index % len(group)]])
    for index, record in enumerate(selected):
        label = cv2.imread(str(Path(record["sample"]) / "masks" / "label.png"), cv2.IMREAD_GRAYSCALE)
        art = cv2.imread(str(Path(record["sample"]) / "input.png"), cv2.IMREAD_COLOR)
        overlay = art.copy(); valid_label = np.minimum(label, len(COLOURS) - 1); colour = COLOURS[valid_label]; active = (label > 0) & (label < 255); overlay[active] = cv2.addWeighted(art[active], .42, colour[active], .58, 0)
        card = np.hstack((art, overlay)); title = f"{index + 1}: {record['name']} | {record.get('variant', 'original')} | {record['effects']}"; cv2.putText(card, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 3, cv2.LINE_AA); cv2.putText(card, "source                         mask: text=yellow, stroke=orange, double=pink, glow=red", (8, 48), cv2.FONT_HERSHEY_SIMPLEX, .42, (255,255,255), 1, cv2.LINE_AA)
        cv2.imwrite(str(args.output / f"{index + 1:02d}.png"), card)
    # A compact 5x5 overview is convenient for a first visual audit; each
    # full-resolution card remains beside it for inspecting individual ink.
    thumb_w, thumb_h = 480, 160
    sheet = np.full((thumb_h * 5, thumb_w * 5, 3), 32, np.uint8)
    for index in range(len(selected)):
        card = cv2.imread(str(args.output / f"{index + 1:02d}.png"), cv2.IMREAD_COLOR)
        if card is None: continue
        thumbnail = cv2.resize(card, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
        row, column = divmod(index, 5)
        sheet[row * thumb_h:(row + 1) * thumb_h, column * thumb_w:(column + 1) * thumb_w] = thumbnail
    cv2.imwrite(str(args.output / "contact_sheet.png"), sheet)
    print(f"wrote {len(selected)} cards to {args.output}")

if __name__ == "__main__": main()
