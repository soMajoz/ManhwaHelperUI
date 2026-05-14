from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from psd_tools import PSDImage

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tests.experimental_bubble_superellipse_preview import (
    create_contact_sheet,
    create_page_overlay,
    fit_preview,
    refine_bubble_superellipse,
    write_page_artifacts,
)


SEPARATOR = "-" * 80
IMAGE_EXTENSIONS = {".psd"}


@dataclass
class TxtBubble:
    id: int
    class_name: str
    x: float
    y: float
    w: float
    h: float
    confidence: float = 1.0
    original_text: str = ""
    stored_original_text: str = ""
    formed_text: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the standalone superellipse experiment on PSD bottom layers using TXT bbox metadata."
    )
    parser.add_argument("--input", required=True, help="Folder with PSD/TXT pairs.")
    parser.add_argument("--output", required=True, help="Folder for preview artifacts.")
    parser.add_argument("--pages", nargs="*", default=None, help="Optional page stems like 01 02 03.")
    parser.add_argument("--limit-crops", type=int, default=8, help="Max crop cards per page.")
    return parser.parse_args()


def list_page_stems(root: Path, explicit_pages: list[str] | None) -> list[str]:
    if explicit_pages:
        stems = [Path(name).stem for name in explicit_pages]
        return stems

    stems = sorted(p.stem for p in root.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    return stems


def parse_txt_metadata(txt_path: Path) -> list[TxtBubble]:
    text = txt_path.read_text(encoding="utf-8", errors="replace")
    blocks = [block.strip() for block in text.split(SEPARATOR) if block.strip()]

    parsed: list[TxtBubble] = []
    for block in blocks:
        fields: dict[str, str] = {}
        current_key: str | None = None
        buffer: list[str] = []

        def flush_buffer() -> None:
            nonlocal buffer, current_key
            if current_key is None:
                return
            fields[current_key] = "\n".join(buffer).rstrip()
            buffer = []

        for raw_line in block.splitlines():
            line = raw_line.rstrip("\n")
            if ": " in line:
                key, value = line.split(": ", 1)
                if key in {"id", "class", "x", "y", "w", "h"}:
                    flush_buffer()
                    current_key = key
                    buffer = [value]
                    continue
            if line.endswith(":") and line[:-1] in {"original_text", "stored_original_text", "formed_text"}:
                flush_buffer()
                current_key = line[:-1]
                buffer = []
                continue
            buffer.append(line)
        flush_buffer()

        try:
            parsed.append(
                TxtBubble(
                    id=int(float(fields["id"])),
                    class_name=str(fields["class"]).strip(),
                    x=float(fields["x"]),
                    y=float(fields["y"]),
                    w=float(fields["w"]),
                    h=float(fields["h"]),
                    original_text=fields.get("original_text", ""),
                    stored_original_text=fields.get("stored_original_text", ""),
                    formed_text=fields.get("formed_text", ""),
                )
            )
        except KeyError:
            continue

    return parsed


def export_bottom_layer(psd_path: Path, output_png_path: Path) -> np.ndarray:
    psd = PSDImage.open(str(psd_path))
    if len(psd) == 0:
        raise RuntimeError(f"No layers in PSD: {psd_path}")

    bottom_layer = psd[0]
    pil_image = bottom_layer.topil()
    if pil_image is None:
        raise RuntimeError(f"Could not rasterize bottom layer for: {psd_path}")
    pil_image = pil_image.convert("RGB")
    pil_image.save(output_png_path)
    return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    originals_dir = output_dir / "originals"
    originals_dir.mkdir(parents=True, exist_ok=True)

    stems = list_page_stems(input_dir, args.pages)
    if not stems:
        raise SystemExit("No PSD pages found.")

    summary: dict[str, object] = {
        "input": str(input_dir),
        "pages": [],
    }

    for stem in stems:
        psd_path = input_dir / f"{stem}.psd"
        txt_path = input_dir / f"{stem}.txt"
        if not psd_path.exists() or not txt_path.exists():
            continue

        original_png_path = originals_dir / f"{stem}_bottom_layer.png"
        page_bgr = export_bottom_layer(psd_path, original_png_path)
        txt_bubbles = parse_txt_metadata(txt_path)

        refined_items = []
        for bubble in txt_bubbles:
            refined = refine_bubble_superellipse(page_bgr, bubble)
            if refined is not None:
                refined_items.append(refined)

        page_meta = write_page_artifacts(
            page_path=psd_path,
            page_bgr=page_bgr,
            refined_items=refined_items,
            output_dir=output_dir,
            limit_crops=args.limit_crops,
        )
        page_meta["txt_count"] = len(txt_bubbles)
        page_meta["original_png_path"] = str(original_png_path)
        summary["pages"].append(page_meta)

        print(
            f"[psd-txt-superellipse] {stem}: txt={len(txt_bubbles)} refined={len(refined_items)} "
            f"original={original_png_path}"
        )

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[psd-txt-superellipse] summary -> {summary_path}")


if __name__ == "__main__":
    main()
