from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tests.experimental_psd_txt_superellipse_preview import (
    export_bottom_layer,
    list_page_stems,
    parse_txt_metadata,
)
from tests.experimental_scream_mask_preview import refine_scream_bubble, write_page_artifacts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the standalone scream-mask experiment on PSD bottom layers using TXT bbox metadata."
    )
    parser.add_argument("--input", required=True, help="Folder with PSD/TXT pairs.")
    parser.add_argument("--output", required=True, help="Folder for preview artifacts.")
    parser.add_argument("--pages", nargs="*", default=None, help="Optional page stems like 01 02 03.")
    parser.add_argument("--limit-crops", type=int, default=8, help="Max crop cards per page.")
    return parser.parse_args()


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
        txt_bubbles = [bubble for bubble in parse_txt_metadata(txt_path) if bubble.class_name == "screams"]

        refined_items = []
        for bubble in txt_bubbles:
            refined = refine_scream_bubble(page_bgr, bubble)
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
            f"[psd-txt-scream] {stem}: txt={len(txt_bubbles)} refined={len(refined_items)} "
            f"original={original_png_path}"
        )

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[psd-txt-scream] summary -> {summary_path}")


if __name__ == "__main__":
    main()
