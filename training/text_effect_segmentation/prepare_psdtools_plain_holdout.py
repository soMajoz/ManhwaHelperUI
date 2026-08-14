"""Prepare conservative plain-text holdout labels from saved PSD layer pixels."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from psd_tools import PSDImage

from .labels import IGNORE, TEXT
from .prepare_exact_supervision import known_region


def console_safe(value: str, encoding: str | None) -> str:
    """Make diagnostics printable without corrupting Unicode metadata."""
    codec = encoding or "utf-8"
    return value.encode(codec, errors="backslashreplace").decode(codec)


def crop_composite_to_viewport(
    image: Image.Image,
    *,
    viewport: tuple[int, int, int, int],
    canvas_size: tuple[int, int],
) -> Image.Image:
    """Normalize psd-tools' preview and renderer viewport behaviours."""
    left, top, right, bottom = viewport
    requested_size = (right - left, bottom - top)
    if image.size == requested_size:
        return image
    if image.size == canvas_size:
        return image.crop(viewport)
    raise ValueError(
        f"Composite size {image.size} matches neither viewport {requested_size} nor canvas {canvas_size}"
    )


def place_alpha(
    source: np.ndarray,
    *,
    layer_bbox: tuple[int, int, int, int],
    viewport: tuple[int, int, int, int],
) -> np.ndarray:
    """Place a layer-local alpha raster into a page-coordinate viewport."""
    vx0, vy0, vx1, vy1 = viewport
    lx0, ly0, lx1, ly1 = layer_bbox
    result = np.zeros((vy1 - vy0, vx1 - vx0), np.uint8)
    left, top = max(vx0, lx0), max(vy0, ly0)
    right, bottom = min(vx1, lx1), min(vy1, ly1)
    if right <= left or bottom <= top:
        return result
    result[top - vy0:bottom - vy0, left - vx0:right - vx0] = source[
        top - ly0:bottom - ly0,
        left - lx0:right - lx0,
    ]
    return result


def plain_layer_mask(
    alpha: np.ndarray,
    record: dict,
    *,
    threshold: int = 20,
    local_radius: int = 16,
) -> np.ndarray:
    """Label proven body pixels and ignore uncertain antialiasing."""
    core = alpha > threshold
    provisional = np.zeros(alpha.shape, np.uint8)
    provisional[core] = TEXT
    valid, _ = known_region(provisional, record, local_radius)
    result = np.full(alpha.shape, IGNORE, np.uint8)
    result[valid] = 0
    result[core] = TEXT
    result[(alpha > 0) & ~core] = IGNORE
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=int, default=20)
    parser.add_argument("--local-radius", type=int, default=16)
    parser.add_argument("--pad", type=int, default=96)
    parser.add_argument("--maximum", type=int, default=0)
    args = parser.parse_args()

    rows = json.loads(args.source_manifest.read_text(encoding="utf-8"))
    rows = [row for row in rows if not row.get("effects")]
    if args.maximum:
        rows = rows[:args.maximum]
    images_dir, masks_dir = args.output / "images", args.output / "masks"
    images_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    output_rows: list[dict] = []
    current_path: Path | None = None
    psd: PSDImage | None = None
    for row in rows:
        psd_path = Path(str(row["psd"]))
        if current_path != psd_path:
            psd = PSDImage.open(psd_path)
            current_path = psd_path
        assert psd is not None
        layer = next(
            (item for item in psd.descendants() if getattr(item, "layer_id", None) == int(row["layer_id"])),
            None,
        )
        if layer is None:
            continue
        layer_image = layer.topil()
        if layer_image is None or "A" not in layer_image.getbands():
            continue

        x0, y0, x1, y1 = map(int, row["bbox"])
        width, height = psd.size
        viewport = (
            max(0, x0 - args.pad),
            max(0, y0 - args.pad),
            min(width, x1 + args.pad),
            min(height, y1 + args.pad),
        )
        flattened = crop_composite_to_viewport(
            psd.composite(viewport=viewport, force=False, ignore_preview=False),
            viewport=viewport,
            canvas_size=psd.size,
        ).convert("RGB")
        image_bgr = cv2.cvtColor(np.asarray(flattened), cv2.COLOR_RGB2BGR)
        alpha = place_alpha(
            np.asarray(layer_image.getchannel("A")),
            layer_bbox=tuple(map(int, layer.bbox)),
            viewport=viewport,
        )
        mask = plain_layer_mask(
            alpha,
            row,
            threshold=args.threshold,
            local_radius=args.local_radius,
        )
        if not np.any(mask == TEXT):
            continue
        if image_bgr.shape[:2] != mask.shape:
            raise ValueError(f"Image/mask shape mismatch: {image_bgr.shape[:2]} != {mask.shape}")

        sample_id = f"plain_{len(output_rows):06d}"
        cv2.imwrite(str(images_dir / f"{sample_id}.png"), image_bgr)
        cv2.imwrite(str(masks_dir / f"{sample_id}.png"), mask)
        _, supervision = known_region((mask == TEXT).astype(np.uint8), row, args.local_radius)
        output_rows.append({
            **row,
            "id": sample_id,
            "variant": "saved_plain_original",
            "supervision": supervision,
            "label_source": f"psd_saved_layer_alpha_gt_{args.threshold}",
            "uncertain_antialiasing": "ignore",
            "post_training_external": True,
        })
        print(
            f"{len(output_rows)}/{len(rows)} {console_safe(psd_path.name, sys.stdout.encoding)} "
            f"layer={row['layer_id']}",
            flush=True,
        )

    (args.output / "manifest.json").write_text(
        json.dumps(output_rows, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    (args.output / "dataset.json").write_text(json.dumps({
        "classes": ["background", "text", "stroke", "double_stroke", "glow"],
        "source_manifest": str(args.source_manifest),
        "samples": len(output_rows),
        "pages": len({row["psd"] for row in output_rows}),
        "effects_scope": "plain_text_only",
        "alpha_threshold": args.threshold,
        "uncertain_antialiasing": "ignore",
    }, indent=2), encoding="utf-8")
    print(json.dumps({"samples": len(output_rows)}, indent=2))


if __name__ == "__main__":
    main()
