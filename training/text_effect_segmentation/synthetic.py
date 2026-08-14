"""Generate exact labels by rasterising scanlation-like text on PSD artwork.

The labels describe visible pixel surfaces, not effect *settings*: a double
stroke is represented by two disjoint rings and a glow is the remaining outer
halo.  That is what the inference pipeline can actually observe in a flattened
page and remains well-defined when an effect is absent.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .labels import GLOW, INNER_STROKE, OUTER_STROKE, TEXT

DEFAULT_FONTS = (
    Path("C:/Windows/Fonts/arial.ttf"),
    Path("C:/Windows/Fonts/arialbd.ttf"),
    Path("C:/Windows/Fonts/comic.ttf"),
    Path("C:/Windows/Fonts/comicbd.ttf"),
    Path("C:/Windows/Fonts/impact.ttf"),
    Path("C:/Windows/Fonts/malgun.ttf"),
    Path("C:/Windows/Fonts/malgunbd.ttf"),
)
PHRASES = (
    "Я не отступлю!", "Что происходит?!", "ТЫ СЕРЬЁЗНО?", "Подожди меня...",
    "I will protect you!", "WHAT?!", "Don't move.", "This is impossible!",
    "절대 포기하지 않아!", "무슨 일이야?!", "기다려!", "괜찮아.",
)


def alpha_array(image: Image.Image) -> np.ndarray:
    return np.asarray(image.getchannel("A"), dtype=np.uint8)


def random_font(rng: random.Random, size: int) -> ImageFont.FreeTypeFont:
    available = [font for font in DEFAULT_FONTS if font.exists()]
    if not available:
        raise RuntimeError("No TrueType fonts found; supply a Windows font installation.")
    return ImageFont.truetype(str(rng.choice(available)), size=size)


def _draw_mask(size: tuple[int, int], xy: tuple[int, int], text: str, font: ImageFont.FreeTypeFont, stroke: int = 0) -> np.ndarray:
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    ImageDraw.Draw(layer).multiline_text(xy, text, font=font, fill=(255, 255, 255, 255), stroke_width=stroke, stroke_fill=(255, 255, 255, 255), spacing=max(2, font.size // 8))
    return alpha_array(layer)


def _colour(rng: random.Random, *, bright: bool = False) -> tuple[int, int, int, int]:
    floor, ceiling = (140, 255) if bright else (0, 255)
    return tuple(rng.randint(floor, ceiling) for _ in range(3)) + (rng.randint(185, 255),)


def _sample_text(rng: random.Random) -> str:
    text = rng.choice(PHRASES)
    if rng.random() < 0.23:
        text = text.replace(" ", "\n", 1)
    return text


def render_effect_text(
    background_bgr: np.ndarray,
    rng: random.Random,
    *,
    min_font_size: int = 24,
    max_font_size: int = 82,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Composite one effect style and return BGR image + exclusive label map."""
    h, w = background_bgr.shape[:2]
    canvas = Image.fromarray(cv2.cvtColor(background_bgr, cv2.COLOR_BGR2RGBA))
    text = _sample_text(rng)
    font = random_font(rng, rng.randint(min_font_size, max_font_size))
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    bbox = probe.multiline_textbbox((0, 0), text, font=font, stroke_width=0, spacing=max(2, font.size // 8))
    text_w, text_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = rng.randint(max(4, -bbox[0] + 4), max(5, w - text_w - 4)) if text_w < w - 8 else 4
    y = rng.randint(max(4, -bbox[1] + 4), max(5, h - text_h - 4)) if text_h < h - 8 else 4
    pos = (x, y)

    # Effects are intentionally independent; these probabilities include all
    # requested cases: none, glow-only, one stroke, and double stroke.
    inner_width = rng.randint(1, max(1, font.size // 12)) if rng.random() < 0.64 else 0
    outer_width = rng.randint(inner_width + 1, max(inner_width + 1, font.size // 7)) if rng.random() < 0.38 else 0
    glow_radius = rng.uniform(2.0, max(3.0, font.size / 5)) if rng.random() < 0.49 else 0.0
    if outer_width and not inner_width:
        inner_width = rng.randint(1, max(1, outer_width - 1))

    body = _draw_mask((w, h), pos, text, font)
    inner_support = _draw_mask((w, h), pos, text, font, inner_width) if inner_width else body
    outer_support = _draw_mask((w, h), pos, text, font, inner_width + outer_width) if outer_width else inner_support
    glow_source = Image.fromarray(outer_support, mode="L").filter(ImageFilter.GaussianBlur(glow_radius)) if glow_radius else None
    glow_support = np.asarray(glow_source, dtype=np.uint8) if glow_source is not None else np.zeros((h, w), dtype=np.uint8)

    # Paint in Photoshop order.  Each ring uses its support alpha, so partially
    # transparent glows remain realistic while labels stay deterministic.
    def paint_mask(mask: np.ndarray, color: tuple[int, int, int, int]) -> None:
        layer = Image.new("RGBA", (w, h), color)
        layer.putalpha(Image.fromarray((mask.astype(np.float32) * (color[3] / 255.0)).astype(np.uint8)))
        canvas.alpha_composite(layer)

    if glow_radius:
        paint_mask(glow_support, _colour(rng, bright=True))
    if outer_width:
        paint_mask(outer_support, _colour(rng))
    if inner_width:
        paint_mask(inner_support, _colour(rng))
    paint_mask(body, _colour(rng, bright=rng.random() < 0.45))

    body_binary = body > 127
    inner_binary = (inner_support > 127) & ~body_binary
    outer_binary = (outer_support > 127) & ~(inner_binary | body_binary)
    glow_binary = (glow_support > 8) & ~(outer_binary | inner_binary | body_binary)
    labels = np.zeros((h, w), dtype=np.uint8)
    labels[glow_binary] = GLOW
    labels[outer_binary] = OUTER_STROKE
    labels[inner_binary] = INNER_STROKE
    labels[body_binary] = TEXT
    image = cv2.cvtColor(np.asarray(canvas.convert("RGB")), cv2.COLOR_RGB2BGR)
    return image, labels, {
        "text": text,
        "font_size": font.size,
        "inner_stroke": inner_width,
        "outer_stroke": outer_width,
        "glow_radius": round(glow_radius, 2),
    }


def find_psd_files(paths: Iterable[Path]) -> list[Path]:
    files: list[Path] = []
    for raw in paths:
        raw = raw.expanduser()
        if raw.is_file() and raw.suffix.lower() in {".psd", ".psb"}:
            files.append(raw)
        elif raw.is_dir():
            files.extend(path for path in raw.rglob("*") if path.suffix.lower() in {".psd", ".psb"})
    return files


def load_art_backgrounds(psd_paths: list[Path], *, max_sources: int) -> list[np.ndarray]:
    """Read the bottom pixel layer from each PSD/PSB without its text group."""
    from psd_tools import PSDImage

    backgrounds: list[np.ndarray] = []
    for path in psd_paths[:max_sources]:
        try:
            psd = PSDImage.open(path)
            pixels = next((layer for layer in psd if layer.kind == "pixel"), None)
            if pixels is None:
                continue
            image = pixels.composite().convert("RGB")
            backgrounds.append(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR))
        except Exception as exc:
            print(f"[skip] {path}: {exc}")
    return backgrounds


def random_crop(background: np.ndarray, rng: random.Random, side: int) -> np.ndarray:
    h, w = background.shape[:2]
    if h < side or w < side:
        scale = max(side / h, side / w)
        background = cv2.resize(background, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_CUBIC)
        h, w = background.shape[:2]
    x = rng.randint(0, w - side)
    y = rng.randint(0, h - side)
    return background[y:y + side, x:x + side].copy()


def generate_dataset(output: Path, psd_inputs: list[Path], count: int, side: int, seed: int, max_sources: int) -> None:
    rng = random.Random(seed)
    backgrounds = load_art_backgrounds(find_psd_files(psd_inputs), max_sources=max_sources)
    if not backgrounds:
        raise RuntimeError("No readable PSD/PSB pixel layers were found.")
    images_dir, masks_dir = output / "images", output / "masks"
    images_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []
    for index in range(count):
        background = random_crop(rng.choice(backgrounds), rng, side)
        image, label, style = render_effect_text(background, rng)
        stem = f"sample_{index:06d}"
        cv2.imwrite(str(images_dir / f"{stem}.png"), image)
        cv2.imwrite(str(masks_dir / f"{stem}.png"), label)
        manifest.append({"id": stem, **style})
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "dataset.json").write_text(json.dumps({"classes": ["background", "text", "stroke", "double_stroke", "glow"], "side": side, "seed": seed}, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create exact synthetic scanlation text-effect masks from PSD artwork.")
    parser.add_argument("--psd-root", action="append", type=Path, required=True, help="PSD/PSB file or directory; repeatable")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=3000)
    parser.add_argument("--side", type=int, default=512)
    parser.add_argument("--seed", type=int, default=417)
    parser.add_argument("--max-sources", type=int, default=24)
    args = parser.parse_args()
    generate_dataset(args.output, args.psd_root, args.count, args.side, args.seed, args.max_sources)


if __name__ == "__main__":
    main()
