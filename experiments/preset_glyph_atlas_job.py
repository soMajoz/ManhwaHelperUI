"""Build an offline glyph-atlas pipeline job directly from ``presets.json``.

This is deliberately a job *generator*, not a runtime fallback: it reads the
currently selected preset and writes the checksum-bound request plus the frozen
holdout configuration that the offline pipeline consumes.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fontTools.ttLib import TTFont

from experiments.exact_glyph_phase_atlas import ExactGlyphPhaseAtlasSpec
from experiments.local_cooltype_api import FontFaceIdentity
from experiments.offline_glyph_atlas_calibration_queue import write_request
from utils.font_registry import get_font_path


DEFAULT_GLYPHS = "ABCDVQWYM456?"
DEFAULT_TEXTS = (
    "ABCD AVAVA 456?", "VQWY M456? ABCD", "ABCD VQWY\rM456? ABCD", "AVAVA ABCD\rVQWY M456?",
    "456? ABCD VQWY", "M456? AVAVA ABCD", "ABCD VQWY M456?", "VQWY ABCD\r456? M456?",
    "ABCD AVAVA\r456? VQWY", "M456? ABCD\rAVAVA VQWY", "VQWY M456?\rABCD AVAVA",
    "456? AVAVA\rABCD M456?", "ABCD M456?\rVQWY ABCD", "AVAVA VQWY\rM456? ABCD",
    "M456? 456?\rABCD VQWY",
)


def require_exact_postscript_name(requested_name: str, identity: FontFaceIdentity) -> None:
    """Refuse a registry family/style substitute for a preset's exact face."""
    if identity.postscript_name != requested_name:
        raise LookupError(
            f"preset font resolves to a different PostScript face: requested={requested_name!r}, "
            f"resolved={identity.postscript_name!r}"
        )


def style_to_holdout_config(style: dict[str, Any]) -> dict[str, Any]:
    """Translate only supported current preset geometry into capture config."""
    size = float(style["font_size"])
    leading_raw = style.get("leading", "auto")
    leading = size * 1.2 if leading_raw == "auto" else float(leading_raw)
    effects: dict[str, float] = {}
    stroke = style.get("stroke", {})
    if stroke.get("enabled"):
        if float(stroke.get("opacity", 100.0)) != 100.0 or str(stroke.get("position", "outside")) != "outside":
            raise LookupError("preset stroke is not supported by the exact holdout capture")
        effects["stroke_px"] = float(stroke.get("size", 0.0))
    glow = style.get("glow", {})
    if glow.get("enabled"):
        if float(glow.get("spread", 0.0)) != 0.0:
            raise LookupError("preset glow spread is not supported by the exact holdout capture")
        effects["glow_size_px"] = float(glow.get("size", 0.0))
        effects["glow_opacity"] = float(glow.get("opacity", 100.0)) / 100.0
    return {
        "texts": list(DEFAULT_TEXTS), "canvas_width": 600, "canvas_height": 540,
        "x": 80, "y": 70, "text_width": 260, "text_height": 420,
        "leading": leading, "justification": str(style.get("justification", "center")), "effects": effects,
    }


def build_job(
    presets_path: str | Path, preset_name: str, style_name: str, root: str | Path, *, glyphs: str = DEFAULT_GLYPHS,
) -> dict[str, Any]:
    presets = json.loads(Path(presets_path).read_text(encoding="utf-8"))
    try:
        style = presets[preset_name]["styles"][style_name]
    except (KeyError, TypeError) as error:
        raise LookupError(f"preset style is unavailable: {preset_name}/{style_name}") from error
    if not glyphs or len(set(glyphs)) != len(glyphs):
        raise ValueError("glyph probe characters must be unique")
    requested_name = str(style["font_name"])
    identity = FontFaceIdentity.from_file(get_font_path(requested_name))
    require_exact_postscript_name(requested_name, identity)
    font = TTFont(identity.path, fontNumber=identity.face_index, lazy=True)
    try:
        cmap = font.getBestCmap() or {}
        missing = [char for char in glyphs if ord(char) not in cmap]
        if missing:
            raise LookupError(f"preset font lacks native probe glyphs: {missing}")
        glyph_ids = tuple(int(font.getGlyphID(cmap[ord(char)])) for char in glyphs)
    finally:
        font.close()
    if len(set(glyph_ids)) != len(glyph_ids):
        raise LookupError("probe glyphs resolve to repeated glyph IDs")
    spec = ExactGlyphPhaseAtlasSpec(
        identity, str(style.get("anti_alias_method", "smooth")), float(style["font_size"]), 72.0,
        float(style.get("horizontal_scale", 100.0)), float(style.get("vertical_scale", 100.0)),
        bool(style.get("faux_bold", False)), bool(style.get("faux_italic", False)), 0.0, glyph_ids,
    )
    root = Path(root); request = write_request(spec, root / "request.json")
    config = style_to_holdout_config(style)
    config_path = root / "holdout_config.json"; config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"request": request, "request_path": str((root / "request.json").resolve()), "holdout_config_path": str(config_path.resolve())}


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--presets", type=Path, default=Path("presets.json"))
    parser.add_argument("--preset", required=True)
    parser.add_argument("--style", required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--glyphs", default=DEFAULT_GLYPHS)
    args = parser.parse_args()
    print(json.dumps(build_job(args.presets, args.preset, args.style, args.root, glyphs=args.glyphs), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
