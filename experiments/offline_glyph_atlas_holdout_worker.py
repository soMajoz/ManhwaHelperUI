"""Create checksum-bound, frozen holdout evidence for a promoted glyph atlas.

The module is deliberately an *offline* worker.  Its renderer never talks to
Photoshop; Photoshop is used only to produce fresh, independently saved
reference PNGs.  Capture is one document at a time so a failed COM request can
be recovered by restarting Photoshop and resuming the remaining cases.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

from experiments.exact_glyph_atlas_renderer import ExactGlyphAtlasRenderer
from experiments.exact_glyph_phase_atlas import ExactGlyphPhaseAtlas, ExactGlyphPhaseAtlasCatalog
from experiments.local_cooltype_api import EffectSpec, LocalTextSpec
from experiments.offline_glyph_atlas_calibration_queue import _read_request
from experiments.offline_glyph_atlas_capture_worker import restart_photoshop
from experiments.preset_font_effect_collision_holdout import _capture
from experiments.preset_font_multiline_effect_holdout import _best_aligned_difference
from experiments.preset_font_profile_catalog import engine_from_catalog


FREEZE_SCHEMA = "cooltype-frozen-glyph-atlas-holdout-route-v1"
REPORT_SCHEMA = "cooltype-frozen-glyph-atlas-holdout-report-v1"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_hashes() -> dict[str, str]:
    paths = (
        Path(__file__), Path("experiments/exact_glyph_atlas_renderer.py"),
        Path("experiments/exact_glyph_phase_atlas.py"),
        Path("experiments/offline_glyph_atlas_calibration_queue.py"),
    )
    return {str(path).replace("\\", "/"): _sha256(path) for path in paths}


def _read_promotions(paths: tuple[str | Path, ...]):
    if not paths:
        raise ValueError("at least one promotion is required")
    result = []
    for raw_path in paths:
        promotion_path = Path(raw_path).resolve()
        promotion = json.loads(promotion_path.read_text(encoding="utf-8"))
        if promotion.get("passed") is not True:
            raise LookupError(f"glyph atlas promotion is not passed: {promotion_path}")
        request_path = Path(str(promotion.get("request_file", "")))
        request, spec = _read_request(request_path)
        manifest_path = Path(str(promotion.get("manifest_file", "")))
        if not manifest_path.is_file() or promotion.get("manifest_sha256") != _sha256(manifest_path):
            raise LookupError(f"glyph atlas manifest checksum is invalid: {promotion_path}")
        result.append((promotion_path, promotion, request, spec, manifest_path))
    first = result[0][3]
    if any(item[3].compatibility_key != first.compatibility_key for item in result[1:]):
        raise LookupError("incremental promotions have different raster profiles")
    return result


def freeze_holdout(
    promotion_paths: tuple[str | Path, ...], root: str | Path, config: dict[str, Any],
) -> dict[str, Any]:
    """Freeze inputs before a holdout capture; an existing freeze is immutable."""
    root = Path(root); path = root / "route_freeze.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    texts = config.get("texts")
    if not isinstance(texts, list) or len(texts) < 15 or not all(isinstance(text, str) and text for text in texts):
        raise ValueError("holdout needs at least 15 non-empty text cases")
    promotions = _read_promotions(promotion_paths)
    root.mkdir(parents=True, exist_ok=True)
    result = {
        "schema": FREEZE_SCHEMA,
        "promotion_files": [str(item[0]) for item in promotions],
        "promotion_sha256": [_sha256(item[0]) for item in promotions],
        "request_sha256": [_sha256(Path(str(item[1]["request_file"]))) for item in promotions],
        "compatibility_key": list(promotions[0][3].compatibility_key),
        "glyph_ids": sorted({glyph_id for _, _, _, spec, _ in promotions for glyph_id in spec.glyph_ids}),
        "config": config,
        "capture_sources_sha256": _source_hashes(),
        "runtime_policy": "offline_validation_only; local_atlas_renderer_only; Photoshop_prohibited_at_runtime",
    }
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def _validate_freeze(root: Path) -> tuple[dict[str, Any], list[tuple], dict[str, Any]]:
    path = root / "route_freeze.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != FREEZE_SCHEMA or data.get("capture_sources_sha256") != _source_hashes():
        raise LookupError("frozen glyph holdout route is stale or unsupported")
    raw_promotions = tuple(data.get("promotion_files", ()))
    promotions = _read_promotions(raw_promotions)
    if data.get("promotion_sha256") != [_sha256(item[0]) for item in promotions]:
        raise LookupError("frozen holdout promotion changed")
    config = data.get("config")
    if not isinstance(config, dict):
        raise LookupError("frozen holdout config is invalid")
    return data, promotions, config


def _effect(config: dict[str, Any]) -> EffectSpec:
    raw = config.get("effects", {})
    if not isinstance(raw, dict):
        raise ValueError("effects must be an object")
    allowed = {key: raw[key] for key in EffectSpec.__dataclass_fields__ if key in raw}
    return EffectSpec(**allowed)


def _case_payloads(root: Path, spec, config: dict[str, Any]) -> list[dict[str, Any]]:
    texts = list(config["texts"])
    leading = float(config.get("leading", spec.font_size_pt * 1.2))
    width, height = float(config.get("text_width", 260.0)), float(config.get("text_height", 420.0))
    effect = _effect(config)
    result = []
    for number, text in enumerate(texts, 1):
        name = f"holdout_{number:02d}"
        result.append({
            "id": name, "text": text, "font": spec.font_identity.postscript_name, "size": spec.font_size_pt,
            "leading": leading, "canvas_width": int(config.get("canvas_width", 600)),
            "canvas_height": int(config.get("canvas_height", 540)), "x": float(config.get("x", 80.0)),
            "y": float(config.get("y", 70.0)), "text_width": width, "text_height": height,
            "justification": str(config.get("justification", "center")),
            "horizontal_scale": spec.horizontal_scale, "vertical_scale": spec.vertical_scale,
            "faux_bold": spec.faux_bold, "faux_italic": spec.faux_italic,
            "baseline_shift": spec.baseline_shift,
            "stroke_px": effect.stroke_px, "shadow_distance_px": effect.shadow_distance_px,
            "shadow_angle_deg": effect.shadow_angle_deg, "shadow_size_px": effect.shadow_size_px,
            "shadow_opacity": effect.shadow_opacity, "glow_size_px": effect.glow_size_px,
            "glow_opacity": effect.glow_opacity,
            "path": str((root / "photoshop" / f"{name}.png").resolve()),
        })
    return result


def _capture_one_with_recovery(case: dict[str, Any], capture_fn: Callable[[list[dict], Path], None], restart_fn: Callable[[], None]) -> None:
    path = Path(case["path"])
    if path.is_file() and path.stat().st_size > 0:
        return
    for attempt in range(2):
        try:
            capture_fn([case], path.parent)
            if path.is_file() and path.stat().st_size > 0:
                return
            raise RuntimeError("Photoshop did not write a holdout reference")
        except Exception:
            if attempt:
                raise
            restart_fn()


def run_holdout(
    root: str | Path, catalog_path: str | Path, *, capture_fn: Callable[[list[dict], Path], None] = _capture,
    restart_fn: Callable[[], None] = restart_photoshop,
) -> dict[str, Any]:
    """Capture fresh references, then evaluate them with no Photoshop dependency."""
    root = Path(root); freeze, promotions, config = _validate_freeze(root)
    specs = [item[3] for item in promotions]
    if specs[0].anti_alias != "smooth":
        raise LookupError("holdout capture currently supports only the Photoshop smooth AA mode")
    atlases = tuple(ExactGlyphPhaseAtlas.from_manifest(spec, item[4]) for item, spec in zip(promotions, specs))
    measured = ExactGlyphPhaseAtlasCatalog(atlases)
    engine = engine_from_catalog(catalog_path, [0.0, 0.0, 0.0, 0.0, 0.75])
    profile = specs[0]; renderer = ExactGlyphAtlasRenderer(engine, measured, profile)
    cases = _case_payloads(root, profile, config)
    for case in cases:
        _capture_one_with_recovery(case, capture_fn, restart_fn)
    effect = _effect(config)
    rows = []
    for case in cases:
        local = renderer.evaluate(LocalTextSpec(
            case["text"], case["font"], profile.font_size_pt, float(case["text_width"]), float(case["leading"]),
            anti_alias=profile.anti_alias, dpi=profile.dpi, effects=effect,
            horizontal_scale=profile.horizontal_scale, vertical_scale=profile.vertical_scale,
            faux_bold=profile.faux_bold, faux_italic=profile.faux_italic,
            baseline_shift=profile.baseline_shift, justification=case["justification"],
        ))
        reference = np.asarray(Image.open(case["path"]).convert("RGBA"))[:, :, 3] > 0
        row = _best_aligned_difference(reference, local.visual_mask)
        row.update({"id": case["id"], "local_line_count": local.line_count})
        rows.append(row)
    references = [{"path": case["path"], "sha256": _sha256(Path(case["path"]))} for case in cases]
    report = {
        "schema": REPORT_SCHEMA, "holdout_route_frozen": True,
        "route_freeze_path": str((root / "route_freeze.json").resolve()),
        "route_freeze_sha256": _sha256(root / "route_freeze.json"), "references": references,
        "case_count": len(rows), "cases": rows,
        "all_mutual_support_within_1px": all(row["mutual_support_within_1px"] for row in rows),
    }
    path = root / "report.json"; path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--promotion", type=Path, action="append", required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True, help="JSON with at least 15 texts and layout fields")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    freeze_holdout(tuple(args.promotion), args.root, config)
    print(json.dumps(run_holdout(args.root, args.catalog), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
