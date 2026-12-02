"""Run current preset glyph-atlas jobs sequentially in one offline batch.

Only one item is ever handed to Photoshop at a time.  The batch delegates each
item to the checksum-bound request generator and full strict pipeline, so it
can safely run unattended without turning Photoshop into a runtime dependency.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable

from experiments.offline_glyph_atlas_pipeline import run_pipeline
from experiments.preset_glyph_atlas_job import build_job


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_") or "preset"


def _style_signature(style: dict[str, Any]) -> tuple[Any, ...]:
    stroke, glow = style.get("stroke", {}), style.get("glow", {})
    return (
        style.get("font_name"), float(style.get("font_size", 0.0)), style.get("anti_alias_method", "smooth"),
        float(style.get("horizontal_scale", 100.0)), float(style.get("vertical_scale", 100.0)),
        bool(style.get("faux_bold", False)), bool(style.get("faux_italic", False)),
        bool(stroke.get("enabled", False)), float(stroke.get("size", 0.0)) if stroke.get("enabled") else 0.0,
        bool(glow.get("enabled", False)), float(glow.get("size", 0.0)) if glow.get("enabled") else 0.0,
        float(glow.get("opacity", 0.0)) if glow.get("enabled") else 0.0,
    )


def current_jobs(presets_path: str | Path) -> list[tuple[str, str]]:
    """Return one deterministic representative for every exact current style."""
    presets = json.loads(Path(presets_path).read_text(encoding="utf-8"))
    seen: set[tuple[Any, ...]] = set(); result = []
    for preset_name, preset in presets.items():
        for style_name, style in preset.get("styles", {}).items():
            signature = _style_signature(style)
            if signature not in seen:
                seen.add(signature); result.append((str(preset_name), str(style_name)))
    return result


def run_batch(
    presets_path: str | Path, catalog_path: str | Path, output_root: str | Path, *, jobs: list[tuple[str, str]] | None = None,
    build: Callable[..., dict] = build_job, pipeline: Callable[..., dict] = run_pipeline,
) -> dict[str, Any]:
    """Execute jobs one after another and preserve a report for every result."""
    presets_path, catalog_path, output_root = Path(presets_path), Path(catalog_path), Path(output_root)
    rows = []
    for preset_name, style_name in (current_jobs(presets_path) if jobs is None else jobs):
        root = output_root / f"{_slug(preset_name)}__{_slug(style_name)}"
        try:
            job = build(presets_path, preset_name, style_name, root)
            config = json.loads(Path(job["holdout_config_path"]).read_text(encoding="utf-8"))
            result = pipeline(job["request_path"], root, catalog_path, config, glyphs_per_chunk=7, phase_rows=16)
            rows.append({"preset": preset_name, "style": style_name, "status": "eligible", "result": result})
        except Exception as error:
            rows.append({"preset": preset_name, "style": style_name, "status": "failed", "error": f"{type(error).__name__}: {error}"})
    report = {"schema": "cooltype-preset-glyph-atlas-batch-v1", "jobs": rows,
              "all_eligible": bool(rows) and all(row["status"] == "eligible" for row in rows)}
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "batch_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--presets", type=Path, default=Path("presets.json"))
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run_batch(args.presets, args.catalog, args.root), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
