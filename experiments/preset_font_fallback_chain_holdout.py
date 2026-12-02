"""Capture Photoshop's descriptor-visible fallback faces for preset glyph gaps."""
from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import unquote

from experiments.local_alt_frame_predictor import font_index
from experiments.photoshop_text_descriptor_probe import jsx
from experiments.preset_font_coverage_audit import run as coverage_audit


def _decode(value):
    if isinstance(value, dict):
        return {unquote(key): _decode(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_decode(item) for item in value]
    return unquote(value) if isinstance(value, str) else value


def run(profile_catalog: str | Path, output: str | Path) -> dict:
    output = Path(output)
    coverage_path = output.with_name("preset_font_coverage_for_fallback.json")
    coverage = coverage_audit(profile_catalog, coverage_path)
    import win32com.client

    app = win32com.client.Dispatch("Photoshop.Application")
    installed = font_index()
    rows = []
    for face in coverage["faces"]:
        for char in face["missing_visible_from_sample"]:
            descriptor = _decode(json.loads(str(app.DoJavaScript(jsx(face["font_name"], 30.0, 36.0, f"A{char}B")))))
            ranges = descriptor.get("textKey", {}).get("textStyleRange", [])
            mapping = [item.get("textStyle", {}).get("fontPostScriptName") for item in ranges]
            fallback = [name for name in mapping if name and name != face["font_name"]]
            rows.append({"base_font": face["font_name"], "character": char, "descriptor_mapping": mapping,
                         "fallback_faces": fallback, "fallback_faces_locally_available": all(name in installed for name in fallback)})
    report = {"kind": "post_freeze_preset_fallback_chain_holdout", "cases": rows,
              "all_fallback_faces_locally_available": all(row["fallback_faces_locally_available"] for row in rows),
              "all_missing_visible_chars_resolved_to_explicit_face": all(bool(row["fallback_faces"]) for row in rows)}
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run("tmp/preset_font_calibration/profile_catalog.json", "tmp/preset_font_fallback_chain_holdout.json"), ensure_ascii=False, indent=2))
