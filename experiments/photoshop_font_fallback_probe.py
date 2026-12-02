# -*- coding: utf-8 -*-
"""Measure Photoshop's implicit fallback choices without using them at runtime."""
from __future__ import annotations

import json
from pathlib import Path

from experiments.local_alt_frame_predictor import font_index
from experiments.photoshop_text_descriptor_probe import jsx


def capture() -> dict:
    import win32com.client
    app = win32com.client.Dispatch("Photoshop.Application")
    cases = {"cjk": "A\u6f22B", "emoji": "A\U0001f600B"}
    mappings = {}
    for name, text in cases.items():
        descriptor = json.loads(str(app.DoJavaScript(jsx("ArialMT", 30, 36, text))))["textKey"]
        ranges = descriptor["textStyleRange"]
        mappings[name] = [item["textStyle"].get("fontPostScriptName") for item in ranges]
    available = font_index()
    missing = sorted({font for values in mappings.values() for font in values if font not in available})
    return {
        "passed": not missing,
        "base_font": "ArialMT",
        "mappings": mappings,
        "missing_local_faces": missing,
        "reason": "Photoshop bundled fallback faces must be locally available for pixel parity" if missing else "ok",
    }


if __name__ == "__main__":
    report = capture()
    output = Path("tmp/alt_frame_probe/font_fallback_report.json")
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
