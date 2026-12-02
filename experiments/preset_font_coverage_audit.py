"""Report characters that cannot be rendered by each exact preset font face.

This is a prerequisite for fail-closed fallback handling: Photoshop may
substitute a missing glyph internally, while a local FreeType/HarfBuzz path
cannot safely guess which fallback face was chosen.
"""
from __future__ import annotations

import json
from pathlib import Path

from fontTools.ttLib import TTFont


SAMPLE = (
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"
    "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
    "0123456789 ?!.,:;-()«»…"
)


def run(profile_catalog: str | Path, output: str | Path) -> dict:
    catalog = json.loads(Path(profile_catalog).read_text(encoding="utf-8"))
    rows = []
    seen = set()
    for item in catalog.get("profiles", []):
        face = item["job"]["font_identity"]
        key = (face["path"], int(face["face_index"]))
        if key in seen:
            continue
        seen.add(key)
        font = TTFont(face["path"], fontNumber=int(face["face_index"]), lazy=True)
        try:
            cmap = font.getBestCmap()
        finally:
            font.close()
        missing = "".join(char for char in SAMPLE if ord(char) not in cmap)
        missing_visible = "".join(char for char in missing if not char.isspace())
        rows.append({"font_name": face["postscript_name"], "path": face["path"], "missing_from_sample": missing,
                     "missing_visible_from_sample": missing_visible,
                     "all_sample_characters_present": not missing,
                     "all_visible_sample_characters_present": not missing_visible})
    report = {"kind": "exact-preset-font-character-coverage", "sample": SAMPLE, "faces": rows,
              "all_faces_cover_sample": all(row["all_sample_characters_present"] for row in rows),
              "all_faces_cover_visible_sample": all(row["all_visible_sample_characters_present"] for row in rows)}
    Path(output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run("tmp/preset_font_calibration/profile_catalog.json", "tmp/preset_font_coverage_audit.json"), ensure_ascii=False, indent=2))
