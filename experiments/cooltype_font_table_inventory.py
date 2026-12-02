"""Offline font-table evidence suggested by static CoolType inspection.

CoolType reads font data through GDI and contains distinct TrueType/CFF hinter
paths.  This module records only local OpenType facts; it never calls the
closed CoolType ABI.  Its output can be joined with Photoshop measurements by
the checksum-bound font identity.
"""

from __future__ import annotations

import json
from pathlib import Path

from fontTools.ttLib import TTFont

from experiments.local_cooltype_api import FontFaceIdentity
from utils.font_registry import get_font_path


INTERESTING_TABLES = ("CFF ", "CFF2", "glyf", "gasp", "cvt ", "fpgm", "prep", "maxp", "head", "OS/2", "COLR", "CPAL", "fvar")


def inventory_font(path: str | Path, face_index: int = 0) -> dict:
    identity = FontFaceIdentity.from_file(path, face_index)
    font = TTFont(identity.path, fontNumber=face_index, lazy=True)
    try:
        records = font.reader.tables
        tables = {
            tag: {"present": tag in records, "length": int(records[tag].length) if tag in records else 0, "checksum": int(records[tag].checkSum) if tag in records else 0}
            for tag in INTERESTING_TABLES
        }
        maxp = font["maxp"] if "maxp" in font else None
        gasp_ranges = []
        if "gasp" in font:
            gasp_ranges = sorted((int(size), int(behavior)) for size, behavior in font["gasp"].gaspRange.items())
        return {
            "font_identity": {
                "path": identity.path, "face_index": identity.face_index, "postscript_name": identity.postscript_name,
                "sha256": identity.sha256, "units_per_em": identity.units_per_em,
            },
            "outline_kind": "cff" if tables["CFF "]["present"] or tables["CFF2"]["present"] else "truetype_glyf" if tables["glyf"]["present"] else "other",
            "has_truetype_hint_programs": all(tables[tag]["present"] for tag in ("cvt ", "fpgm", "prep")),
            "gasp_ranges": gasp_ranges,
            "max_instruction_size": int(getattr(maxp, "maxSizeOfInstructions", 0)) if maxp else 0,
            "tables": tables,
        }
    finally:
        font.close()


def build_inventory(font_names: tuple[str, ...], output_path: str | Path) -> dict:
    result = {"schema": "cooltype-font-table-inventory-v1", "fonts": [inventory_font(get_font_path(name)) for name in font_names]}
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(build_inventory(("ArialMT", "Georgia", "Verdana", "TimesNewRomanPSMT"), Path("tmp/cooltype_glyph_grid/font_table_inventory.json")), ensure_ascii=False, indent=2))
