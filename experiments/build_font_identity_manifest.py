# -*- coding: utf-8 -*-
"""Build exact font-face identity manifest for CoolType calibration data.

This is an offline experiment artifact only.  Runtime must not call Photoshop,
and release gates must not accept calibration profiles that are keyed only by
family/PostScript names.
"""
from __future__ import annotations

import json
from pathlib import Path

from experiments.local_cooltype_api import FontFaceIdentity, FontIdentityManifest
from utils.font_registry import get_font_path


def calibration_fonts() -> list[tuple[str, str, int]]:
    user_fonts = Path.home() / "AppData" / "Local" / "Microsoft" / "Windows" / "Fonts"
    return [
        ("ArialMT", get_font_path("ArialMT"), 0),
        ("Georgia", get_font_path("Georgia"), 0),
        ("Impact", get_font_path("Impact"), 0),
        ("ComicSansMS", get_font_path("ComicSansMS"), 0),
        ("TrebuchetMS", get_font_path("TrebuchetMS"), 0),
        ("TimesNewRomanPSMT", get_font_path("TimesNewRomanPSMT"), 0),
        ("Verdana", get_font_path("Verdana"), 0),
        ("Calibri", get_font_path("Calibri"), 0),
        # Exact regular Cambria face: family lookup can select cambriaz.ttf.
        ("Cambria", str(user_fonts / "cambria.ttc"), 0),
        ("Garamond", get_font_path("Garamond"), 0),
    ]


def profile_fonts(root: Path = Path("tmp/cooltype_glyph_grid")) -> list[tuple[str, str, int]]:
    found: dict[str, tuple[str, str, int]] = {}
    for path in root.glob("*profile*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        font_name = data.get("font_name")
        if not font_name or font_name in found:
            continue
        font_path = get_font_path(font_name)
        if not font_path:
            raise LookupError(f"Profile {path.name} references unresolved font {font_name!r}")
        found[font_name] = (font_name, font_path, 0)
    return list(found.values())


def main() -> int:
    fonts = []
    seen: set[tuple[str, int]] = set()
    for label, path, face_index in [*calibration_fonts(), *profile_fonts()]:
        key = (str(Path(path).expanduser().resolve()), int(face_index))
        if key in seen:
            continue
        seen.add(key)
        identity = FontFaceIdentity.from_file(path, face_index)
        fonts.append({
            "label": label,
            "path": identity.path,
            "face_index": identity.face_index,
            "postscript_name": identity.postscript_name,
            "sha256": identity.sha256,
            "units_per_em": identity.units_per_em,
            "font_revision": identity.font_revision,
        })
    report = {
        "schema": "cooltype-font-identity-manifest-v1",
        "fonts": fonts,
        "policy": "Calibration and runtime cache keys must use path+face_index+sha256, not family names.",
    }
    output = Path("tmp/cooltype_glyph_grid/font_identity_manifest.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    FontIdentityManifest.from_file(output, verify_files=True)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
