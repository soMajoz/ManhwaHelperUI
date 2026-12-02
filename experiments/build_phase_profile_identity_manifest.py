# -*- coding: utf-8 -*-
"""Build exact font-face bindings for CoolType phase profile reports.

Existing profile JSON files are kept stable; this sidecar records which exact
font face each profile belongs to.  Release gates can then reject any profile
that is keyed only by a PostScript/family name.
"""
from __future__ import annotations

import json
from pathlib import Path

from experiments.local_cooltype_api import FontIdentityManifest, phase_profile_runtime_key


PROFILE_GLOB = "*profile*.json"


def build_manifest(root: Path = Path("tmp/cooltype_glyph_grid")) -> dict:
    font_manifest = FontIdentityManifest.from_file(root / "font_identity_manifest.json", verify_files=True)
    profiles = []
    for path in sorted(root.glob(PROFILE_GLOB)):
        if path.name == "phase_profile_identity_manifest.json":
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        phases = data.get("phases")
        font_name = data.get("font_name")
        aa = data.get("photoshop_profile")
        if not font_name or not aa or not isinstance(phases, list):
            continue
        if int(data.get("phase_count", 0)) != len(phases):
            raise ValueError(f"{path.name}: phase_count does not match phases length")
        identity = font_manifest.get(font_name)
        size = float(data.get("font_size_pt", 0.0))
        dpi = float(data.get("dpi", 0.0))
        exact_key = phase_profile_runtime_key(identity, str(aa), size, dpi)
        profiles.append({
            "profile_file": path.name,
            "font_name": font_name,
            "photoshop_profile": aa,
            "font_size_pt": size,
            "dpi": dpi,
            "phase_count": len(phases),
            "font_identity": {
                "path": identity.path,
                "face_index": identity.face_index,
                "postscript_name": identity.postscript_name,
                "sha256": identity.sha256,
                "units_per_em": identity.units_per_em,
            },
            "runtime_profile_key": [identity.sha256, str(identity.face_index), aa],
            "runtime_profile_key_v2": list(exact_key),
            "profile_config": {
                "horizontal_scale": 100.0,
                "vertical_scale": 100.0,
                "faux_bold": False,
                "faux_italic": False,
                "baseline_shift": 0.0,
            },
        })
    if not profiles:
        raise ValueError("No phase profile reports found")
    return {
        "schema": "cooltype-phase-profile-identity-manifest-v2",
        "profiles": profiles,
        "policy": "Phase profiles must be bound to exact face, AA, size, DPI, transform, faux styles, and baseline shift.",
    }


def main() -> int:
    root = Path("tmp/cooltype_glyph_grid")
    report = build_manifest(root)
    output = root / "phase_profile_identity_manifest.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
