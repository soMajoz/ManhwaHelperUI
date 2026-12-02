# -*- coding: utf-8 -*-
"""Offline validation of Photoshop AA profiles against paragraph-frame height."""
from __future__ import annotations

import json
from pathlib import Path

from experiments.photoshop_alt_frame_probe import AltFrameCase, run


def cases() -> list[AltFrameCase]:
    return [
        AltFrameCase(f"{font}_{profile}", "СТРОКА", font, 30.0, 36.0, anti_alias=profile)
        for font in ("2v_CCWildWordsRoman", "ArialMT")
        for profile in ("smooth", "sharp", "crisp", "strong")
    ]


def collect(output: Path) -> list[dict]:
    rows = json.loads(output.read_text(encoding="utf-8")) if output.exists() else []
    done = {row["id"] for row in rows}
    for case in cases():
        if case.case_id in done:
            continue
        row = run([case])[0]
        row.update(font=case.font_name, profile=case.anti_alias)
        rows.append(row)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"persisted {len(rows)}/{len(cases())}", flush=True)
    return rows


def analyze(rows: list[dict]) -> dict:
    spreads = {}
    for font in sorted({row["font"] for row in rows}):
        heights = [row["minH"] for row in rows if row["font"] == font]
        spreads[font] = max(heights) - min(heights)
    maximum = max(spreads.values(), default=float("inf"))
    return {
        "profiles": sorted({row["profile"] for row in rows}),
        "max_frame_spread_px": maximum,
        "required_max_spread_px": 1.0 / 64.0,
        "passed": maximum <= 1.0 / 64.0,
        "per_font_spread_px": spreads,
    }


if __name__ == "__main__":
    output = Path("tmp/alt_frame_probe/aa_profiles.json")
    report = analyze(collect(output))
    output.with_name("aa_profiles_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
