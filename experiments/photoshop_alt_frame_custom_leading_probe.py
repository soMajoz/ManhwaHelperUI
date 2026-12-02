# -*- coding: utf-8 -*-
"""Offline Photoshop measurements for explicit, non-auto leading."""
from __future__ import annotations

import json
from pathlib import Path

from experiments.photoshop_alt_frame_probe import AltFrameCase, run


def cases() -> list[AltFrameCase]:
    result = []
    for font in ("2v_CCWildWordsRoman", "ArialMT", "Cambria"):
        for leading in (24.0, 36.0, 48.0):
            result.append(
                AltFrameCase(
                    f"{font}_customLeading{int(leading)}",
                    "СТРОКА\rВТОРАЯ",
                    font,
                    30.0,
                    leading,
                )
            )
    return result


def collect(output: Path) -> list[dict]:
    rows = json.loads(output.read_text(encoding="utf-8")) if output.exists() else []
    rows = [row for row in rows if row.get("probeVersion") == 2]
    done = {row["id"] for row in rows}
    for case in cases():
        if case.case_id in done:
            continue
        row = run([case])[0]
        row.update(probeVersion=2, font=case.font_name, fontSize=case.font_size, leading=case.leading, lineCount=2)
        rows.append(row)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"persisted {len(rows)}/{len(cases())}", flush=True)
    return rows


def analyze(rows: list[dict]) -> dict:
    fonts = sorted({row["font"] for row in rows})
    spreads = {}
    for font in fonts:
        insets = [row["minH"] - row["leading"] * (row["lineCount"] - 1) for row in rows if row["font"] == font]
        spreads[font] = max(insets) - min(insets)
    maximum = max(spreads.values(), default=float("inf"))
    return {
        "formula": "frame = font_inset + leading * (line_count - 1)",
        "fonts": fonts,
        "max_font_inset_spread_px": maximum,
        "required_max_spread_px": 0.25,
        "passed": maximum <= 0.25,
        "per_font_spread_px": spreads,
    }


if __name__ == "__main__":
    rows = collect(Path("tmp/alt_frame_probe/custom_leading.json"))
    report = analyze(rows)
    Path("tmp/alt_frame_probe/custom_leading_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
