# -*- coding: utf-8 -*-
"""Offline validation that paragraph height composes over many lines."""
from __future__ import annotations

import json
from pathlib import Path

from experiments.photoshop_alt_frame_probe import AltFrameCase, run


def cases() -> list[AltFrameCase]:
    return [
        AltFrameCase(
            f"{font}_{line_count}lines",
            "\r".join(["СТРОКА"] * line_count),
            font,
            30.0,
            33.5,
        )
        for font in ("ArialMT", "Cambria")
        for line_count in (1, 3, 5)
    ]


def collect(output: Path) -> list[dict]:
    rows = json.loads(output.read_text(encoding="utf-8")) if output.exists() else []
    done = {row["id"] for row in rows}
    for case in cases():
        if case.case_id in done:
            continue
        row = run([case])[0]
        row.update(font=case.font_name, fontSize=case.font_size, leading=case.leading, lineCount=case.text.count("\r") + 1)
        rows.append(row)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"persisted {len(rows)}/{len(cases())}", flush=True)
    return rows


def analyze(rows: list[dict]) -> dict:
    residuals = {}
    for row in rows:
        residuals.setdefault(row["font"], []).append(
            row["minH"] - row["leading"] * (row["lineCount"] - 1)
        )
    spreads = {font: max(values) - min(values) for font, values in residuals.items()}
    maximum = max(spreads.values(), default=float("inf"))
    return {
        "formula": "font_inset + leading * (line_count - 1)",
        "line_counts": sorted({row["lineCount"] for row in rows}),
        "max_accumulated_error_px": maximum,
        "required_max_error_px": 1.0 / 32.0,
        "passed": maximum <= 1.0 / 32.0,
        "per_font_spread_px": spreads,
    }


if __name__ == "__main__":
    output = Path("tmp/alt_frame_probe/multiline.json")
    report = analyze(collect(output))
    output.with_name("multiline_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
