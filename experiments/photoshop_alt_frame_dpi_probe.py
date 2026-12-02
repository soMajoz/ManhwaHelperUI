# -*- coding: utf-8 -*-
"""Offline validation of point-to-pixel scaling at different document DPI."""
from __future__ import annotations

import json
from pathlib import Path

from experiments.photoshop_alt_frame_probe import AltFrameCase, run


def cases() -> list[AltFrameCase]:
    return [
        AltFrameCase(
            f"ArialMT_dpi{int(dpi)}_{lines}line", "СТРОКА" if lines == 1 else "СТРОКА\rВТОРАЯ",
            "ArialMT", 18.0, 22.0, dpi=dpi,
        )
        for dpi in (72.0, 144.0)
        for lines in (1, 2)
    ]


def collect(output: Path) -> list[dict]:
    rows = json.loads(output.read_text(encoding="utf-8")) if output.exists() else []
    done = {row["id"] for row in rows}
    for case in cases():
        if case.case_id in done:
            continue
        row = run([case])[0]
        row.update(dpi=case.dpi, fontSizePt=case.font_size, leadingPt=case.leading, lineCount=case.text.count("\r") + 1)
        rows.append(row)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"persisted {len(rows)}/{len(cases())}", flush=True)
    return rows


def analyze(rows: list[dict]) -> dict:
    single = {row["dpi"]: row["minH"] for row in rows if row["lineCount"] == 1}
    scale_error = abs(single[144.0] - single[72.0])
    leading_errors = []
    for row in rows:
        if row["lineCount"] == 2:
            expected = row["leadingPt"]
            leading_errors.append(abs((row["minH"] - single[row["dpi"]]) - expected))
    maximum = max([scale_error, *leading_errors])
    return {"max_scaling_error_px": maximum, "required_max_error_px": 1.0 / 32.0, "passed": maximum <= 1.0 / 32.0}


if __name__ == "__main__":
    output = Path("tmp/alt_frame_probe/dpi.json")
    report = analyze(collect(output))
    output.with_name("dpi_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
