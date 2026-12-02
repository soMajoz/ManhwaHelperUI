# -*- coding: utf-8 -*-
"""Offline validation of baseline shift versus paragraph frame geometry."""
from __future__ import annotations

import json
from pathlib import Path

from experiments.photoshop_alt_frame_probe import AltFrameCase, run


def cases() -> list[AltFrameCase]:
    return [
        AltFrameCase(f"{font}_baseline{shift:+g}", "СТРОКА", font, 30.0, 36.0, baseline_shift=shift)
        for font in ("2v_CCWildWordsRoman", "ArialMT")
        for shift in (-10.0, 0.0, 10.0)
    ]


def collect(output: Path) -> list[dict]:
    rows = json.loads(output.read_text(encoding="utf-8")) if output.exists() else []
    done = {row["id"] for row in rows}
    for case in cases():
        if case.case_id in done:
            continue
        row = run([case])[0]
        row.update(font=case.font_name, baselineShift=case.baseline_shift)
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
    return {"max_frame_spread_px": maximum, "passed": maximum <= 1.0 / 64.0, "per_font_spread_px": spreads}


if __name__ == "__main__":
    output = Path("tmp/alt_frame_probe/baseline_shift.json")
    report = analyze(collect(output))
    output.with_name("baseline_shift_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
