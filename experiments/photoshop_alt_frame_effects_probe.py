# -*- coding: utf-8 -*-
"""Offline validation that layer effects expand ink, not paragraph geometry."""
from __future__ import annotations

import json
from pathlib import Path

from experiments.photoshop_alt_frame_probe import AltFrameCase, run


def cases() -> list[AltFrameCase]:
    return [
        AltFrameCase(f"{font}_stroke{int(stroke)}", "СТРОКА", font, 30.0, 36.0, layer_stroke_px=stroke)
        for font in ("2v_CCWildWordsRoman", "ArialMT")
        for stroke in (3.0, 8.0)
    ]


def collect(output: Path) -> list[dict]:
    rows = json.loads(output.read_text(encoding="utf-8")) if output.exists() else []
    done = {row["id"] for row in rows}
    for case in cases():
        if case.case_id in done:
            continue
        row = run([case])[0]
        row.update(font=case.font_name, strokePx=case.layer_stroke_px)
        rows.append(row)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"persisted {len(rows)}/{len(cases())}", flush=True)
    return rows


def analyze(rows: list[dict], normal_heights: dict[str, float] | None = None) -> dict:
    normal_heights = normal_heights or {"2v_CCWildWordsRoman": 22.765625, "ArialMT": 21.5}
    errors = [abs(row["minH"] - normal_heights[row["font"]]) for row in rows]
    maximum = max(errors, default=float("inf"))
    return {"max_frame_delta_px": maximum, "passed": maximum <= 1.0 / 64.0}


if __name__ == "__main__":
    output = Path("tmp/alt_frame_probe/layer_effects.json")
    report = analyze(collect(output))
    output.with_name("layer_effects_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
