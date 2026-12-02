# -*- coding: utf-8 -*-
"""Offline ground truth for scale and faux-style effects on paragraph frames."""
from __future__ import annotations

import json
from pathlib import Path

from experiments.photoshop_alt_frame_probe import AltFrameCase, run


def cases() -> list[AltFrameCase]:
    variants = (
        ("normal", 100.0, False, False),
        ("v80", 80.0, False, False),
        ("v120", 120.0, False, False),
        ("fauxBold", 100.0, True, False),
        ("fauxItalic", 100.0, False, True),
        ("fauxBoldItalic", 100.0, True, True),
    )
    base = [
        AltFrameCase(
            f"{font}_{name}", "СТРОКА", font, 30.0, 36.0,
            vertical_scale=vertical_scale, faux_bold=bold, faux_italic=italic,
        )
        for font in ("2v_CCWildWordsRoman", "ArialMT")
        for name, vertical_scale, bold, italic in variants
    ]
    size_sweep = [
        AltFrameCase(
            f"ArialMT_{int(size)}_{name}", "СТРОКА", "ArialMT", size, size * 1.2,
            faux_bold=bold,
        )
        for size in (18.0, 42.0)
        for name, bold in (("normal", False), ("fauxBold", True))
    ]
    horizontal_sweep = [
        AltFrameCase(
            f"{font}_h{int(scale)}", "СТРОКА", font, 30.0, 36.0,
            horizontal_scale=scale,
        )
        for font in ("2v_CCWildWordsRoman", "ArialMT")
        for scale in (80.0, 120.0)
    ]
    return base + size_sweep + horizontal_sweep


def collect(output: Path) -> list[dict]:
    rows = json.loads(output.read_text(encoding="utf-8")) if output.exists() else []
    done = {row["id"] for row in rows}
    for case in cases():
        if case.case_id in done:
            continue
        row = run([case])[0]
        row.update(
            font=case.font_name, fontSize=case.font_size,
            horizontalScale=case.horizontal_scale,
            verticalScale=case.vertical_scale,
            fauxBold=case.faux_bold, fauxItalic=case.faux_italic,
        )
        rows.append(row)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"persisted {len(rows)}/{len(cases())}", flush=True)
    return rows


def analyze(rows: list[dict]) -> dict:
    normal = {(row["font"], row["fontSize"]): row["minH"] for row in rows if row["id"].endswith("normal")}
    bold_errors, scale_deltas, horizontal_deltas, italic_deltas = [], [], [], []
    for row in rows:
        key = (row["font"], row["fontSize"])
        if key not in normal:
            continue
        delta = row["minH"] - normal[key]
        if row["fauxBold"] and not row["fauxItalic"]:
            bold_errors.append(abs(delta - row["fontSize"] * 5.0 / 384.0))
        elif row["fauxItalic"] and not row["fauxBold"]:
            italic_deltas.append(abs(delta))
        elif row["verticalScale"] != 100.0:
            scale_deltas.append(abs(delta))
        elif row.get("horizontalScale", 100.0) != 100.0:
            horizontal_deltas.append(abs(delta))
    maximum = max([*bold_errors, *scale_deltas, *horizontal_deltas, *italic_deltas], default=float("inf"))
    return {
        "faux_bold_formula": "font_size * 5/384",
        "vertical_scale_affects_frame": False,
        "horizontal_scale_affects_inset": False,
        "faux_italic_affects_frame": False,
        "max_rule_error_px": maximum,
        "required_max_error_px": 1.0 / 64.0,
        "passed": maximum <= 1.0 / 64.0 + 1e-12,
    }


if __name__ == "__main__":
    output = Path("tmp/alt_frame_probe/transforms.json")
    rows = collect(output)
    report = analyze(rows)
    output.with_name("transforms_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
