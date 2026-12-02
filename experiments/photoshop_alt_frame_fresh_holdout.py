# -*- coding: utf-8 -*-
"""Truly-fresh fonts/sizes for a frozen local Alt-frame model."""
from __future__ import annotations

import json
from pathlib import Path

from experiments.local_alt_frame_predictor import predict_min_height
from experiments.photoshop_alt_frame_probe import AltFrameCase, run

FONTS = ("Constantia", "Corbel", "Candara", "FranklinGothic-Book", "Garamond", "Consolas")


def cases() -> list[AltFrameCase]:
    result = []
    for font in FONTS:
        result.extend(
            (
                AltFrameCase(f"{font}_fresh_single", "СТРОКА", font, 23.5, 28.2),
                AltFrameCase(f"{font}_fresh_double", "СТРОКА\rВТОРАЯ", font, 37.25, 44.75),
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
        row.update(
            probeVersion=2,
            font=case.font_name,
            fontSize=case.font_size,
            leading=case.leading,
            lineCount=case.text.count("\r") + 1,
        )
        rows.append(row)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"persisted {len(rows)}/{len(cases())}", flush=True)
    return rows


def validate(rows: list[dict], model_report: dict) -> dict:
    coefficients = model_report["coefficients"]
    details = []
    for row in rows:
        predicted = predict_min_height(
            row["font"], row["fontSize"], row["leading"], row["lineCount"], coefficients
        )
        error = abs(predicted - row["minH"])
        details.append({"id": row["id"], "actual": row["minH"], "predicted": predicted, "error": error})
    errors = [item["error"] for item in details]
    return {
        "frozen_model_source": "tmp/alt_frame_probe/predictor.json",
        "cases": len(rows),
        "fonts": sorted({row["font"] for row in rows}),
        "mae_px": sum(errors) / len(errors),
        "max_error_px": max(errors),
        "required_max_error_px": 1.0 / 64.0,
        "passed": max(errors) <= 1.0 / 64.0,
        "details": details,
    }


if __name__ == "__main__":
    root = Path("tmp/alt_frame_probe")
    rows = collect(root / "fresh_holdout.json")
    report = validate(rows, json.loads((root / "predictor.json").read_text(encoding="utf-8")))
    (root / "fresh_holdout_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
