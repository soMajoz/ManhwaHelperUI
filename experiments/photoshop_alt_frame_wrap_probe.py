# -*- coding: utf-8 -*-
"""Offline Photoshop ground truth for paragraph wrapping and horizontal scale."""
from __future__ import annotations

import json
from pathlib import Path

from experiments.photoshop_alt_frame_probe import AltFrameCase, run
from experiments.local_photoshop_line_breaker import local_line_count
from experiments.local_alt_frame_predictor import font_index
from core.typesetting.style import TypesetTextStyle

TEXT = "ЭТО ДЛИННАЯ СТРОКА ДЛЯ ПРОВЕРКИ ПЕРЕНОСА"
LONG_WORD = "СВЕРХДЛИННОЕСЛОВОБЕЗПРОБЕЛОВ"


def cases() -> list[AltFrameCase]:
    arial = [
        AltFrameCase(
            f"ArialMT_wrap_w{int(width)}_h{int(scale)}", TEXT, "ArialMT", 30.0, 33.5,
            width=width, height=480.0, horizontal_scale=scale,
        )
        for width in (120.0, 180.0, 240.0)
        for scale in (80.0, 120.0)
    ]
    tracked = [
        AltFrameCase(
            f"Cambria_wrap_w{int(width)}_tracking{tracking:+d}", TEXT, "Cambria", 30.0, 33.5,
            width=width, tracking=float(tracking),
        )
        for width in (160.0, 220.0)
        for tracking in (-50, 100)
    ]
    unbreakable = [
        AltFrameCase(
            f"{font}_longword_w{int(width)}", LONG_WORD, font, 30.0, 33.5,
            width=width,
        )
        for font in ("ArialMT", "Cambria")
        for width in (90.0, 140.0)
    ]
    return arial + tracked + unbreakable


def collect(output: Path) -> list[dict]:
    rows = json.loads(output.read_text(encoding="utf-8")) if output.exists() else []
    rows = [row for row in rows if row.get("probeVersion") == 2]
    done = {row["id"] for row in rows}
    for case in cases():
        if case.case_id in done:
            continue
        row = run([case])[0]
        row.update(probeVersion=2, font=case.font_name, fontSize=case.font_size, leading=case.leading, width=case.width, horizontalScale=case.horizontal_scale, tracking=case.tracking, text=case.text)
        rows.append(row)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"persisted {len(rows)}/{len(cases())}", flush=True)
    return rows


def analyze(rows: list[dict], font_insets: dict[str, float] | None = None) -> dict:
    font_insets = font_insets or {"ArialMT": 21.5, "Cambria": 21.0}
    details = []
    for row in rows:
        actual = round((row["minH"] - font_insets[row["font"]]) / row["leading"]) + 1
        path, _ = font_index()[row["font"]]
        style = TypesetTextStyle(
            font_path=str(path), font_size_pt=row["fontSize"],
            horizontal_scale=row["horizontalScale"], tracking=row.get("tracking", 0.0), hyphenation_enabled=False,
        )
        predicted = local_line_count(row["text"], str(path), style, row["width"], dpi=72.0)
        details.append({"id": row["id"], "actual": actual, "predicted": predicted})
    return {
        "cases": len(details),
        "exact": sum(item["actual"] == item["predicted"] for item in details),
        "passed": all(item["actual"] == item["predicted"] for item in details),
        "details": details,
    }


if __name__ == "__main__":
    output = Path("tmp/alt_frame_probe/wrap.json")
    report = analyze(collect(output))
    output.with_name("wrap_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
