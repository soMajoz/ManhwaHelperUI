# -*- coding: utf-8 -*-
"""Photoshop-only collector plus local comparison for Shadow and Outer Glow."""
from __future__ import annotations

import json
from pathlib import Path

from experiments.local_cooltype_api import EffectSpec, LocalCoolTypeEngine, LocalTextSpec
from experiments.photoshop_alt_frame_probe import AltFrameCase, run


def cases() -> list[AltFrameCase]:
    return [
        AltFrameCase("ArialMT_effect_normal", "СТРОКА", "ArialMT", 30.0, 36.0),
        AltFrameCase("ArialMT_effect_shadow", "СТРОКА", "ArialMT", 30.0, 36.0, shadow_distance_px=10, shadow_angle_deg=45, shadow_size_px=4, shadow_opacity=.8),
        AltFrameCase("ArialMT_effect_glow", "СТРОКА", "ArialMT", 30.0, 36.0, glow_size_px=8, glow_spread=.25, glow_opacity=.7),
        AltFrameCase("ArialMT_effect_combo", "СТРОКА", "ArialMT", 30.0, 36.0, layer_stroke_px=3, shadow_distance_px=10, shadow_angle_deg=45, shadow_size_px=4, shadow_opacity=.8, glow_size_px=8, glow_spread=.25, glow_opacity=.7),
    ]


def collect(output: Path) -> list[dict]:
    rows = json.loads(output.read_text(encoding="utf-8")) if output.exists() else []
    done = {row["id"] for row in rows}
    for case in cases():
        if case.case_id in done:
            continue
        row = run([case])[0]
        row["effect"] = case.case_id.rsplit("_", 1)[-1]
        rows.append(row)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"persisted {len(rows)}/{len(cases())}", flush=True)
    return rows


def analyze(rows: list[dict], coefficients: list[float]) -> dict:
    normal = next(row for row in rows if row["effect"] == "normal")
    specs = {
        "normal": EffectSpec(),
        "shadow": EffectSpec(shadow_distance_px=10, shadow_angle_deg=45, shadow_size_px=4, shadow_opacity=.8),
        "glow": EffectSpec(glow_size_px=8, glow_spread=.25, glow_opacity=.7),
        "combo": EffectSpec(stroke_px=3, shadow_distance_px=10, shadow_angle_deg=45, shadow_size_px=4, shadow_opacity=.8, glow_size_px=8, glow_spread=.25, glow_opacity=.7),
    }
    engine = LocalCoolTypeEngine(coefficients)
    local = {name: engine.evaluate(LocalTextSpec("СТРОКА", "ArialMT", 30, 420, 36, effects=effect)) for name, effect in specs.items()}
    local_normal = local["normal"].visual_bounds
    details = []
    for row in rows:
        name = row["effect"]
        ps_height_delta = (row["inkBottom"] - row["inkTop"]) - (normal["inkBottom"] - normal["inkTop"])
        bounds = local[name].visual_bounds
        local_height_delta = (bounds[3] - bounds[1]) - (local_normal[3] - local_normal[1])
        details.append({"effect": name, "frame_delta": row["minH"] - normal["minH"], "photoshop_height_delta": ps_height_delta, "local_height_delta": local_height_delta})
    max_frame = max(abs(item["frame_delta"]) for item in details)
    max_bounds = max(abs(item["photoshop_height_delta"] - item["local_height_delta"]) for item in details)
    return {"frame_passed": max_frame <= 1 / 64, "bounds_max_error_px": max_bounds, "bounds_passed": max_bounds <= 1.0, "passed": max_frame <= 1 / 64 and max_bounds <= 1.0, "details": details}


if __name__ == "__main__":
    root = Path("tmp/alt_frame_probe")
    coefficients = json.loads((root / "predictor.json").read_text(encoding="utf-8"))["coefficients"]
    report = analyze(collect(root / "shadow_glow.json"), coefficients)
    (root / "shadow_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (root / "glow_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
