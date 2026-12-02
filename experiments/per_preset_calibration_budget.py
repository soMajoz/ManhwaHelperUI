"""Measure a pre-registered 75% offline calibration budget on 15 presets."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from experiments.binary_fine_grid_edge_holdout import score
from experiments.per_preset_nonlinear_refit import ADAPTER_CONFIG, _adapt
from experiments.per_preset_refit_hypothesis import (
    Case,
    PROTOCOL_PATH as BASE_PROTOCOL_PATH,
    ROOT as BASE_ROOT,
    _load_case,
    _make_base_model,
    _verify_protocol as verify_base_protocol,
)
from experiments.cooltype_compat_lab import GLYPH_GRID_TEXT, SPARSE_GLYPH_GRID_TEXT


ROOT = Path("tmp/per_preset_calibration_budget")
PROTOCOL_PATH = ROOT / "protocol.json"
REPORT_PATH = ROOT / "report.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _partition_75(rows: list, case: Case) -> tuple[list, list]:
    glyph_count = len(SPARSE_GLYPH_GRID_TEXT) if case.kind == "sparse" else len(GLYPH_GRID_TEXT)
    calibration, holdout = [], []
    for index, row in enumerate(rows):
        phase_index = index // glyph_count
        (holdout if phase_index % 4 == 3 else calibration).append(row)
    if not calibration or not holdout:
        raise RuntimeError("75% partition must contain both calibration and holdout rows")
    return calibration, holdout


def freeze_protocol(root: Path = ROOT) -> dict[str, Any]:
    path = root / PROTOCOL_PATH.name
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    base = verify_base_protocol(BASE_ROOT)
    payload = {
        "schema": "cooltype-per-preset-calibration-budget-protocol-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "base_protocol_sha256": _sha256(BASE_ROOT / BASE_PROTOCOL_PATH.name),
        "case_count": len(base["cases"]),
        "calibration": "all phase rows except phase_index % 4 == 3",
        "holdout": "phase_index % 4 == 3; never read by the per-preset adapter during fit",
        "adapter": ADAPTER_CONFIG,
    }
    root.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def _verify_protocol(root: Path) -> dict[str, Any]:
    path = root / PROTOCOL_PATH.name
    if not path.exists():
        raise RuntimeError("budget protocol must be frozen before evaluation")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != "cooltype-per-preset-calibration-budget-protocol-v1":
        raise RuntimeError("unsupported calibration budget protocol")
    if payload.get("base_protocol_sha256") != _sha256(BASE_ROOT / BASE_PROTOCOL_PATH.name):
        raise RuntimeError("base protocol changed after budget freeze")
    verify_base_protocol(BASE_ROOT)
    return payload


def run_experiment(root: Path = ROOT, output_path: Path = REPORT_PATH) -> dict[str, Any]:
    protocol = _verify_protocol(root)
    base_protocol = verify_base_protocol(BASE_ROOT)
    base = _make_base_model()
    results = []
    for raw_case in base_protocol["cases"]:
        case = Case(raw_case["name"], raw_case["font_name"], raw_case["reference"], raw_case["kind"], raw_case["profile"])
        calibration, holdout = _partition_75(_load_case(case), case)
        baseline_rows, adapted_rows = _adapt(base, calibration, holdout)
        baseline, adapted = score(baseline_rows, 0), score(adapted_rows, 0)
        results.append({
            "name": case.name, "font_name": case.font_name, "kind": case.kind,
            "calibration_tiles": len(calibration), "holdout_tiles": len(holdout),
            "baseline": baseline, "nonlinear_refit": adapted,
            "mismatch_delta": int(adapted["probe_mismatches"]) - int(baseline["probe_mismatches"]),
            "zero_mismatch": int(adapted["probe_mismatches"]) == 0,
        })
    baseline_total = sum(int(item["baseline"]["probe_mismatches"]) for item in results)
    refit_total = sum(int(item["nonlinear_refit"]["probe_mismatches"]) for item in results)
    report = {
        "schema": "cooltype-per-preset-calibration-budget-report-v1",
        "protocol_sha256": _sha256(root / PROTOCOL_PATH.name),
        "case_count": len(results), "results": results,
        "baseline_total_mismatches": baseline_total,
        "nonlinear_refit_total_mismatches": refit_total,
        "improved_cases": sum(item["mismatch_delta"] < 0 for item in results),
        "zero_mismatch_cases": sum(item["zero_mismatch"] for item in results),
        "decision": "supported_for_offline_calibration_only" if refit_total < baseline_total else "not_supported",
        "runtime_action": "none unless all independent holdouts are zero",
    }
    output_path = root / output_path.name if output_path.parent == ROOT else output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    freeze_protocol()
    print(json.dumps(run_experiment(), ensure_ascii=False, indent=2))
