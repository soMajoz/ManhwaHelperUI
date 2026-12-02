"""A pre-registered nonlinear per-preset residual calibration experiment.

It consumes the immutable v2 case/phase protocol.  The adapter is deliberately
trained only from a case's calibration rows and never chooses a parameter from
that case's holdout rows.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from experiments.per_preset_refit_hypothesis import (
    BASE_THRESHOLD,
    PROTOCOL_PATH as BASE_PROTOCOL_PATH,
    ROOT as BASE_ROOT,
    Case,
    _load_case,
    _make_base_model,
    _partition,
    _rows_from_probabilities,
    _verify_protocol as verify_base_protocol,
)
from experiments.binary_fine_grid_edge_holdout import score


ROOT = Path("tmp/per_preset_nonlinear_refit")
PROTOCOL_PATH = ROOT / "protocol.json"
REPORT_PATH = ROOT / "report.json"
ADAPTER_CONFIG = {
    "model": "HistGradientBoostingClassifier",
    "max_iter": 120,
    "learning_rate": 0.07,
    "max_leaf_nodes": 12,
    "min_samples_leaf": 30,
    "l2_regularization": 2.0,
    "class_weight": "balanced",
    "random_state": 2081,
    "threshold": 0.5,
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze_protocol(root: Path = ROOT) -> dict[str, Any]:
    path = root / PROTOCOL_PATH.name
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    # Verify all target source checksums before writing this derivative protocol.
    base = verify_base_protocol(BASE_ROOT)
    payload = {
        "schema": "cooltype-per-preset-nonlinear-refit-protocol-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "base_protocol_sha256": _sha256(BASE_ROOT / BASE_PROTOCOL_PATH.name),
        "case_count": len(base["cases"]),
        "partition": base["partition"],
        "adapter": ADAPTER_CONFIG,
        "selection": "all hyperparameters fixed before evaluation; no per-case holdout selection",
    }
    root.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def _verify_protocol(root: Path) -> dict[str, Any]:
    path = root / PROTOCOL_PATH.name
    if not path.exists():
        raise RuntimeError("nonlinear protocol must be frozen before evaluation")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != "cooltype-per-preset-nonlinear-refit-protocol-v1":
        raise RuntimeError("unsupported nonlinear protocol")
    if payload.get("base_protocol_sha256") != _sha256(BASE_ROOT / BASE_PROTOCOL_PATH.name):
        raise RuntimeError("base case protocol changed after nonlinear protocol freeze")
    verify_base_protocol(BASE_ROOT)
    return payload


def _adapter_features(rows: list, base_probabilities: list[np.ndarray]) -> np.ndarray:
    return np.concatenate([np.column_stack((probabilities, row[0])) for probabilities, row in zip(base_probabilities, rows)])


def _adapt(base: HistGradientBoostingClassifier, calibration: list, holdout: list) -> tuple[list, list]:
    calibration_probabilities = [base.predict_proba(row[0])[:, 1] for row in calibration]
    x_calibration = _adapter_features(calibration, calibration_probabilities)
    y_calibration = np.concatenate([row[1] for row in calibration])
    adapter = HistGradientBoostingClassifier(**{key: value for key, value in ADAPTER_CONFIG.items() if key not in ("model", "threshold")})
    adapter.fit(x_calibration, y_calibration)
    base_holdout = [base.predict_proba(row[0])[:, 1] for row in holdout]
    adapted_probabilities = [adapter.predict_proba(np.column_stack((probabilities, row[0])))[:, 1] for probabilities, row in zip(base_holdout, holdout)]
    return _rows_from_probabilities(holdout, base_holdout, BASE_THRESHOLD), _rows_from_probabilities(holdout, adapted_probabilities, float(ADAPTER_CONFIG["threshold"]))


def run_experiment(root: Path = ROOT, output_path: Path = REPORT_PATH) -> dict[str, Any]:
    protocol = _verify_protocol(root)
    base_protocol = verify_base_protocol(BASE_ROOT)
    base = _make_base_model()
    results = []
    for raw_case in base_protocol["cases"]:
        case = Case(raw_case["name"], raw_case["font_name"], raw_case["reference"], raw_case["kind"], raw_case["profile"])
        calibration, holdout = _partition(_load_case(case), case)
        baseline_rows, adapted_rows = _adapt(base, calibration, holdout)
        baseline, adapted = score(baseline_rows, 0), score(adapted_rows, 0)
        results.append({
            "name": case.name, "font_name": case.font_name, "kind": case.kind,
            "calibration_tiles": len(calibration), "holdout_tiles": len(holdout),
            "baseline": baseline, "nonlinear_refit": adapted,
            "mismatch_delta": int(adapted["probe_mismatches"]) - int(baseline["probe_mismatches"]),
            "zero_mismatch": int(adapted["probe_mismatches"]) == 0,
        })
    baseline_total = sum(int(row["baseline"]["probe_mismatches"]) for row in results)
    refit_total = sum(int(row["nonlinear_refit"]["probe_mismatches"]) for row in results)
    report = {
        "schema": "cooltype-per-preset-nonlinear-refit-report-v1",
        "protocol_sha256": _sha256(root / PROTOCOL_PATH.name),
        "case_count": len(results), "results": results,
        "baseline_total_mismatches": baseline_total,
        "nonlinear_refit_total_mismatches": refit_total,
        "improved_cases": sum(row["mismatch_delta"] < 0 for row in results),
        "zero_mismatch_cases": sum(row["zero_mismatch"] for row in results),
        "decision": "supported_for_offline_calibration_only" if refit_total < baseline_total else "not_supported",
        "runtime_action": "none unless every required independent holdout is zero",
    }
    output_path = root / output_path.name if output_path.parent == ROOT else output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    freeze_protocol()
    print(json.dumps(run_experiment(), ensure_ascii=False, indent=2))
