"""Fail-closed promotion gate for offline per-preset retraining.

An unknown font/profile may be *queued* for an offline Photoshop measurement,
but a fitted adapter is never a runtime fallback by itself.  It becomes
eligible only when every sealed holdout tile for that preset has zero logical
collision mismatches.  This module deliberately consumes reports produced by
offline experiments; it neither launches nor communicates with Photoshop.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_REPORT = Path("tmp/per_preset_calibration_budget/report.json")
DEFAULT_PROTOCOL = Path("tmp/per_preset_calibration_budget/protocol.json")
SCHEMA = "cooltype-per-preset-retraining-promotion-gate-v1"
REPORT_PROTOCOL_SCHEMAS = {
    "cooltype-per-preset-refit-report-v1": "cooltype-per-preset-refit-protocol-v1",
    "cooltype-per-preset-nonlinear-refit-report-v1": "cooltype-per-preset-nonlinear-refit-protocol-v1",
    "cooltype-per-preset-calibration-budget-report-v1": "cooltype-per-preset-calibration-budget-protocol-v1",
}


@dataclass(frozen=True)
class PresetPromotion:
    """The only two safe outcomes for a measured preset."""

    name: str
    eligible: bool
    reason: str


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _result_mismatches(result: dict[str, Any]) -> int:
    """Read the adapter's sealed holdout count from supported report schemas."""
    if "refit_zero_mismatch" in result:
        candidate = result.get("refit")
        declared_zero = result["refit_zero_mismatch"]
    else:
        candidate = result.get("nonlinear_refit")
        declared_zero = result.get("zero_mismatch")
    if not isinstance(candidate, dict) or not isinstance(declared_zero, bool):
        raise ValueError("preset result lacks a declared adapter holdout outcome")
    mismatches = candidate.get("probe_mismatches")
    if not isinstance(mismatches, int) or mismatches < 0:
        raise ValueError("preset result has an invalid holdout mismatch count")
    if declared_zero != (mismatches == 0):
        raise ValueError("preset result contradicts its declared zero-mismatch outcome")
    return mismatches


def evaluate_report(report: dict[str, Any], *, minimum_cases: int = 15) -> tuple[PresetPromotion, ...]:
    """Quarantine every preset that has even one independent holdout error."""
    if not isinstance(minimum_cases, int) or minimum_cases < 1:
        raise ValueError("minimum_cases must be positive")
    results = report.get("results")
    if not isinstance(results, list) or len(results) < minimum_cases:
        raise ValueError("retraining report does not cover the required number of presets")
    if report.get("case_count") != len(results):
        raise ValueError("retraining report case count is inconsistent")
    promotions: list[PresetPromotion] = []
    seen: set[str] = set()
    for result in results:
        if not isinstance(result, dict) or not isinstance(result.get("name"), str) or not result["name"]:
            raise ValueError("retraining report has an unnamed preset")
        name = result["name"]
        if name in seen:
            raise ValueError("retraining report repeats a preset")
        seen.add(name)
        mismatches = _result_mismatches(result)
        promotions.append(PresetPromotion(
            name=name,
            eligible=mismatches == 0,
            reason="independent holdout has zero mismatches" if mismatches == 0 else f"quarantined: {mismatches} independent holdout mismatches",
        ))
    return tuple(promotions)


def build_gate(
    report_path: str | Path = DEFAULT_REPORT,
    protocol_path: str | Path = DEFAULT_PROTOCOL,
    output_path: str | Path | None = None,
    *,
    minimum_cases: int = 15,
) -> dict[str, Any]:
    """Bind promotion decisions to the exact sealed report and protocol.

    The generated JSON is suitable for an initialization/save workflow to
    decide between ``queue_offline_calibration`` and ``use_verified_route``.
    It intentionally never grants an unlisted preset a heuristic route.
    """
    report_path, protocol_path = Path(report_path), Path(protocol_path)
    if not report_path.is_file() or not protocol_path.is_file():
        raise FileNotFoundError("sealed retraining report and protocol are required")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if not isinstance(report, dict) or not isinstance(protocol, dict):
        raise ValueError("retraining report and protocol must be JSON objects")
    expected_protocol_schema = REPORT_PROTOCOL_SCHEMAS.get(report.get("schema"))
    if expected_protocol_schema is None or protocol.get("schema") != expected_protocol_schema:
        raise ValueError("retraining report/protocol schema pair is unsupported")
    if report.get("protocol_sha256") != _sha256(protocol_path):
        raise LookupError("retraining report is not bound to the supplied protocol")
    promotions = evaluate_report(report, minimum_cases=minimum_cases)
    eligible = [item.name for item in promotions if item.eligible]
    quarantined = [{"name": item.name, "reason": item.reason} for item in promotions if not item.eligible]
    output = {
        "schema": SCHEMA,
        "runtime_policy": "unknown_preset_is_queue_offline_calibration; unverified_or_nonzero_holdout_is_error; Photoshop_prohibited_at_runtime",
        "report_file": str(report_path),
        "report_sha256": _sha256(report_path),
        "protocol_file": str(protocol_path),
        "protocol_sha256": _sha256(protocol_path),
        "minimum_cases": minimum_cases,
        "measured_case_count": len(promotions),
        "eligible_presets": eligible,
        "quarantined_presets": quarantined,
        "passed": bool(eligible) and not quarantined,
    }
    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    return output


def action_for_preset(gate: dict[str, Any], preset_name: str) -> str:
    """Return a fail-closed workflow action without attempting prediction."""
    if preset_name in gate.get("eligible_presets", []):
        return "use_verified_route"
    if any(item.get("name") == preset_name for item in gate.get("quarantined_presets", [])):
        return "error_unverified_retraining"
    return "queue_offline_calibration"


if __name__ == "__main__":
    print(json.dumps(build_gate(output_path=Path("tmp/per_preset_retraining_gate/report.json")), ensure_ascii=False, indent=2))
