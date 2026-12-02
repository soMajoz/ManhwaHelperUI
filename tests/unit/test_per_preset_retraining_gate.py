import hashlib
import json

import pytest

from experiments.per_preset_retraining_gate import action_for_preset, build_gate, evaluate_report


def _report(count: int, *, mismatches: int = 0) -> dict:
    return {
        "schema": "cooltype-per-preset-calibration-budget-report-v1",
        "case_count": count,
        "results": [
            {
                "name": f"preset_{index}",
                "nonlinear_refit": {"probe_mismatches": mismatches},
                "zero_mismatch": mismatches == 0,
            }
            for index in range(count)
        ],
    }


def test_gate_promotes_only_exact_independent_holdouts(tmp_path):
    protocol = tmp_path / "protocol.json"
    protocol.write_text(json.dumps({"schema": "cooltype-per-preset-calibration-budget-protocol-v1"}), encoding="utf-8")
    report = _report(15)
    report["protocol_sha256"] = hashlib.sha256(protocol.read_bytes()).hexdigest()
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")

    gate = build_gate(report_path, protocol, minimum_cases=15)

    assert len(gate["eligible_presets"]) == 15
    assert not gate["quarantined_presets"]
    assert action_for_preset(gate, "preset_1") == "use_verified_route"
    assert action_for_preset(gate, "unknown") == "queue_offline_calibration"


def test_gate_quarantines_nonzero_and_refuses_short_or_inconsistent_reports(tmp_path):
    protocol = tmp_path / "protocol.json"
    protocol.write_text(json.dumps({"schema": "cooltype-per-preset-calibration-budget-protocol-v1"}), encoding="utf-8")
    report = _report(15, mismatches=1)
    report["protocol_sha256"] = hashlib.sha256(protocol.read_bytes()).hexdigest()
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report), encoding="utf-8")

    gate = build_gate(path, protocol)
    assert not gate["eligible_presets"]
    assert action_for_preset(gate, "preset_0") == "error_unverified_retraining"
    with pytest.raises(ValueError, match="required number"):
        evaluate_report(_report(14))
    broken = _report(15)
    broken["results"][0]["zero_mismatch"] = False
    with pytest.raises(ValueError, match="contradicts"):
        evaluate_report(broken)
    report["schema"] = "unrecognized"
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="schema pair"):
        build_gate(path, protocol)
