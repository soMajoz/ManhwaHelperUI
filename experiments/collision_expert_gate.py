# -*- coding: utf-8 -*-
"""Fail-closed gate for experimental CoolType collision experts.

An expert may improve agreement and still be unsafe for integration.  This gate
marks an expert ready only when every independent validation/holdout metric has
zero probe mismatches.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _metric_items(value: Any, prefix: str = "") -> list[tuple[str, dict]]:
    if isinstance(value, dict) and "probe_mismatches" in value:
        return [(prefix.rstrip("."), value)]
    if not isinstance(value, dict):
        return []
    items: list[tuple[str, dict]] = []
    for key, child in value.items():
        child_prefix = f"{prefix}{key}."
        items.extend(_metric_items(child, child_prefix))
    return items


def _expert_status(name: str, report: dict, *, candidate_only: bool = False) -> dict:
    metrics = [(key, value) for key, value in _metric_items(report) if key.endswith("model") or ".model" in key or key.startswith("out_of_fold")]
    if not metrics:
        metrics = _metric_items(report)
    mismatches = {key: int(value.get("probe_mismatches", 0)) for key, value in metrics}
    total = sum(mismatches.values())
    worst_name = max(mismatches, key=mismatches.get) if mismatches else None
    return {
        "expert": name,
        "ready": (not candidate_only) and total == 0 and bool(mismatches),
        "candidate_only": candidate_only,
        "total_mismatches": total,
        "worst_metric": worst_name,
        "worst_metric_mismatches": mismatches.get(worst_name) if worst_name else None,
        "metrics": mismatches,
    }


def build_gate(root: Path = Path("tmp/cooltype_glyph_grid")) -> dict:
    specs = [
        ("sans_display", root / "sans_expert_lofo.json", False),
        ("small_sans", root / "small_sans_expert_holdout.json", False),
        ("serif", root / "serif_expert_holdout.json", True),
    ]
    experts = []
    for name, path, candidate_only in specs:
        if not path.exists():
            experts.append({"expert": name, "ready": False, "missing_report": str(path)})
            continue
        report = json.loads(path.read_text(encoding="utf-8"))
        experts.append(_expert_status(name, report, candidate_only=candidate_only or report.get("gate_decision") == "candidate_only_not_routed"))
    output = {
        "schema": "cooltype-collision-expert-gate-v1",
        "passed": all(item.get("ready", False) for item in experts),
        "experts": experts,
        "policy": "ready requires zero probe mismatches on all independent validation/holdout metrics",
    }
    (root / "collision_expert_gate.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    return output


if __name__ == "__main__":
    print(json.dumps(build_gate(), indent=2))
