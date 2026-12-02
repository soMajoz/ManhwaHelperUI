"""Strict eligibility gate for a bounded exact paragraph-run artifact."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from experiments.exact_paragraph_run_holdout_worker import REPORT_SCHEMA, _read


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def route_status(root: str | Path, *, min_cases: int = 15) -> dict:
    """Return eligible only for one intact atlas with a fresh exact holdout."""
    root = Path(root)
    try:
        freeze, _spec, _atlas = _read(root)
        report_path = root / "report.json"; report = json.loads(report_path.read_text(encoding="utf-8"))
        references_valid = all(
            Path(str(item.get("reference_path", ""))).is_file()
            and _sha256(Path(str(item["reference_path"]))) == item.get("reference_sha256")
            for item in report.get("cases", []) if isinstance(item, dict)
        )
        report_valid = (
            report.get("schema") == REPORT_SCHEMA and report.get("holdout_route_frozen") is True
            and report.get("route_freeze_path") == str((root / "route_freeze.json").resolve())
            and report.get("route_freeze_sha256") == _sha256(root / "route_freeze.json")
            and int(report.get("case_count", 0)) >= min_cases
            and len(report.get("cases", [])) == int(report.get("case_count", 0))
            and all(item.get("mismatches") == 0 and item.get("exact_alpha_ratio") == 1.0 for item in report.get("cases", []) if isinstance(item, dict))
            and references_valid
        )
        return {"eligible": bool(report_valid), "case_count": report.get("case_count", 0), "runtime_policy": "experimental_only; exact_paragraph_key_required; unknown_run_is_error"}
    except Exception as error:
        return {"eligible": False, "reason": type(error).__name__, "runtime_policy": "experimental_only; exact_paragraph_key_required; unknown_run_is_error"}
