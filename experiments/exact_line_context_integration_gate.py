"""Eligibility gate for the experimental checksum-bound exact line cache."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from experiments.exact_line_context_holdout_worker import _read


REPORT_SCHEMA = "cooltype-exact-line-context-holdout-report-v1"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def route_status(root: str | Path, *, min_cases: int = 15) -> dict:
    """Allow only an intact, independently captured exact line-cache holdout."""
    root = Path(root)
    policy = "experimental_only; exact_line_context_key_required; unknown_line_is_error"
    try:
        _read(root)
        freeze_path = root / "route_freeze.json"
        report = json.loads((root / "report.json").read_text(encoding="utf-8"))
        cases = report.get("cases", [])
        references_valid = all(
            isinstance(item, dict)
            and Path(str(item.get("reference_path", ""))).is_file()
            and _sha256(Path(str(item["reference_path"]))) == item.get("reference_sha256")
            for item in cases
        )
        valid = (
            report.get("schema") == REPORT_SCHEMA
            and report.get("holdout_route_frozen") is True
            and report.get("route_freeze_path") == str(freeze_path.resolve())
            and report.get("route_freeze_sha256") == _sha256(freeze_path)
            and int(report.get("case_count", 0)) >= min_cases
            and len(cases) == int(report.get("case_count", 0))
            and all(item.get("mismatches") == 0 and item.get("exact_alpha_ratio") == 1.0 for item in cases if isinstance(item, dict))
            and references_valid
        )
        return {"eligible": bool(valid), "case_count": report.get("case_count", 0), "runtime_policy": policy}
    except Exception as error:
        return {"eligible": False, "reason": type(error).__name__, "runtime_policy": policy}
