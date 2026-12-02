"""Fail-closed release evidence gate for context-token visual parity."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def _bounded_exact_status(root: Path) -> dict | None:
    path = root / "context_exact_holdout" / "report.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        from experiments.context_bounded_exact_holdout import REPORT_SCHEMA, build_report
        required = ("route_freeze_path", "atlas_manifest_path", "reference_path")
        if data.get("schema") != REPORT_SCHEMA or any(not isinstance(data.get(key), str) for key in required):
            raise LookupError("invalid bounded exact holdout schema")
        # Rebuild the evidence in-memory: this rechecks the frozen source hashes,
        # manifest coverage/checksums, phase binding and independent alpha bytes.
        from experiments.exact_document_run_atlas import _spec_from_payload
        spec = _spec_from_payload(data.get("spec"))
        checked = build_report(
            spec=spec, phase=int(data["phase"]), freeze_path=data["route_freeze_path"],
            manifest_path=data["atlas_manifest_path"], reference_path=data["reference_path"], output_path=path.with_suffix(".verify.tmp"),
        )
        path.with_suffix(".verify.tmp").unlink(missing_ok=True)
        valid = (
            data.get("route_freeze_sha256") == checked["route_freeze_sha256"]
            and data.get("atlas_manifest_sha256") == checked["atlas_manifest_sha256"]
            and data.get("reference_sha256") == checked["reference_sha256"]
            and data.get("runtime_key") == checked["runtime_key"]
            and data.get("mismatches") == 0 and data.get("exact_alpha_ratio") == 1.0
        )
        return {"source": str(path), "passed": valid, "scope": checked["scope"], "mismatches": data.get("mismatches")}
    except Exception as error:
        return {"source": str(path), "passed": False, "reason": f"invalid_bounded_exact_holdout:{type(error).__name__}"}


def context_visual_holdout_status(root: Path = Path("tmp")) -> dict:
    bounded = _bounded_exact_status(root)
    if bounded is not None:
        return bounded
    path = root / "context_token_atlas" / "context_token_holdout_report.json"
    if not path.is_file():
        return {"source": str(path), "passed": False, "reason": "missing_context_token_truly_fresh_holdout"}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"source": str(path), "passed": False, "reason": "unreadable_context_token_holdout"}
    holdouts = data.get("holdouts")
    if data.get("schema") != "cooltype-context-token-holdout-v1" or not isinstance(holdouts, list) or not holdouts:
        return {"source": str(path), "passed": False, "reason": "invalid_context_token_holdout_schema"}
    checked = []
    for item in holdouts:
        if not isinstance(item, dict):
            return {"source": str(path), "passed": False, "reason": "invalid_context_token_holdout_entry"}
        reference = Path(str(item.get("reference_path", "")))
        manifest = Path(str(item.get("atlas_manifest_path", "")))
        reference_hash = str(item.get("reference_sha256", ""))
        manifest_hash = str(item.get("atlas_manifest_sha256", ""))
        files_match = (
            reference.is_file() and manifest.is_file()
            and hashlib.sha256(reference.read_bytes()).hexdigest() == reference_hash
            and hashlib.sha256(manifest.read_bytes()).hexdigest() == manifest_hash
        )
        valid = (
            item.get("kind") == "truly_fresh_holdout"
            and item.get("route_frozen_before_holdout") is True
            and files_match
            and int(item.get("mismatches", -1)) == 0
            and float(item.get("exact_alpha_ratio", 0.0)) == 1.0
        )
        checked.append({"reference_path": str(reference), "valid": valid, "mismatches": item.get("mismatches")})
    return {"source": str(path), "passed": bool(checked) and all(item["valid"] for item in checked), "holdouts": checked}
