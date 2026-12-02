"""Fail-closed eligibility gate for an experimental glyph-atlas route."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from experiments.offline_glyph_atlas_calibration_queue import PROMOTION_SCHEMA


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def route_status(promotion_path: str | Path, holdout_path: str | Path, *, min_cases: int = 15) -> dict:
    """Return eligibility only for checksum-bound promotion plus fresh passing holdout."""
    promotion_path, holdout_path = map(Path, (promotion_path, holdout_path))
    try:
        promotion = json.loads(promotion_path.read_text(encoding="utf-8")); holdout = json.loads(holdout_path.read_text(encoding="utf-8"))
        manifest = Path(str(promotion["manifest_file"])); independent = Path(str(promotion["independent_phase_file"]))
        promotion_ok = (
            promotion.get("schema") == PROMOTION_SCHEMA and promotion.get("passed") is True
            and manifest.is_file() and independent.is_file()
            and promotion.get("manifest_sha256") == _sha256(manifest)
            and promotion.get("independent_phase_sha256") == _sha256(independent)
            and promotion.get("independent_phase", {}).get("mismatches") == 0
            and promotion.get("independent_phase", {}).get("exact_alpha_ratio") == 1.0
        )
        cases = holdout.get("cases")
        # A report can be rewritten or copied after a promotion.  Integration
        # evidence therefore needs an explicitly pre-frozen holdout route and
        # checksum-bound reference records, not merely a passing summary.
        references = holdout.get("references")
        references_ok = isinstance(references, list) and len(references) >= min_cases and all(
            isinstance(item, dict)
            and Path(str(item.get("path", ""))).is_file()
            and item.get("sha256") == _sha256(Path(str(item["path"])))
            for item in references
        )
        holdout_ok = isinstance(cases, list) and len(cases) >= min_cases and holdout.get("holdout_route_frozen") is True and references_ok and holdout.get("all_mutual_support_within_1px") is True and all(item.get("mutual_support_within_1px") is True for item in cases if isinstance(item, dict))
        fresh_after_promotion = holdout_path.stat().st_mtime_ns >= promotion_path.stat().st_mtime_ns
        return {"eligible": promotion_ok and holdout_ok and fresh_after_promotion, "promotion_ok": promotion_ok, "holdout_ok": holdout_ok, "fresh_after_promotion": fresh_after_promotion, "case_count": len(cases) if isinstance(cases, list) else 0, "runtime_policy": "experimental_only; no_main_app_integration_without_explicit_promotion"}
    except Exception as error:
        return {"eligible": False, "reason": f"invalid_atlas_route:{type(error).__name__}", "runtime_policy": "experimental_only; no_main_app_integration_without_explicit_promotion"}


def incremental_route_status(promotion_paths: tuple[str | Path, ...], holdout_path: str | Path, *, min_cases: int = 15) -> dict:
    """Require every non-overlapping incremental atlas part to be promoted."""
    if not promotion_paths:
        return {"eligible": False, "reason": "missing_incremental_promotions", "runtime_policy": "experimental_only; no_main_app_integration_without_explicit_promotion"}
    parts = [route_status(path, holdout_path, min_cases=min_cases) for path in promotion_paths]
    return {"eligible": all(item.get("eligible") for item in parts), "parts": parts, "part_count": len(parts), "runtime_policy": "experimental_only; all_incremental_parts_must_be_promoted"}
