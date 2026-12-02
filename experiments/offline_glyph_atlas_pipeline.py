"""One offline command for capture, promotion, and strict glyph-atlas holdout.

The pipeline deliberately composes the existing checksum-bound workers instead
of duplicating their evidence rules.  It is for batch calibration only; normal
runtime still has no Photoshop dependency.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from experiments.offline_glyph_atlas_capture_worker import capture_and_promote, freeze_route
from experiments.offline_glyph_atlas_holdout_worker import freeze_holdout, run_holdout
from experiments.glyph_atlas_integration_gate import route_status


def run_pipeline(
    request_path: str | Path, root: str | Path, catalog_path: str | Path, holdout_config: dict[str, Any],
    *, glyphs_per_chunk: int = 2, phase_rows: int = 8, verification_phase: int = 37,
    holdout_root: str | Path | None = None,
    freeze_capture: Callable[..., dict] = freeze_route,
    capture_promote: Callable[..., dict] = capture_and_promote,
    freeze_evidence: Callable[..., dict] = freeze_holdout,
    run_evidence: Callable[..., dict] = run_holdout,
    route_gate: Callable[..., dict] = route_status,
) -> dict[str, Any]:
    """Run one resumable offline profile through all publishable evidence steps."""
    root = Path(root)
    freeze_capture(request_path, root, glyphs_per_chunk=glyphs_per_chunk, phase_rows=phase_rows, verification_phase=verification_phase)
    promotion = capture_promote(root)
    promotion_path = root / "promotion.json"
    if promotion.get("passed") is not True or not promotion_path.is_file():
        raise LookupError("glyph atlas did not produce a promotable route")
    evidence_root = Path(holdout_root) if holdout_root is not None else root / "strict_frozen_holdout"
    freeze_evidence((promotion_path,), evidence_root, holdout_config)
    report = run_evidence(evidence_root, catalog_path)
    gate = route_gate(promotion_path, evidence_root / "report.json")
    if gate.get("eligible") is not True:
        raise LookupError(f"glyph atlas pipeline is not eligible: {gate}")
    return {"promotion": promotion, "holdout": report, "gate": gate, "eligible_candidate": True}


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--holdout-config", type=Path, required=True)
    parser.add_argument("--holdout-root", type=Path)
    parser.add_argument("--glyphs-per-chunk", type=int, default=2)
    parser.add_argument("--phase-rows", type=int, default=8)
    parser.add_argument("--verification-phase", type=int, default=37)
    args = parser.parse_args()
    config = json.loads(args.holdout_config.read_text(encoding="utf-8"))
    result = run_pipeline(
        args.request, args.root, args.catalog, config, glyphs_per_chunk=args.glyphs_per_chunk,
        phase_rows=args.phase_rows, verification_phase=args.verification_phase, holdout_root=args.holdout_root,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
