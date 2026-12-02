"""Autonomous Photoshop-backed offline worker for an exact-line queue request."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments.exact_paragraph_run_capture_worker import _spec_payload, capture_and_verify, freeze_route
from experiments.exact_paragraph_run_holdout_worker import freeze_holdout, run_holdout
from experiments.offline_exact_line_context_calibration_queue import _read_request, promote_request


DEFAULT_PHASES = (0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 37, 40, 44, 48, 56)


def run_request(request_path: str | Path, root: str | Path) -> dict:
    """Capture, independently verify, hold out, then promote one queued line.

    The capture and holdout workers retry once after restarting Photoshop; this
    wrapper deliberately has no runtime use and writes only under ``root``.
    """
    request_path, root = Path(request_path), Path(root)
    _request, spec = _read_request(request_path)
    root.mkdir(parents=True, exist_ok=True)
    spec_path = root / "spec.json"; payload = _spec_payload(spec)
    if spec_path.exists() and json.loads(spec_path.read_text(encoding="utf-8")) != payload:
        raise LookupError("calibration root already belongs to another exact-line spec")
    if not spec_path.exists():
        spec_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    capture_root = root / "capture"
    freeze_route(capture_root, spec, phase_rows=16, verification_phase=37)
    verification = capture_and_verify(capture_root)
    holdout_root = root / "holdout"
    freeze_holdout(holdout_root, spec_path=spec_path, atlas_path=capture_root / "atlas.json", phases=DEFAULT_PHASES)
    holdout = run_holdout(holdout_root)
    promotion = promote_request(request_path, capture_root, holdout_root, root / "promotion.json")
    return {"verification": verification, "holdout": holdout, "promotion": promotion}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True); parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run_request(args.request, args.root), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
