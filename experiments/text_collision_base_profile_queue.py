"""Queue one no-stroke collision profile for each measured visual text run.

Photoshop stroke is deliberately excluded from the logical text-collision
contract.  This helper turns eligible visual paragraph promotions into the
corresponding normalized, no-stroke calibration requests.  It writes requests
only; an offline worker performs any Photoshop capture later.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from experiments.exact_paragraph_run_capture_worker import _spec_from_payload
from experiments.exact_text_constraint_runtime import collision_key, text_collision_spec
from experiments.offline_exact_paragraph_run_calibration_queue import promotion_status, write_request


def queue_base_specs(
    specs: Iterable, request_root: str | Path, *, available_specs: Iterable = (),
) -> list[dict]:
    """Immutably queue missing normalized collision profiles, deduplicated by key."""
    request_root = Path(request_root)
    available = {collision_key(spec) for spec in available_specs if spec.stroke_px == 0}
    queued: set[str] = set()
    result: list[dict] = []
    for visual_spec in specs:
        base_spec = text_collision_spec(visual_spec)
        key = collision_key(base_spec)
        if key in available:
            result.append({"collision_key": key, "action": "use_existing_base_profile"})
        elif key in queued:
            result.append({"collision_key": key, "action": "deduplicated_pending_base_profile"})
        else:
            request = write_request(base_spec, request_root / f"{key}.json")
            queued.add(key)
            result.append({"collision_key": key, "action": "queue_base_profile", "request_file": str((request_root / f"{key}.json").resolve()), "request_key": request["request_key"]})
    return result


def _eligible_spec(promotion_path: str | Path):
    status = promotion_status(promotion_path)
    if not status.get("eligible"):
        raise LookupError(f"visual promotion is not eligible: {promotion_path}")
    promotion = json.loads(Path(promotion_path).read_text(encoding="utf-8"))
    request = json.loads(Path(promotion["request_file"]).read_text(encoding="utf-8"))
    return _spec_from_payload(request["spec"])


def queue_base_profiles(
    visual_promotion_paths: Iterable[str | Path], request_root: str | Path, *, base_promotion_paths: Iterable[str | Path] = (),
) -> list[dict]:
    """Queue bases for eligible visual promotions; never trusts a stale artifact."""
    visual_specs = tuple(_eligible_spec(path) for path in visual_promotion_paths)
    base_specs = tuple(_eligible_spec(path) for path in base_promotion_paths)
    return queue_base_specs(visual_specs, request_root, available_specs=base_specs)
