"""Local initialization/save resolver for the fail-closed exact route catalog.

Unknown presets become deterministic offline-calibration requests.  This
module performs no Photoshop, network, or heuristic raster work; a separate
offline worker may later capture and promote the request.
"""

from __future__ import annotations

import json
from pathlib import Path

from experiments.exact_alt_frame_atlas import ExactAltFrameSpec
from experiments.exact_cooltype_route_catalog import ExactCoolTypeRouteCatalog
from experiments.exact_document_run_atlas import ExactDocumentRunSpec
from experiments.offline_exact_calibration_queue import request_key, write_request


def request_path(request_dir: str | Path, run: ExactDocumentRunSpec, frame: ExactAltFrameSpec) -> Path:
    """Stable path makes repeated initialization/save calls idempotent."""
    return Path(request_dir) / f"{request_key(run, frame)}.json"


def resolve_or_enqueue(
    catalog_path: str | Path,
    request_dir: str | Path,
    run: ExactDocumentRunSpec,
    frame: ExactAltFrameSpec,
) -> dict:
    """Return a promoted route or queue one exact offline calibration request.

    Catalog corruption is deliberately not converted into an ``unknown``
    answer.  Only a valid catalog that lacks this exact composite request may
    write a pending request.
    """
    catalog = ExactCoolTypeRouteCatalog.from_manifest(catalog_path)
    try:
        route = catalog.require_route(run, frame)
    except LookupError as error:
        if not str(error).startswith("no complete exact CoolType route"):
            raise
        path = request_path(request_dir, run, frame)
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("request_key") != request_key(run, frame):
                raise LookupError("existing offline calibration request has a stale key")
        else:
            write_request(run, frame, path)
        return {
            "action": "queue_offline_calibration",
            "request_path": str(path.resolve()),
            "runtime_policy": "no_prediction_no_photoshop_at_runtime",
        }
    return {
        "action": "use_promoted_exact_route",
        "promotion_path": str(route.promotion_file.resolve()) if route.promotion_file is not None else None,
        "runtime_policy": "offline_checksum_bound_artifacts_only",
    }

