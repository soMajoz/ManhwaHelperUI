"""Publish a new fail-closed catalog from already promoted offline requests.

This is the final local step after an unknown preset has been captured and
promoted.  It neither starts Photoshop nor predicts missing pixels: every
route must bring its immutable promotion evidence.  The publisher writes a
new catalog directory and never mutates the source catalog in place.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from experiments.exact_alt_frame_atlas import _spec_from_payload as frame_spec_from_payload
from experiments.exact_alt_frame_atlas import build_manifest as build_frame_catalog
from experiments.exact_cooltype_route_catalog import (
    ExactCoolTypeRoute,
    ExactCoolTypeRouteCatalog,
    _validate_promotion,
    build_manifest as build_complete_catalog,
)
from experiments.exact_document_horizontal_collision_catalog import build_collision_catalog_manifest
from experiments.exact_document_horizontal_phase_atlas import build_catalog_manifest as build_visual_catalog
from experiments.exact_document_run_atlas import _spec_from_payload as run_spec_from_payload
from experiments.offline_exact_calibration_queue import _read_request


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _catalog_source(catalog_path: Path, field: str) -> Path:
    data = json.loads(catalog_path.read_text(encoding="utf-8"))
    item = data.get(field)
    if not isinstance(item, dict):
        raise LookupError(f"base exact catalog has no {field}")
    target = (catalog_path.parent / str(item.get("file", ""))).resolve()
    if not target.is_file() or item.get("sha256") != _sha256(target):
        raise LookupError(f"base exact catalog {field} checksum is invalid")
    return target


def _existing_sources(catalog_path: Path) -> tuple[list[tuple], list[tuple], list[Path], list[ExactCoolTypeRoute]]:
    # Loading first verifies the complete source/promotion chain before we
    # reuse any of it in a new publication.
    ExactCoolTypeRouteCatalog.from_manifest(catalog_path)
    data = json.loads(catalog_path.read_text(encoding="utf-8"))
    visual_path = _catalog_source(catalog_path, "visual_catalog")
    collision_path = _catalog_source(catalog_path, "collision_catalog")
    frame_path = _catalog_source(catalog_path, "frame_catalog")
    visual_data = json.loads(visual_path.read_text(encoding="utf-8"))
    collision_data = json.loads(collision_path.read_text(encoding="utf-8"))
    frame_data = json.loads(frame_path.read_text(encoding="utf-8"))
    visuals = [(run_spec_from_payload(item["spec"]), (visual_path.parent / item["manifest_file"]).resolve()) for item in visual_data["runs"]]
    collisions = [(run_spec_from_payload(item["spec"]), (collision_path.parent / item["manifest_file"]).resolve()) for item in collision_data["runs"]]
    frames = [(frame_path.parent / item["measurement_file"]).resolve() for item in frame_data["entries"]]
    routes = [ExactCoolTypeRoute(run_spec_from_payload(item["run_spec"]), frame_spec_from_payload(item["frame_spec"]), (catalog_path.parent / item["promotion_file"]).resolve()) for item in data["routes"]]
    return visuals, collisions, frames, routes


def publish(base_catalog: str | Path, promotion_files: tuple[str | Path, ...], output_dir: str | Path) -> dict:
    """Create a new catalog directory from an existing catalog plus promotions."""
    base_catalog = Path(base_catalog).resolve()
    output_dir = Path(output_dir).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("publisher output directory must be new or empty")
    if not promotion_files:
        raise ValueError("publisher requires at least one promoted calibration")
    visuals, collisions, frames, routes = _existing_sources(base_catalog)
    seen_run = {route.run.runtime_key for route in routes}
    seen_frame = {route.frame.runtime_key for route in routes}
    for raw_promotion in promotion_files:
        promotion = Path(raw_promotion).resolve()
        data = json.loads(promotion.read_text(encoding="utf-8"))
        request = Path(str(data.get("request_file", ""))).resolve()
        if not request.is_file() or data.get("request_sha256") != _sha256(request):
            raise LookupError("promotion request checksum is invalid")
        _, run, frame = _read_request(request)
        _validate_promotion(promotion, run, frame)
        if run.runtime_key in seen_run or frame.runtime_key in seen_frame:
            raise ValueError("publisher cannot replace or repeat an exact route")
        run_root = Path(str(data["run_root"])).resolve()
        visuals.append((run, run_root / "visual_manifest.json"))
        collisions.append((run, run_root / "collision_manifest.json"))
        frames.append(Path(str(data["frame_measurement_file"])).resolve())
        routes.append(ExactCoolTypeRoute(run, frame, promotion))
        seen_run.add(run.runtime_key); seen_frame.add(frame.runtime_key)

    output_dir.mkdir(parents=True, exist_ok=True)
    visual_catalog = output_dir / "visual_catalog.json"
    collision_catalog = output_dir / "collision_catalog.json"
    frame_catalog = output_dir / "frame_catalog.json"
    complete_catalog = output_dir / "catalog.json"
    build_visual_catalog(tuple(visuals), visual_catalog)
    build_collision_catalog_manifest(tuple(collisions), collision_catalog)
    build_frame_catalog(tuple(frames), frame_catalog)
    build_complete_catalog(visual_catalog, collision_catalog, frame_catalog, tuple(routes), complete_catalog)
    ExactCoolTypeRouteCatalog.from_manifest(complete_catalog)
    return {"schema": "cooltype-exact-catalog-publication-v1", "routes": len(routes), "catalog": str(complete_catalog), "catalog_sha256": _sha256(complete_catalog)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-catalog", type=Path, required=True)
    parser.add_argument("--promotion", type=Path, required=True, action="append")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(publish(args.base_catalog, tuple(args.promotion), args.output_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
