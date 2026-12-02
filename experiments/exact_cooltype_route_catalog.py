"""One fail-closed runtime catalog for complete exact CoolType routes.

The visual run, logical collision policy, and Alt-frame measurement are bound
into one entry.  Runtime receives only a measured run and phase; it cannot
accidentally combine an otherwise matching but differently configured frame.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from experiments.exact_alt_frame_atlas import ExactAltFrameAtlas, ExactAltFrameSpec, _spec_from_payload as frame_spec_from_payload, _spec_payload as frame_spec_payload
from experiments.exact_cooltype_engine import ExactCoolTypeEngine, ExactCoolTypeResult
from experiments.exact_document_horizontal_collision_catalog import ExactDocumentHorizontalCollisionPolicyCatalog
from experiments.lazy_exact_document_phase_catalog import LazyExactDocumentHorizontalPhaseAtlasCatalog
from experiments.exact_document_run_atlas import ExactDocumentRunSpec, _spec_from_payload as run_spec_from_payload, _spec_payload as run_spec_payload
from experiments.exact_document_run_backend import ExactDocumentRunBackend
from experiments.exact_typography_contract import require_matching_typography


SCHEMA = "cooltype-exact-complete-route-catalog-v1"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class ExactCoolTypeRoute:
    run: ExactDocumentRunSpec
    frame: ExactAltFrameSpec
    promotion_file: Path | None = None


def _request_key(run: ExactDocumentRunSpec, frame: ExactAltFrameSpec) -> str:
    raw = json.dumps({"run": list(run.runtime_key), "frame": list(frame.runtime_key)}, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _validate_promotion(path: Path, run: ExactDocumentRunSpec, frame: ExactAltFrameSpec) -> dict:
    """Recheck the promotion's immutable evidence before runtime selection."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != "cooltype-offline-exact-calibration-promotion-v1" or data.get("passed") is not True or data.get("request_key") != _request_key(run, frame):
        raise LookupError("complete exact route has no matching promoted calibration")
    run_root = Path(str(data.get("run_root", "")))
    expected_files = {
        "route_freeze_sha256": run_root / "route_freeze.json",
        "visual_manifest_sha256": run_root / "visual_manifest.json",
        "collision_manifest_sha256": run_root / "collision_manifest.json",
        "independent_visual_sha256": Path(str(data.get("independent_visual_file", ""))),
        "frame_measurement_sha256": Path(str(data.get("frame_measurement_file", ""))),
        "independent_frame_measurement_sha256": Path(str(data.get("independent_frame_measurement_file", ""))),
    }
    for field, source in expected_files.items():
        if not source.is_file() or data.get(field) != _sha256(source):
            raise LookupError("complete exact route promotion evidence checksum is invalid")
    frame_record = json.loads(expected_files["frame_measurement_sha256"].read_text(encoding="utf-8"))
    actual_frame = frame_spec_from_payload(frame_record.get("spec"))
    if actual_frame.runtime_key != frame.runtime_key or frame_record.get("measurement", {}).get("minH") != data.get("frame_height_px"):
        raise LookupError("complete exact route promotion frame evidence is stale")
    return data


def _source_for_key(catalog_path: Path, key: tuple[str, ...], *, entries_name: str, file_field: str) -> Path:
    data = json.loads(catalog_path.read_text(encoding="utf-8"))
    entries = data.get(entries_name)
    if not isinstance(entries, list):
        raise ValueError("complete route source catalog has no entries")
    matches = [item for item in entries if isinstance(item, dict) and item.get("runtime_key") == list(key)]
    if len(matches) != 1:
        raise LookupError("complete route source catalog does not uniquely cover its route")
    return (catalog_path.parent / str(matches[0].get(file_field, ""))).resolve()


def _require_promoted_sources(promotion: dict, visual: Path, collision: Path, frame: Path) -> None:
    if (
        visual.resolve() != (Path(str(promotion["run_root"])) / "visual_manifest.json").resolve()
        or collision.resolve() != (Path(str(promotion["run_root"])) / "collision_manifest.json").resolve()
        or frame.resolve() != Path(str(promotion["frame_measurement_file"])).resolve()
    ):
        raise LookupError("complete route catalog sources differ from the promoted evidence")


class ExactCoolTypeRouteCatalog:
    """Runtime facade that accepts only fully bound, measured exact routes."""

    def __init__(self, engine: ExactCoolTypeEngine, routes: tuple[ExactCoolTypeRoute, ...]) -> None:
        if not routes:
            raise ValueError("complete exact route catalog requires at least one route")
        mapped = {}
        for route in routes:
            require_matching_typography(route.run, route.frame)
            if route.run.runtime_key in mapped:
                raise ValueError("complete exact route catalog repeats a run key")
            mapped[route.run.runtime_key] = route
        self._engine, self._routes = engine, mapped

    def evaluate(self, run: ExactDocumentRunSpec, phase: int) -> ExactCoolTypeResult:
        try:
            route = self._routes[run.runtime_key]
        except KeyError as error:
            raise LookupError("no complete exact CoolType route for this text/canvas/anchor/profile") from error
        return self._engine.evaluate(run, phase, route.frame)

    def require_route(self, run: ExactDocumentRunSpec, frame: ExactAltFrameSpec) -> ExactCoolTypeRoute:
        """Require the complete visual/collision/frame request before runtime use.

        ``evaluate`` intentionally receives only a run because the catalog owns
        its measured frame.  Lifecycle code that receives a proposed preset
        must use this stricter check so a matching text run cannot accidentally
        be treated as a match for a differently configured paragraph frame.
        """
        require_matching_typography(run, frame)
        try:
            route = self._routes[run.runtime_key]
        except KeyError as error:
            raise LookupError("no complete exact CoolType route for this text/canvas/anchor/profile") from error
        if route.frame.runtime_key != frame.runtime_key:
            raise LookupError("no complete exact CoolType route for this text/frame/profile")
        return route

    @classmethod
    def from_manifest(cls, path: str | Path) -> "ExactCoolTypeRouteCatalog":
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("schema") != SCHEMA or not isinstance(data.get("routes"), list):
            raise ValueError("unsupported complete exact route catalog")

        def source(name: str) -> Path:
            value = data.get(name)
            if not isinstance(value, dict):
                raise ValueError("complete route catalog has no source manifest")
            target = path.parent / str(value.get("file", ""))
            if not target.is_file() or _sha256(target) != value.get("sha256"):
                raise LookupError("complete route catalog source checksum is invalid")
            return target

        visuals = LazyExactDocumentHorizontalPhaseAtlasCatalog.from_catalog_manifest(source("visual_catalog"))
        collisions = ExactDocumentHorizontalCollisionPolicyCatalog.from_catalog_manifest(source("collision_catalog"))
        frames = ExactAltFrameAtlas.from_manifest(source("frame_catalog"))
        backend = ExactDocumentRunBackend(visuals, collisions)
        routes = []
        for item in data["routes"]:
            run = run_spec_from_payload(item.get("run_spec"))
            frame = frame_spec_from_payload(item.get("frame_spec"))
            if item.get("run_runtime_key") != list(run.runtime_key) or item.get("frame_runtime_key") != list(frame.runtime_key):
                raise LookupError("complete route catalog has a stale route key")
            require_matching_typography(run, frame)
            promotion_path = path.parent / str(item.get("promotion_file", ""))
            if not promotion_path.is_file() or _sha256(promotion_path) != item.get("promotion_sha256"):
                raise LookupError("complete exact route promotion checksum is invalid")
            promotion = _validate_promotion(promotion_path, run, frame)
            visual_source = _source_for_key(source("visual_catalog"), run.runtime_key, entries_name="runs", file_field="manifest_file")
            collision_source = _source_for_key(source("collision_catalog"), run.runtime_key, entries_name="runs", file_field="manifest_file")
            frame_source = _source_for_key(source("frame_catalog"), frame.runtime_key, entries_name="entries", file_field="measurement_file")
            _require_promoted_sources(promotion, visual_source, collision_source, frame_source)
            # PNG strips stay lazy: loading every 512-phase route here would
            # make a growing catalog exceed memory before a route is selected.
            # Their manifests/checksums and promoted source identity were
            # already validated above; selected routes load on demand.
            frames.require(frame)
            routes.append(ExactCoolTypeRoute(run, frame, promotion_path))
        return cls(ExactCoolTypeEngine(backend, frames), tuple(routes))


def build_manifest(
    visual_catalog_path: str | Path,
    collision_catalog_path: str | Path,
    frame_catalog_path: str | Path,
    routes: tuple[ExactCoolTypeRoute, ...],
    output_path: str | Path,
) -> dict:
    """Persist a complete-route catalog only after every route is usable."""
    if not routes:
        raise ValueError("complete exact route catalog requires routes")
    visual_catalog_path = Path(visual_catalog_path).resolve()
    collision_catalog_path = Path(collision_catalog_path).resolve()
    frame_catalog_path = Path(frame_catalog_path).resolve()
    visuals = LazyExactDocumentHorizontalPhaseAtlasCatalog.from_catalog_manifest(visual_catalog_path)
    collisions = ExactDocumentHorizontalCollisionPolicyCatalog.from_catalog_manifest(collision_catalog_path)
    frames = ExactAltFrameAtlas.from_manifest(frame_catalog_path)
    backend = ExactDocumentRunBackend(visuals, collisions)
    seen = set(); entries = []
    for route in routes:
        require_matching_typography(route.run, route.frame)
        if route.run.runtime_key in seen:
            raise ValueError("complete exact route catalog repeats a run key")
        if route.promotion_file is None:
            raise ValueError("complete exact route requires a promotion record")
        seen.add(route.run.runtime_key)
        # Keep publication bounded as well; route PNGs are opened lazily by
        # the runtime after their promoted manifests have been authenticated.
        frames.require(route.frame)
        promotion_path = Path(route.promotion_file).resolve()
        promotion = _validate_promotion(promotion_path, route.run, route.frame)
        visual_source = _source_for_key(visual_catalog_path, route.run.runtime_key, entries_name="runs", file_field="manifest_file")
        collision_source = _source_for_key(collision_catalog_path, route.run.runtime_key, entries_name="runs", file_field="manifest_file")
        frame_source = _source_for_key(frame_catalog_path, route.frame.runtime_key, entries_name="entries", file_field="measurement_file")
        _require_promoted_sources(promotion, visual_source, collision_source, frame_source)
        entries.append({
            "run_spec": run_spec_payload(route.run), "run_runtime_key": list(route.run.runtime_key),
            "frame_spec": frame_spec_payload(route.frame), "frame_runtime_key": list(route.frame.runtime_key),
            "promotion_file": str(promotion_path), "promotion_sha256": _sha256(promotion_path),
        })
    output_path = Path(output_path)
    parent = output_path.parent.resolve()

    def ref(source: Path) -> dict:
        return {"file": str(source.relative_to(parent) if source.is_relative_to(parent) else source), "sha256": _sha256(source)}

    result = {
        "schema": SCHEMA,
        "runtime_policy": "offline_checksum_bound_artifacts_only; exact_run_key_required; unknown_or_incomplete_route_is_error",
        "visual_catalog": ref(visual_catalog_path),
        "collision_catalog": ref(collision_catalog_path),
        "frame_catalog": ref(frame_catalog_path),
        "routes": entries,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
